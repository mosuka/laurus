//! Shared multi-segment fan-out search layer for segment-per-commit vector
//! indexes (Issue #889; originated in HNSW's segment-per-commit design,
//! Issues #634/#880/#883).
//!
//! [`SegmentedReaderFacade`] and [`SegmentFanoutSearcher`] operate purely
//! through the [`VectorIndexReader`]/[`VectorIndexSearcher`] trait objects —
//! every per-reader call they make (`contains_vector`, `get_vector`,
//! `vector_ids`, ...) is already a trait method, so the fan-out logic itself
//! needs no index-type-specific code. Only the per-segment concrete searcher
//! construction differs between index types, which is why
//! [`SegmentFanoutSearcher`] takes it as a closure rather than hard-coding a
//! concrete searcher type.

use std::sync::Arc;

use crate::engine::interrupt::{Interrupt, Site};
use crate::error::Result;
use crate::maintenance::deletion::DeletionBitmap;
use crate::vector::core::distance::DistanceMetric;
use crate::vector::core::vector::Vector;
use crate::vector::reader::{
    ValidationReport, VectorIndexMetadata, VectorIndexReader, VectorIterator, VectorStats,
};
use crate::vector::search::searcher::{
    VectorIndexQuery, VectorIndexQueryResults, VectorIndexSearcher,
};

/// Read facade over a segment-per-commit index's sealed segments
/// (newest-wins, deletion-filtered).
///
/// Materializes the distinct live `(doc_id, field) -> segment` mapping once
/// at construction; per-vector data is fetched from the owning segment
/// reader on demand.
#[derive(Debug)]
pub struct SegmentedReaderFacade {
    /// Sealed readers, newest generation first.
    readers: Vec<Arc<dyn VectorIndexReader>>,
    /// Distinct live keys with the owning (newest) reader's index, in
    /// first-seen (newest-segment) order.
    entries: Vec<(u64, String, usize)>,
    dimension: usize,
    metric: DistanceMetric,
}

impl SegmentedReaderFacade {
    /// Build the facade over `readers` (already ordered newest-generation
    /// first by the caller), filtering out anything `bitmap` marks deleted.
    pub fn new(
        readers: Vec<Arc<dyn VectorIndexReader>>,
        bitmap: Option<Arc<DeletionBitmap>>,
        dimension: usize,
        metric: DistanceMetric,
    ) -> Self {
        let mut seen: std::collections::HashSet<(u64, String)> = std::collections::HashSet::new();
        let mut entries = Vec::new();
        for (idx, reader) in readers.iter().enumerate() {
            if let Ok(ids) = reader.vector_ids() {
                for (doc_id, field) in ids {
                    if let Some(b) = &bitmap
                        && b.is_deleted(doc_id)
                    {
                        continue;
                    }
                    if seen.insert((doc_id, field.clone())) {
                        entries.push((doc_id, field, idx));
                    }
                }
            }
        }
        Self {
            readers,
            entries,
            dimension,
            metric,
        }
    }

    fn owner_of(&self, doc_id: u64, field_name: &str) -> Option<&Arc<dyn VectorIndexReader>> {
        self.entries
            .iter()
            .find(|(d, f, _)| *d == doc_id && f == field_name)
            .map(|(_, _, idx)| &self.readers[*idx])
    }
}

impl VectorIndexReader for SegmentedReaderFacade {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn get_vector(&self, doc_id: u64, field_name: &str) -> Result<Option<Vector>> {
        match self.owner_of(doc_id, field_name) {
            Some(reader) => reader.get_vector(doc_id, field_name),
            None => Ok(None),
        }
    }

    fn get_vectors_for_doc(&self, doc_id: u64) -> Result<Vec<(String, Vector)>> {
        let mut out = Vec::new();
        for (d, field, idx) in &self.entries {
            if *d == doc_id
                && let Some(v) = self.readers[*idx].get_vector(doc_id, field)?
            {
                out.push((field.clone(), v));
            }
        }
        Ok(out)
    }

    fn get_vectors(&self, doc_ids: &[(u64, String)]) -> Result<Vec<Option<Vector>>> {
        doc_ids
            .iter()
            .map(|(d, f)| self.get_vector(*d, f))
            .collect()
    }

    fn vector_ids(&self) -> Result<Vec<(u64, String)>> {
        Ok(self
            .entries
            .iter()
            .map(|(d, f, _)| (*d, f.clone()))
            .collect())
    }

    fn vector_count(&self) -> usize {
        self.entries.len()
    }

    fn dimension(&self) -> usize {
        self.dimension
    }

    fn distance_metric(&self) -> DistanceMetric {
        self.metric
    }

    fn stats(&self) -> VectorStats {
        VectorStats {
            vector_count: self.entries.len(),
            dimension: self.dimension,
            memory_usage: 0,
            build_time_ms: 0,
        }
    }

    fn contains_vector(&self, doc_id: u64, field_name: &str) -> bool {
        self.entries
            .iter()
            .any(|(d, f, _)| *d == doc_id && f == field_name)
    }

    fn get_vector_range(
        &self,
        start_doc_id: u64,
        end_doc_id: u64,
    ) -> Result<Vec<(u64, String, Vector)>> {
        let mut out = Vec::new();
        for (doc_id, field, idx) in &self.entries {
            if *doc_id >= start_doc_id
                && *doc_id < end_doc_id
                && let Some(v) = self.readers[*idx].get_vector(*doc_id, field)?
            {
                out.push((*doc_id, field.clone(), v));
            }
        }
        Ok(out)
    }

    fn get_vectors_by_field(&self, field_name: &str) -> Result<Vec<(u64, Vector)>> {
        let mut out = Vec::new();
        for (doc_id, field, idx) in &self.entries {
            if field == field_name
                && let Some(v) = self.readers[*idx].get_vector(*doc_id, field)?
            {
                out.push((*doc_id, v));
            }
        }
        Ok(out)
    }

    fn field_names(&self) -> Result<Vec<String>> {
        let mut names: Vec<String> = Vec::new();
        for (_, field, _) in &self.entries {
            if !names.iter().any(|n| n == field) {
                names.push(field.clone());
            }
        }
        Ok(names)
    }

    fn vector_iterator(&self) -> Result<Box<dyn VectorIterator>> {
        // Materialize through the newest-wins entries; segmented iteration is
        // facade-level only (merge uses per-segment readers directly).
        let mut items = Vec::with_capacity(self.entries.len());
        for (doc_id, field, idx) in &self.entries {
            if let Some(v) = self.readers[*idx].get_vector(*doc_id, field)? {
                items.push((*doc_id, field.clone(), v));
            }
        }
        Ok(Box::new(FacadeIterator { items, pos: 0 }))
    }

    fn metadata(&self) -> Result<VectorIndexMetadata> {
        Ok(VectorIndexMetadata {
            index_type: "segmented".to_string(),
            created_at: chrono::Utc::now(),
            modified_at: chrono::Utc::now(),
            version: "1".to_string(),
            build_config: serde_json::Value::Null,
            custom_metadata: std::collections::HashMap::new(),
        })
    }

    fn validate(&self) -> Result<ValidationReport> {
        let mut errors = Vec::new();
        for reader in &self.readers {
            let report = reader.validate()?;
            errors.extend(report.errors);
        }
        Ok(ValidationReport {
            is_valid: errors.is_empty(),
            errors,
            warnings: Vec::new(),
            repair_suggestions: Vec::new(),
        })
    }
}

/// Iterator over the facade's materialized newest-wins entries.
#[derive(Debug)]
struct FacadeIterator {
    items: Vec<(u64, String, Vector)>,
    pos: usize,
}

impl VectorIterator for FacadeIterator {
    fn next(&mut self) -> Result<Option<(u64, String, Vector)>> {
        if self.pos >= self.items.len() {
            return Ok(None);
        }
        let item = self.items[self.pos].clone();
        self.pos += 1;
        Ok(Some(item))
    }

    fn skip_to(&mut self, doc_id: u64, field_name: &str) -> Result<bool> {
        while self.pos < self.items.len() {
            let (d, f, _) = &self.items[self.pos];
            if *d == doc_id && f == field_name {
                return Ok(true);
            }
            self.pos += 1;
        }
        Ok(false)
    }

    fn reset(&mut self) -> Result<()> {
        self.pos = 0;
        Ok(())
    }

    fn position(&self) -> (u64, String) {
        if self.pos < self.items.len() {
            let (d, f, _) = &self.items[self.pos];
            (*d, f.clone())
        } else {
            (u64::MAX, String::new())
        }
    }
}

/// Multi-segment fan-out searcher (#880 newest-wins semantics, #883
/// expanding-refill), shared across index types.
///
/// Per-segment concrete searcher construction is supplied by the caller as
/// `make_searcher`, since that's the only index-type-specific piece (e.g.
/// HNSW's `ef_search`-carrying constructor vs. IVF's `n_probe`-carrying
/// one).
/// Builds the concrete per-segment searcher for one reader.
type MakeSearcher =
    Box<dyn Fn(Arc<dyn VectorIndexReader>) -> Result<Box<dyn VectorIndexSearcher>> + Send + Sync>;

pub struct SegmentFanoutSearcher {
    /// Sealed readers, newest generation first, deletion bitmap attached.
    readers: Vec<Arc<dyn VectorIndexReader>>,
    /// The shared deletion bitmap (also attached to the readers), used by
    /// [`Self::count`] to exclude soft-deleted docs.
    bitmap: Option<Arc<DeletionBitmap>>,
    /// Builds the concrete per-segment searcher for one reader.
    make_searcher: MakeSearcher,
}

impl std::fmt::Debug for SegmentFanoutSearcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SegmentFanoutSearcher")
            .field("segments", &self.readers.len())
            .field("has_bitmap", &self.bitmap.is_some())
            .finish_non_exhaustive()
    }
}

impl SegmentFanoutSearcher {
    /// Build a fan-out searcher over `readers` (newest generation first).
    ///
    /// `make_searcher` is invoked once per segment per `search`/`warmup`
    /// call to build that segment's concrete searcher.
    pub fn new(
        readers: Vec<Arc<dyn VectorIndexReader>>,
        bitmap: Option<Arc<DeletionBitmap>>,
        make_searcher: impl Fn(Arc<dyn VectorIndexReader>) -> Result<Box<dyn VectorIndexSearcher>>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        Self {
            readers,
            bitmap,
            make_searcher: Box::new(make_searcher),
        }
    }

    /// Whether any reader NEWER than `idx` contains `(doc_id, field)` — the
    /// containment mask that makes the newest copy win (#880).
    ///
    /// Ids grow with each document, so the segments rarely share a range,
    /// and mostly the ranges alone answer this (Issue #2123).
    fn shadowed(&self, idx: usize, doc_id: u64, field: &str) -> bool {
        self.readers[..idx].iter().any(|reader| {
            reader
                .doc_id_range()
                .is_none_or(|range| range.contains(&doc_id))
                && reader.contains_vector(doc_id, field)
        })
    }

    /// Whether the segment of `reader` can hold a document that the search
    /// may return: not where the filter allows none in the range of its
    /// documents (Issue #2123).
    fn can_match(reader: &dyn VectorIndexReader, request: &VectorIndexQuery) -> bool {
        let Some(filter) = request.filter.as_deref() else {
            return true;
        };
        reader
            .doc_id_range()
            .is_none_or(|range| filter.count_in(range) > 0)
    }

    /// Probe one segment: run the expanding-refill loop (#883) and drop
    /// newest-wins-shadowed hits (#880).
    ///
    /// Over-fetch per segment: containment masking drops shadowed hits
    /// AFTER the per-segment top-k, so stale copies would otherwise
    /// consume result slots (#880). Start at 2x for the common case; if
    /// masking dropped this segment below the requested limit AND the pass
    /// was truncated at the budget (i.e. live hits may sit below the cut
    /// behind a band of masked stale copies), EXPAND the budget
    /// geometrically and re-query until enough live hits survive or the
    /// segment is exhausted (#883). A fixed multiplier cannot bound recall
    /// against an arbitrarily deep stale band — the true nearest neighbour
    /// could sit below any constant cut — so the budget doubles each round.
    /// Bounded: top_k reaches the segment size in O(log n) queries, and
    /// the common (no-pollution) case stops after one pass.
    ///
    /// After the refill loop the surviving hits are rescored on the
    /// shared dequantized-f32 basis (Issue #927, see
    /// [`Self::rescore_on_shared_basis`]) unless the segment's scores
    /// already sit on the exact f32 rerank basis, and `min_similarity`
    /// is applied to the final scores.
    ///
    /// Entirely self-contained per segment (the concrete searcher is built
    /// here, masking reads only immutable newer readers), so `search` can
    /// run one probe per worker thread (#926).
    ///
    /// # Arguments
    ///
    /// * `idx` - Index of the segment's reader (newest-first ordering).
    /// * `request` - The original query; its `top_k` is replaced by the
    ///   expanding budget internally.
    /// * `limit` - The caller-requested `top_k`.
    /// * `metric` - The index's distance metric.
    /// * `prepared_query` - The raw query prepared once per search
    ///   (shared read-only across worker threads).
    ///
    /// # Returns
    ///
    /// The segment's surviving (unmasked, comparably-scored) hits and
    /// the number of candidates its probes examined.
    fn probe_segment(
        &self,
        idx: usize,
        request: &VectorIndexQuery,
        limit: usize,
        metric: DistanceMetric,
        prepared_query: &crate::vector::core::distance::PreparedQuery<'_>,
    ) -> Result<(
        Vec<crate::vector::search::searcher::VectorIndexQueryResult>,
        usize,
    )> {
        // Issue #1965: the search stops between segments too. A search that
        // allows partial results takes nothing from a segment it did not
        // reach (Issue #1980).
        if let Err(err) = Interrupt::check_current(Site::VectorSegment) {
            Interrupt::keep_current_at_cut(err)?;
            return Ok((Vec::new(), 0));
        }
        let searcher = (self.make_searcher)(self.readers[idx].clone())?;

        let mut probe = request.clone();
        probe.params.top_k = limit.saturating_mul(2);
        // Issue #2085: applied to the final scores below. The segment scores
        // its rows in their stored form, whose rounding could put a hit that
        // passes just below the threshold.
        probe.params.min_similarity = f32::NEG_INFINITY;
        let mut candidates_examined = 0usize;
        // Whether this segment's scores are already on the exact f32
        // rerank basis (Issue #481 Stage 2) — comparable across
        // segments and MORE precise than the dequantized rescore, so
        // the #927 rescore below must not overwrite them. Stamped by
        // the per-segment searcher; constant across refill rounds
        // (same segment, same sidecar).
        let mut exact_basis = false;
        // The live hits of the round before, if any (Issue #1980).
        let mut previous = None;
        let mut kept = loop {
            let results = match previous.take() {
                // Issue #1980: a deeper round cut short may hold fewer live
                // hits than the round before, so a search that allows
                // partial results runs it strict and keeps the round before
                // at its cut.
                Some(before) if Interrupt::current_accepts_partial_results() => {
                    let strict = Interrupt::current().strict();
                    let outcome = {
                        let _entered = strict.enter();
                        searcher.search(&probe)
                    };
                    match outcome {
                        Ok(results) => results,
                        Err(err) => {
                            Interrupt::keep_current_at_cut(err)?;
                            break before;
                        }
                    }
                }
                _ => searcher.search(&probe)?,
            };
            candidates_examined += results.candidates_examined;
            exact_basis |= results
                .query_metadata
                .get(crate::vector::search::searcher::SCORE_BASIS_METADATA_KEY)
                .is_some_and(|v| v == crate::vector::search::searcher::SCORE_BASIS_F32_RERANK);
            let returned = results.results.len();
            let kept: Vec<_> = results
                .results
                .into_iter()
                .filter(|hit| !self.shadowed(idx, hit.doc_id, &hit.field_name))
                .collect();

            // Enough live hits survived masking, or the segment returned
            // fewer than requested (nothing deeper to fetch) — done.
            if kept.len() >= limit || returned < probe.params.top_k {
                break kept;
            }
            let next = probe.params.top_k.saturating_mul(2);
            if next == probe.params.top_k {
                break kept; // budget saturated (overflow guard)
            }
            probe.params.top_k = next;
            // Kept only where a later cut may fall back to them.
            if Interrupt::current_accepts_partial_results() {
                previous = Some(kept);
            }
        };

        // Issue #927: overwrite the segment-local scores with the
        // shared-basis ones. Skipped when the segment's scores already sit
        // on the exact f32 rerank basis — a MORE precise shared basis the
        // dequantized rescore would degrade.
        if !exact_basis {
            self.rescore_on_shared_basis(&mut kept, idx, metric, prepared_query)?;
        }
        kept.retain(|hit| hit.similarity >= request.params.min_similarity);
        Ok((kept, candidates_examined))
    }
    /// Rescore `hits` against the raw query in the shared
    /// dequantized-f32 space (Issue #927).
    ///
    /// Per-segment similarities are computed by the quantized kernels
    /// against **per-segment** affine params, which round the query as well
    /// as the rows (see [`QuantizedQuery`]). For Euclidean and Manhattan the
    /// step of the query is that of the segment, so the wider the values of
    /// a segment, the coarser its scores. They pick the segment's
    /// candidates, whatever the range of the query (Issue #2085), but a sort
    /// across segments would order close docs by the rounding of their
    /// segments. The f32 query against the dequantized vectors is the same
    /// for all of them (the Stage-2 rerank precedent).
    ///
    /// [`QuantizedQuery`]: crate::vector::core::distance_quantized::QuantizedQuery
    ///
    /// # Arguments
    ///
    /// * `hits` - One segment's surviving hits; `distance`/`similarity`
    ///   are overwritten in place.
    /// * `idx` - The segment's reader index (fallback vector source when
    ///   a hit does not carry its dequantized vector).
    /// * `metric` - The index's distance metric.
    /// * `prepared_query` - The raw query prepared once per search.
    ///
    /// # Errors
    ///
    /// Forwards reader / distance-kernel errors.
    fn rescore_on_shared_basis(
        &self,
        hits: &mut [crate::vector::search::searcher::VectorIndexQueryResult],
        idx: usize,
        metric: DistanceMetric,
        prepared_query: &crate::vector::core::distance::PreparedQuery,
    ) -> Result<()> {
        for hit in hits.iter_mut() {
            let distance = if let Some(v) = &hit.vector {
                metric.distance_with_prepared(prepared_query, &v.data)?
            } else if let Some(v) = self.readers[idx].get_vector(hit.doc_id, &hit.field_name)? {
                metric.distance_with_prepared(prepared_query, &v.data)?
            } else {
                // The hit was just returned by this segment, so a missing
                // vector is unreachable in practice; keep the local score
                // rather than dropping the hit.
                continue;
            };
            hit.distance = distance;
            hit.similarity = metric.distance_to_similarity(distance);
        }
        Ok(())
    }
}

impl VectorIndexSearcher for SegmentFanoutSearcher {
    fn search(&self, request: &VectorIndexQuery) -> Result<VectorIndexQueryResults> {
        let started = crate::util::time::Timer::now();
        let limit = request.params.top_k;
        let mut merged = VectorIndexQueryResults::new();
        if limit == 0 || self.readers.is_empty() {
            return Ok(merged);
        }

        // Issue #927: shared scoring basis for the cross-segment merge —
        // see `rescore_on_shared_basis`. Prepared once and shared
        // read-only across the per-segment probes.
        let metric = self.readers[0].distance_metric();
        let prepared_query = metric.prepare_query(&request.query.data);

        // Issue #2123: the segments that the filter leaves nothing of are
        // not probed. An HNSW walk would go on through such a segment up to
        // its limit, looking for a document that it may return.
        let segments: Vec<usize> = (0..self.readers.len())
            .filter(|&idx| Self::can_match(self.readers[idx].as_ref(), request))
            .collect();

        // One self-contained probe per segment (see `probe_segment`). On
        // native targets with more than one segment the probes run
        // concurrently (#926) — the indexed collect keeps per-segment
        // results in newest-first segment order, so the merged vector (and
        // therefore the sort below) sees byte-identical input to the serial
        // path and the results are bit-for-bit the same. wasm32 keeps the
        // serial loop (no threads), matching the crate-wide convention.
        let probe_all_serial = || -> Result<Vec<_>> {
            segments
                .iter()
                .map(|&idx| self.probe_segment(idx, request, limit, metric, &prepared_query))
                .collect()
        };
        #[cfg(not(target_arch = "wasm32"))]
        let per_segment = if segments.len() > 1 {
            use rayon::prelude::*;
            // Issue #1965: each job reads its own search's interrupt.
            let interrupt = Interrupt::current();
            segments
                .par_iter()
                .map(|&idx| {
                    let _entered = interrupt.enter();
                    self.probe_segment(idx, request, limit, metric, &prepared_query)
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            probe_all_serial()?
        };
        #[cfg(target_arch = "wasm32")]
        let per_segment = probe_all_serial()?;

        for (mut kept, candidates_examined) in per_segment {
            merged.candidates_examined += candidates_examined;
            merged.results.append(&mut kept);
        }

        // Sort by ascending distance rather than descending similarity
        // (#927): every metric's `distance` is lower-is-more-similar, while
        // different distances can share a `distance_to_similarity` — ties
        // whose unstable-sort order would leak segment order into the
        // results. Doc id breaks exact-tie ordering deterministically.
        merged.results.sort_unstable_by(|a, b| {
            a.distance
                .total_cmp(&b.distance)
                .then(a.doc_id.cmp(&b.doc_id))
        });
        merged.results.truncate(limit);
        merged.search_time_ms = started.elapsed_ms() as f64;
        Ok(merged)
    }

    fn count(&self, request: VectorIndexQuery) -> Result<u64> {
        // Count distinct live `(doc_id, field)` keys across segments with
        // the same newest-wins masking as `search`, excluding soft-deleted
        // docs.
        //
        // Issue #672: iterate per field through `doc_ids_for_field` (an
        // O(1) `Arc` clone on every reader type, #405) instead of
        // `vector_ids()`, whose trait-boundary rehydration materializes a
        // fresh `String` per record on every call — a full-corpus
        // allocation per segment per count query. `field_names()` is
        // dictionary-backed and tiny on all three readers.
        let mut count = 0u64;
        for (idx, reader) in self.readers.iter().enumerate() {
            let fields: Vec<String> = match request.field_name {
                Some(ref field_name) => vec![field_name.clone()],
                None => reader.field_names()?,
            };
            for field in &fields {
                for &doc_id in reader.doc_ids_for_field(field).iter() {
                    if let Some(bitmap) = &self.bitmap
                        && bitmap.is_deleted(doc_id)
                    {
                        continue;
                    }
                    if !self.shadowed(idx, doc_id, field) {
                        count += 1;
                    }
                }
            }
        }
        Ok(count)
    }

    /// Warm every segment (Issue #1483): build each segment's concrete
    /// searcher and run its `warmup`.
    ///
    /// The per-segment searchers are not kept (`search` builds them per
    /// probe), so this builds them here. That is enough for the warming to
    /// last: the HNSW, Flat and IVF searchers' `warmup` pre-faults the
    /// segment's mapped rows and rerank sidecar into the OS page cache
    /// (Issues #1485 and #663), which outlives the searcher. Segments are warmed one after another — a
    /// one-time startup pass whose per-segment touch is sequential — and the
    /// first error is returned.
    fn warmup(&mut self) -> Result<()> {
        for reader in &self.readers {
            (self.make_searcher)(reader.clone())?.warmup()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::storage::memory::MemoryStorage;
    use crate::vector::index::FlatIndexConfig;
    use crate::vector::index::flat::searcher::FlatVectorSearcher;
    use crate::vector::index::flat::writer::FlatIndexWriter;
    use crate::vector::reader::SimpleVectorReader;
    use crate::vector::search::filter_set::FilterSet;
    use crate::vector::writer::{VectorIndexWriter, VectorIndexWriterConfig};

    /// The vectors of a segment on a line: each document and its place.
    fn on_a_line(places: &[(u64, f32)]) -> Vec<(u64, String, Vector)> {
        places
            .iter()
            .map(|&(doc_id, x)| (doc_id, "f".to_string(), Vector::new(vec![x, 0.0])))
            .collect()
    }

    fn flat_reader(places: &[(u64, f32)]) -> Arc<dyn VectorIndexReader> {
        let config = FlatIndexConfig {
            dimension: 2,
            distance_metric: DistanceMetric::Euclidean,
            normalize_vectors: false,
            ..FlatIndexConfig::default()
        };
        let mut writer = FlatIndexWriter::with_storage(
            config,
            VectorIndexWriterConfig::default(),
            "segment",
            Arc::new(MemoryStorage::default()),
        )
        .unwrap();
        writer.build(on_a_line(places)).unwrap();
        writer.finalize().unwrap();
        writer.write().unwrap();
        writer.build_reader().unwrap()
    }

    /// The documents at the places of their ids.
    fn flat_reader_of(doc_ids: impl IntoIterator<Item = u64>) -> Arc<dyn VectorIndexReader> {
        let places: Vec<(u64, f32)> = doc_ids.into_iter().map(|id| (id, id as f32)).collect();
        flat_reader(&places)
    }

    /// Search `readers`, newest first, for the documents nearest to place 0
    /// among those `allowed`, or all. Returns the hits, and the index of
    /// each segment that was searched.
    fn search(
        readers: &[Arc<dyn VectorIndexReader>],
        allowed: Option<&[u64]>,
    ) -> (Vec<u64>, Vec<usize>) {
        let searched = Arc::new(Mutex::new(Vec::new()));
        let order: Vec<Arc<dyn VectorIndexReader>> = readers.to_vec();
        let record = searched.clone();
        let searcher = SegmentFanoutSearcher::new(readers.to_vec(), None, move |reader| {
            let idx = order.iter().position(|other| Arc::ptr_eq(other, &reader));
            record.lock().unwrap().push(idx.unwrap());
            Ok(Box::new(FlatVectorSearcher::new(reader)?))
        });
        let mut request = VectorIndexQuery::new(Vector::new(vec![0.0, 0.0]))
            .top_k(3)
            .field_name("f".to_string());
        request.filter = allowed.map(|ids| Arc::new(FilterSet::from_doc_ids(ids)));
        let results = searcher.search(&request).unwrap().results;
        let mut searched = std::mem::take(&mut *searched.lock().unwrap());
        searched.sort_unstable();
        (results.iter().map(|hit| hit.doc_id).collect(), searched)
    }

    /// The documents that a filter allows, or `None` for no filter, and what
    /// [`search`] returns with it.
    type Case<'a> = (Option<&'a [u64]>, &'a [u64], &'a [usize]);

    /// Issue #2123: a segment is searched only if the filter allows a
    /// document in its range.
    #[test]
    fn skips_the_segments_that_hold_no_allowed_document() {
        let readers = [
            // 25 has no vector.
            flat_reader_of((20..30).filter(|&id| id != 25)),
            flat_reader_of(10..20),
            flat_reader_of(0..10),
        ];
        let cases: [Case<'_>; 10] = [
            (None, &[0, 1, 2], &[0, 1, 2]),
            (Some(&[1, 11, 21]), &[1, 11, 21], &[0, 1, 2]),
            (Some(&[21, 22]), &[21, 22], &[0]),
            (Some(&[10]), &[10], &[1]),
            (Some(&[19]), &[19], &[1]),
            (Some(&[0]), &[0], &[2]),
            (Some(&[9, 29]), &[9, 29], &[0, 2]),
            // In the range of the first one, which does not hold it.
            (Some(&[25]), &[], &[0]),
            (Some(&[30, 1_000]), &[], &[]),
            (Some(&[]), &[], &[]),
        ];
        for (allowed, hits, searched) in cases {
            let found = search(&readers, allowed);
            assert_eq!(found, (hits.to_vec(), searched.to_vec()), "{allowed:?}");
        }
    }

    /// Issue #2123: a reader that does not know the range of its documents
    /// is searched whatever the filter allows, and asked for newer copies.
    #[test]
    fn searches_a_segment_of_an_unknown_range() {
        let places = [(5, 5.0), (7, 7.0)];
        let simple =
            SimpleVectorReader::new(on_a_line(&places), 2, DistanceMetric::Euclidean).unwrap();
        assert!(simple.doc_id_range().is_none());
        let readers = [
            Arc::new(simple) as Arc<dyn VectorIndexReader>,
            flat_reader(&[(5, 1.0), (6, 6.0)]),
        ];
        assert_eq!(search(&readers, Some(&[6])), (vec![6], vec![0, 1]));
        // The older copy of document 5 is nearer, and left out.
        assert_eq!(search(&readers, None), (vec![5, 6, 7], vec![0, 1]));
    }

    /// Issue #2123: a document that was added again is found in its newest
    /// segment alone, and one that only lies in the range of a newer segment
    /// is found in its own.
    #[test]
    fn the_newest_copy_wins_where_the_ranges_overlap() {
        let readers = [
            flat_reader(&[(3, 50.0), (25, 2.5)]),
            flat_reader_of(20..30),
            flat_reader_of(0..10),
        ];
        // Document 3 moved away, and 25 came near.
        assert_eq!(search(&readers, None).0, [0, 1, 2]);
        assert_eq!(search(&readers, Some(&[3, 4, 25])).0, [25, 4, 3]);
        let found = search(&readers, Some(&[4, 24]));
        assert_eq!(found, (vec![4, 24], vec![0, 1, 2]));
    }
}
