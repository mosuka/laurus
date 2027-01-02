//! Per-segment view of an [`InvertedIndexReader`] for the per-segment
//! fanout search path (#476 Phase 1), and for counting a query's matches
//! segment by segment (Issue #1856).
//!
//! [`PerSegmentReaderView`] adapts a [`SegmentReader`] reference into
//! a [`LexicalIndexReader`] implementation. It forwards posting / field
//! / document access to the underlying segment, but **injects
//! cross-segment-aggregated** `doc_count`, `max_doc`, and `term_info`
//! `doc_freq` / `total_freq` so the BM25 scorer's IDF reflects the
//! global term rarity rather than the segment-local one.
//!
//! ## Cross-segment scoring semantics
//!
//! | Field | Source | Reason |
//! | ----- | ------ | ------ |
//! | `doc_freq`, `total_freq` (IDF) | global cross-segment aggregate | consistent term-rarity ranking across segments |
//! | `total_docs` (IDF) | global | same |
//! | `avg_field_length` (BM25 TF normaliser) | per-segment | matches the avg the segment's `block_max` factors were anchored against |
//! | `block_max` table | per-segment | computed at write time against the segment's avg, valid as a per-segment scoring bound |
//!
//! Per-segment scoring with cross-segment IDF mirrors how Lucene /
//! Elasticsearch score across shards. Same-doc-id micro-score
//! divergence between segments is accepted: top-K ranking from each
//! segment, then merge.
//!
//! This view exists for *tightness* (keeping `block_max` usable for
//! block-max pruning), not *soundness*: `InvertedIndexReader::term_info`
//! (the cross-segment aggregate this view deliberately avoids for
//! `max_score_factor`/`block_max`) already drops those fields to a safe
//! `0.0`/empty whenever it cannot prove they are a valid bound against the
//! `avg_field_length` a caller would actually score with (#1120) — so a
//! caller using the aggregate reader directly is never unsound, only
//! potentially looser than this per-segment view.
//!
//! ## Why this matters for #476
//!
//! `InvertedIndexReader::term_info`'s cross-segment aggregation
//! returns an empty `block_max` `Vec` when more than one segment
//! matches (PR-D's safety fallback against under-bounded
//! `block_max_score_at`). With this view the per-segment block_max
//! flows through unchanged because the BM25 scorer is built with
//! per-segment avg, restoring block-max pruning (PR-F) on each segment.

use std::any::Any;
use std::sync::{Arc, RwLock};

use ahash::AHashMap;
use roaring::RoaringTreemap;

use crate::error::Result;
use crate::lexical::core::document::Document;
use crate::lexical::index::inverted::core::automaton::Automaton;
use crate::lexical::index::inverted::filter_docs::FilterDocs;
use crate::lexical::index::inverted::query_cache::{CachedFilter, OnMiss, SearchFilters};
use crate::lexical::index::inverted::reader::{
    InvertedIndexReader, SegmentFieldLengths, SegmentReader,
};
use crate::lexical::index::inverted::segment::Membership;
use crate::lexical::index::structures::bkd_tree::BKDTree;
use crate::lexical::query::Query;
use crate::lexical::reader::{
    FieldLengths, FieldStats, LexicalIndexReader, PostingIterator, ReaderTermInfo,
};

/// Cross-segment term-info lookup function. Returns the **global**
/// `doc_freq` and `total_freq` for a `(field, term)` pair so per-segment
/// BM25 scorers see the same IDF every segment uses. Returning `None`
/// signals that no segment has the term — the per-segment view will
/// then also report `None` from its `term_info`.
type GlobalTermInfoFn = dyn Fn(&str, &str) -> Result<Option<ReaderTermInfo>> + Send + Sync;

/// Cross-segment matching-doc-ids lookup function (#764). Resolves a query's
/// matched document set against the **cross-segment** reader's snapshot-scoped
/// query/filter cache, so a filter clause evaluated under this per-segment
/// fanout view reuses the same cache as the top-level reader. The set is that
/// of the **whole index**; the view reads its segment's share of it (Issue
/// #1743). `None` when the reader keeps no cache, or another segment is
/// computing the set (Issue #1884), so that the segment matches the query
/// itself instead of draining the whole index or waiting for the set.
type GlobalMatchingDocIdsFn =
    dyn Fn(&dyn Query, OnMiss) -> Result<Option<Arc<CachedFilter>>> + Send + Sync;

/// What the views of one reader's segments share in one search: the whole
/// reader's `doc_count` and `max_doc`, its term statistics for IDF (#476), and
/// its cached filter sets (#764), each looked up once for all of them (Issue
/// #2131). [`Self::view`] makes the [`PerSegmentReaderView`] of one of the
/// reader's segments.
#[derive(Clone)]
pub(crate) struct SegmentViews {
    doc_count: u64,
    max_doc: u64,
    term_info: Arc<GlobalTermInfoFn>,
    matching_doc_ids: Arc<GlobalMatchingDocIdsFn>,
}

impl SegmentViews {
    /// What the views of `reader`'s segments share. `reader` is the
    /// top-level reader: the views report its `doc_count` and `max_doc`,
    /// look terms up in it, and read its filter cache when it is an
    /// [`InvertedIndexReader`] (otherwise each view matches a filter
    /// itself).
    pub(crate) fn new(reader: &Arc<dyn LexicalIndexReader>) -> Self {
        let term_reader = Arc::clone(reader);
        let cache_reader = Arc::clone(reader);
        let filters = SearchFilters::default();
        SegmentViews {
            doc_count: reader.doc_count(),
            max_doc: reader.max_doc(),
            term_info: Arc::new(
                move |field: &str, term: &str| -> Result<Option<ReaderTermInfo>> {
                    term_reader.term_info(field, term)
                },
            ),
            matching_doc_ids: Arc::new(
                move |query: &dyn Query, on_miss| -> Result<Option<Arc<CachedFilter>>> {
                    match cache_reader.as_any().downcast_ref::<InvertedIndexReader>() {
                        Some(inverted) => {
                            inverted.cached_matching_doc_ids(query, Some(&filters), on_miss)
                        }
                        None => Ok(None),
                    }
                },
            ),
        }
    }

    /// What the views of `reader`'s segments share to run `query`: as
    /// [`Self::new`], with the index-wide statistics of the terms `query`
    /// looks up on a segment ([`Query::collect_scored_terms`]) looked up
    /// in `reader` once, here, instead of by every segment (Issue #2025).
    ///
    /// `reader`'s `term_info` keeps its statistics in one cache behind a
    /// lock, and a segment looks a term up for its scorer and for each
    /// conjunction's `is_empty` and `cost`, so the segments of a fanned-out
    /// search, run at once, contend for it. Lucene builds each term's
    /// statistics once per search in the same way, in `TermQuery`'s
    /// `createWeight`. A term `query` does not list is looked up in
    /// `reader` as [`Self::new`] does.
    ///
    /// # Errors
    ///
    /// Returns an error if a term's statistics cannot be read.
    pub(crate) fn for_query(
        reader: &Arc<dyn LexicalIndexReader>,
        query: &dyn Query,
    ) -> Result<Self> {
        let mut terms = Vec::new();
        query.collect_scored_terms(&mut terms);
        let mut table: AHashMap<String, AHashMap<String, Option<ReaderTermInfo>>> = AHashMap::new();
        for (field, term) in terms {
            if table
                .get(&field)
                .is_some_and(|known| known.contains_key(&term))
            {
                continue;
            }
            let info = reader.term_info(&field, &term)?;
            table.entry(field).or_default().insert(term, info);
        }
        let mut views = Self::new(reader);
        if table.is_empty() {
            return Ok(views);
        }
        let term_reader = Arc::clone(reader);
        views.term_info = Arc::new(
            move |field: &str, term: &str| -> Result<Option<ReaderTermInfo>> {
                if let Some(info) = table.get(field).and_then(|terms| terms.get(term)) {
                    return Ok(info.clone());
                }
                term_reader.term_info(field, term)
            },
        );
        Ok(views)
    }

    /// The view of `segment`, the reader's segment at `position`.
    pub(crate) fn view(
        &self,
        position: usize,
        segment: &Arc<RwLock<SegmentReader>>,
    ) -> PerSegmentReaderView {
        PerSegmentReaderView::new(
            Arc::clone(segment),
            position,
            self.doc_count,
            self.max_doc,
            Arc::clone(&self.term_info),
            Arc::clone(&self.matching_doc_ids),
        )
    }
}

/// Adapter that exposes a single [`SegmentReader`] as a
/// [`LexicalIndexReader`] backed by per-segment posting / field data
/// and cross-segment-global IDF inputs.
///
/// Owns the segment via `Arc<RwLock<SegmentReader>>` and acquires a
/// read lock per method call. This keeps the type `'static` so it
/// can satisfy `LexicalIndexReader`'s `as_any` requirement, and the
/// per-method lock acquisition is not a measurable cost in the
/// fanout path because each rayon worker owns a distinct segment.
pub(crate) struct PerSegmentReaderView {
    segment: Arc<RwLock<SegmentReader>>,
    /// The segment's position in the cross-segment reader.
    position: usize,
    global_doc_count: u64,
    global_max_doc: u64,
    global_term_info_fn: Arc<GlobalTermInfoFn>,
    global_matching_doc_ids_fn: Arc<GlobalMatchingDocIdsFn>,
}

impl PerSegmentReaderView {
    /// Create a view over `segment`, the cross-segment reader's segment at
    /// `position`, that reports the supplied global
    /// `doc_count` / `max_doc`, looks up cross-segment term-info via
    /// `global_term_info_fn`, and resolves cached filter doc-id sets via
    /// `global_matching_doc_ids_fn` (#764).
    pub fn new(
        segment: Arc<RwLock<SegmentReader>>,
        position: usize,
        global_doc_count: u64,
        global_max_doc: u64,
        global_term_info_fn: Arc<GlobalTermInfoFn>,
        global_matching_doc_ids_fn: Arc<GlobalMatchingDocIdsFn>,
    ) -> Self {
        PerSegmentReaderView {
            segment,
            position,
            global_doc_count,
            global_max_doc,
            global_term_info_fn,
            global_matching_doc_ids_fn,
        }
    }

    /// This segment's share of the cached doc-id set for `query` (#764): the
    /// documents of the whole index's set that this segment holds live, which
    /// are read in that set, not copied out of it (Issue #2128).
    ///
    /// The cross-segment reader's cache holds the set of the whole index. A
    /// view must not return it as it is (Issue #1743): the fanout merges the
    /// hits of every segment, so each would return the others' documents too,
    /// and a `MustNot` clause would exclude only the segment's own. The share
    /// is the segment's live documents as
    /// [`SegmentReader::live_doc_ids`] defines them (Issue #1211), so an id
    /// this segment holds deleted is left out even when another segment holds
    /// it live. How many there are is counted once for the set, and kept with
    /// it.
    ///
    /// # Arguments
    ///
    /// * `query` - The (cacheable) filter query whose doc-id set is requested.
    /// * `on_miss` - What to do when the set is not cached.
    ///
    /// # Returns
    ///
    /// This segment's documents of the set, or `None` when the reader keeps
    /// no cache, another segment is computing the set (Issue #1884), or the
    /// segment records no doc ids: the caller then matches the query on this
    /// view instead.
    ///
    /// # Errors
    ///
    /// Returns an error if the set cannot be computed.
    pub(crate) fn matching_doc_ids(
        &self,
        query: &dyn Query,
        on_miss: OnMiss,
    ) -> Result<Option<FilterDocs>> {
        // A segment of unknown membership tells its documents from its stored
        // documents, which its own matcher does not need to read.
        if matches!(
            self.segment.read().unwrap().membership(),
            Membership::Unknown
        ) {
            return Ok(None);
        }
        // Not under this segment's lock: computing the set reads every segment.
        let Some(filter) = (self.global_matching_doc_ids_fn)(query, on_miss)? else {
            return Ok(None);
        };
        let segment = self.segment.read().unwrap();
        Ok(segment.filter_docs(&filter, self.position))
    }
}

impl std::fmt::Debug for PerSegmentReaderView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PerSegmentReaderView")
            .field("global_doc_count", &self.global_doc_count)
            .field("global_max_doc", &self.global_max_doc)
            .finish_non_exhaustive()
    }
}

impl LexicalIndexReader for PerSegmentReaderView {
    fn doc_count(&self) -> u64 {
        // Global cross-segment count so IDF sees the right
        // `total_docs`.
        self.global_doc_count
    }

    fn max_doc(&self) -> u64 {
        self.global_max_doc
    }

    fn is_deleted(&self, doc_id: u64) -> bool {
        // SegmentReader::is_deleted returns Result<bool>; on error or
        // when the bitmap is not loadable we conservatively report
        // `false` (the doc proceeds through scoring) — matching the
        // top-level reader's tolerance for transient I/O issues.
        let seg = self.segment.read().unwrap();
        seg.is_deleted(doc_id).unwrap_or(false)
    }

    fn document(&self, doc_id: u64) -> Result<Option<Document>> {
        let seg = self.segment.read().unwrap();
        seg.document(doc_id)
    }

    fn document_fields(
        &self,
        doc_id: u64,
        field_names: &[&str],
    ) -> Result<Option<std::collections::HashMap<String, crate::data::DataValue>>> {
        // Without this override, the trait default forwards to `document`
        // above and clones every field just to filter it back down --
        // defeating the whole point of `document_fields` (Issue #1047: a
        // DocValues-miss fallback on this per-segment view would otherwise
        // clone the full document per hit).
        let seg = self.segment.read().unwrap();
        seg.document_fields(doc_id, field_names)
    }

    fn doc_ids(&self) -> Result<Vec<u64>> {
        // Segment-local ids (global id values, but only those present in
        // this segment) so stored-document scans stay segment-bounded
        // under the fanout instead of probing `0..global_max_doc` (#994).
        let seg = self.segment.read().unwrap();
        seg.doc_ids()
    }

    fn live_doc_ids(&self) -> Result<Vec<u64>> {
        // This segment's live documents only (Issue #1211). The trait
        // default would probe `scan_doc_ids`, which falls back to
        // `0..global_max_doc` when this segment lists no ids — an empty
        // segment then contributed phantom ids to a MustNot-only query.
        let seg = self.segment.read().unwrap();
        Ok(seg.live_doc_ids()?.iter().collect())
    }

    fn get_doc_value(
        &self,
        field: &str,
        doc_id: u64,
    ) -> Result<Option<crate::lexical::core::field::FieldValue>> {
        // Segment-local DocValues so per-segment field-sorted collection
        // works under the fanout (#944); the trait default returned
        // `None`, which would sort every document as `Null`.
        let seg = self.segment.read().unwrap();
        seg.get_doc_value(field, doc_id)
    }

    fn has_doc_values(&self, field: &str) -> Result<bool> {
        // The segment's error when its DocValues cannot be read (Issue
        // #1906), not a segment without the column.
        let seg = self.segment.read().unwrap();
        seg.doc_values_has_field(field)
    }

    fn point_doc_values(
        &self,
        field: &str,
        dimensions: usize,
    ) -> Result<Option<crate::lexical::reader::PointDocValues>> {
        // This segment's share only (Issue #1951), as `get_bkd_tree` below
        // gives this segment's tree.
        let mut values = crate::lexical::reader::PointDocValues::new();
        let seg = self.segment.read().unwrap();
        if !seg.add_point_doc_values(field, dimensions, &mut values)? {
            return Ok(None);
        }
        Ok(Some(values))
    }

    fn point_columns(
        &self,
        field: &str,
        dimensions: usize,
    ) -> Result<Option<crate::lexical::reader::PointColumns>> {
        // This segment's share only, as `point_doc_values` above.
        let mut columns = crate::lexical::reader::PointColumns::default();
        let seg = self.segment.read().unwrap();
        seg.add_point_column(field, dimensions, &mut columns)?;
        Ok(Some(columns))
    }

    fn term_info_is_authoritative(&self) -> bool {
        // This view answers `term_info` from its own segment's dictionary
        // (Issue #1196); without one, the segment's documents are only
        // reachable through the stored-document scan.
        let seg = self.segment.read().unwrap();
        seg.has_term_dictionary()
    }

    fn term_info(&self, field: &str, term: &str) -> Result<Option<ReaderTermInfo>> {
        // Combine: global doc_freq / total_freq + per-segment posting
        // offset, max_score_factor, and (critically) the per-segment
        // `block_max` slice so block-max pruning (PR-F) works on the
        // per-segment view.
        let local_opt = {
            let seg = self.segment.read().unwrap();
            seg.term_info(field, term)?
        };
        let local = match local_opt {
            Some(li) => li,
            None => return Ok(None),
        };
        let global = (self.global_term_info_fn)(field, term)?;
        let global = match global {
            Some(gi) => gi,
            None => {
                // The segment claims the term but the cross-segment
                // aggregate does not — defensive: fall back to local
                // counts so scoring still produces a result.
                return Ok(Some(ReaderTermInfo {
                    field: field.to_string(),
                    term: term.to_string(),
                    doc_freq: local.doc_frequency,
                    total_freq: local.total_frequency,
                    posting_offset: local.posting_offset,
                    posting_size: local.posting_length,
                    max_score_factor: local.max_score_factor,
                    block_max: local.block_max,
                }));
            }
        };
        Ok(Some(ReaderTermInfo {
            field: field.to_string(),
            term: term.to_string(),
            doc_freq: global.doc_freq,
            total_freq: global.total_freq,
            posting_offset: local.posting_offset,
            posting_size: local.posting_length,
            max_score_factor: local.max_score_factor,
            block_max: local.block_max,
        }))
    }

    fn postings(&self, field: &str, term: &str) -> Result<Option<Box<dyn PostingIterator>>> {
        let seg = self.segment.read().unwrap();
        seg.postings(field, term)
    }

    fn docs_of_matching_terms(
        &self,
        field: &str,
        automaton: &dyn Automaton,
    ) -> Result<Option<RoaringTreemap>> {
        // This segment's documents only: the fanout merges the hits of each
        // segment, so another segment's would be returned twice.
        let seg = self.segment.read().unwrap();
        Ok(Some(seg.docs_of_matching_terms(field, automaton)?))
    }

    fn matching_docs(
        &self,
        field: &str,
        automaton: &dyn Automaton,
    ) -> Result<Option<crate::lexical::reader::MatchingDocs>> {
        let seg = self.segment.read().unwrap();
        Ok(Some(seg.matching_docs(field, automaton)?))
    }

    fn blended_matching_docs(
        &self,
        field: &str,
        automaton: &dyn Automaton,
    ) -> Result<Option<crate::lexical::reader::BlendedDocs>> {
        let seg = self.segment.read().unwrap();
        Ok(Some(seg.blended_matching_docs(field, automaton)?))
    }

    fn matching_terms(
        &self,
        field: &str,
        automaton: &dyn Automaton,
    ) -> Result<Option<Vec<(String, u64)>>> {
        let seg = self.segment.read().unwrap();
        Ok(Some(seg.matching_terms(field, automaton)?))
    }

    fn field_stats(&self, field: &str) -> Result<Option<FieldStats>> {
        // Per-segment avg so the BM25 normaliser matches the avg
        // each block_max factor was anchored against (#403 PR-D
        // would otherwise under-bound).
        let seg = self.segment.read().unwrap();
        seg.field_stats(field)
    }

    fn field_lengths(&self, field: &str) -> Result<Option<Arc<dyn FieldLengths>>> {
        Ok(Some(Arc::new(SegmentFieldLengths::new(
            field,
            [(0, u64::MAX, &self.segment)],
        )?)))
    }

    fn get_bkd_tree(&self, field: &str) -> Result<Option<Arc<dyn BKDTree>>> {
        // Override the trait default (which returns `Ok(None)`) so that
        // BKD-backed queries (geo / geo3d / numeric range) still find
        // hits when the per-segment fanout (#480) routes the query
        // through this view. Without this override the fanout path
        // silently returns 0 hits for every BKD-backed query as soon
        // as the index accumulates two or more segments.
        //
        // Wraps the segment's raw BKD tree in this segment's deletion
        // filter so soft-deleted docs within the segment do not
        // resurface (#400 invariant — must hold per-segment in the
        // fanout path as well).
        let seg = self.segment.read().unwrap();
        seg.get_filtered_bkd_tree(field)
    }

    fn close(&mut self) -> Result<()> {
        // The view does not own the segment — closing is a no-op.
        Ok(())
    }

    fn is_closed(&self) -> bool {
        false
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
