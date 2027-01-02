//! Searcher implementation for executing queries against an index.

use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::time::Duration;

use ahash::AHashMap;
use roaring::RoaringTreemap;

use crate::engine::interrupt::{Interrupt, Site};

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use crate::analysis::analyzer::standard::StandardAnalyzer;
use crate::error::{LaurusError, Result};
use crate::lexical::index::inverted::fanout;
use crate::lexical::index::inverted::maxscore::{MaxScoreExecutor, is_maxscore_eligible};
use crate::lexical::index::inverted::parsed_query_cache::ParsedQueryCache;
use crate::lexical::index::inverted::per_segment_view::SegmentViews;
use crate::lexical::index::inverted::reader::{InvertedIndexReader, SegmentReader};
use crate::lexical::query::Query;
use crate::lexical::query::boolean::{BooleanQuery, Occur};
use crate::lexical::query::clause_sum::ClauseSumScorer;
use crate::lexical::query::collector::{
    Collector, CountCollector, FieldHit, FieldTopK, SharedFloor, SortKey, SortSpec,
    TopDocsCollector, TopFieldCollector,
};
use crate::lexical::query::matcher::Matcher;
use crate::lexical::query::nearest::{DocsQuery, NearestScope};
use crate::lexical::query::parser::LexicalQueryParser;
use crate::lexical::query::scorer::Scorer;
use crate::lexical::query::term::TermQuery;
use crate::lexical::query::{LexicalSearchResults, SearchHit};
use crate::lexical::reader::LexicalIndexReader;
use crate::lexical::search::searcher::{
    LexicalSearchParams, LexicalSearchQuery, LexicalSearchRequest, TotalHits,
};

/// Default capacity (entries) of the per-searcher parsed-DSL query cache
/// (Issue #590) when none is configured.
const DEFAULT_PARSED_QUERY_CACHE_CAPACITY: usize = 1024;

/// A segment's sort-field value range, read from its BKD header (#944).
///
/// `min` / `max` are in the same `f64` space the writer indexed the
/// points in, so a sort key is compared by converting it the same way
/// rather than by converting the range back (which would be lossy for
/// `i64` beyond 2^53 and could prune a segment that should have won).
#[derive(Debug, Clone, Copy)]
struct SegmentSortRange {
    min: f64,
    max: f64,
    /// Whether the segment has as many points as documents. When false,
    /// some document may hold an array, or a value of a type without
    /// points, which can sort after every number, so the range cannot bound
    /// the segment's greatest key. The document may also have no value, and
    /// so rank last (Issue #2154), but the counts do not tell the two apart.
    covers_every_doc: bool,
}

/// Convert a sort key to the `f64` space the BKD points were written in.
///
/// Mirrors the writer's per-type conversions exactly (`Int64 as f64`,
/// `Float64` verbatim, `DateTime` as epoch seconds), so a comparison
/// against [`SegmentSortRange`] is consistent. Types that index no point
/// (text, bool, geo) return `None` and are never pruned.
///
/// # Arguments
///
/// * `value` - The sort key to convert.
///
/// # Returns
///
/// The point-space value, or `None` for types without 1-D points.
fn sort_key_as_point(value: &crate::lexical::core::field::FieldValue) -> Option<f64> {
    use crate::lexical::core::field::FieldValue;

    match value {
        FieldValue::Int64(v) => Some(*v as f64),
        FieldValue::Float64(v) => Some(*v),
        // Same encoding the BKD point uses (#1179), so the pruning floor
        // compares like-for-like with the indexed values.
        FieldValue::DateTime(dt) => Some(crate::lexical::core::datetime::datetime_to_point(dt)),
        _ => None,
    }
}

/// Pruning floor established by a full lead top-K (#944), read off the
/// value the per-segment collector ranked its K-th hit by (#1127) — no
/// DocValues re-read. `None` below `limit` hits or when the K-th key has
/// no point-space image.
fn lead_floor(hits: &[FieldHit], limit: usize) -> Option<f64> {
    if hits.len() < limit {
        return None;
    }
    hits.last()
        .and_then(|worst| sort_key_as_point(&worst.value))
}

/// Whether a segment could still contribute a document that outranks the
/// current K-th best (#944).
///
/// Returns `true` whenever pruning is not provably safe — an unknown
/// range, an unconvertible floor, or a segment whose range does not cover
/// every document all keep the segment in full collection.
///
/// The comparison is strict: a segment whose best value merely *ties* the
/// floor is kept, because the doc-id tie-break in
/// [`compare_sort_key`](crate::lexical::query::collector) could still
/// rank it ahead. Values that collide under `f64` rounding likewise
/// compare equal and are kept.
///
/// # Arguments
///
/// * `range` - The segment's range, or `None` when unknown.
/// * `floor` - The current K-th best key in point space, or `None` while
///   fewer than K hits have been collected.
/// * `ascending` - Sort direction.
///
/// # Returns
///
/// `false` only when the segment provably cannot beat `floor`.
fn segment_can_contribute(
    range: Option<SegmentSortRange>,
    floor: Option<f64>,
    ascending: bool,
) -> bool {
    let (Some(range), Some(floor)) = (range, floor) else {
        return true;
    };

    if ascending {
        // Smallest first, so the segment's best key is its minimum.
        // A document without a value, or with an array, ranks after every
        // number, so the minimum bounds the segment even when it does not
        // cover every document.
        range.min <= floor
    } else {
        // Largest first. A segment that does not cover every document
        // may hold an array, which sorts after every number and would
        // outrank them all, so its maximum cannot bound it.
        !range.covers_every_doc || range.max >= floor
    }
}

/// Index of the segment whose best possible sort key is the strongest,
/// i.e. the one most likely to fill the top-K on its own (#944).
///
/// Only segments with a known range are eligible, so the lead segment
/// always yields a usable floor when it fills K. Returns `None` when no
/// segment has a range, in which case nothing can be pruned anyway.
///
/// # Arguments
///
/// * `ranges` - Per-segment ranges, positionally aligned with the
///   segment list.
/// * `ascending` - Sort direction.
///
/// # Returns
///
/// The index of the most promising segment, or `None`.
fn best_segment_index(ranges: &[Option<SegmentSortRange>], ascending: bool) -> Option<usize> {
    ranges
        .iter()
        .enumerate()
        .filter_map(|(i, r)| r.map(|r| (i, r)))
        .reduce(|best, cur| {
            let better = if ascending {
                cur.1.min < best.1.min
            } else {
                cur.1.max > best.1.max
            };
            if better { cur } else { best }
        })
        .map(|(i, _)| i)
}

/// Whether any segment could be pruned at all, given the tightest floor
/// the lead segment can possibly produce (#944).
///
/// The floor is the lead segment's K-th best key, which can never be
/// stronger than the lead segment's own extreme value. Testing every
/// other segment against that bound therefore answers "could pruning
/// ever fire here?" before any search runs. The answer is optimistic by
/// construction — it assumes the tightest floor the lead could possibly
/// produce — so a `true` here permits the split rather than promising a
/// prune.
///
/// When it cannot — the usual case for a sort field uncorrelated with
/// segment boundaries, where every segment spans the same range — the
/// caller skips the two-wave split and collects every segment in
/// parallel, exactly as it did before this optimization. Uncorrelated
/// data therefore pays nothing for the serialized lead wave.
///
/// # Arguments
///
/// * `ranges` - Per-segment ranges, positionally aligned with the
///   segment list.
/// * `lead` - Index of the lead segment, from [`best_segment_index`].
/// * `ascending` - Sort direction.
///
/// # Returns
///
/// `true` when at least one other segment could be pruned.
fn pruning_is_possible(ranges: &[Option<SegmentSortRange>], lead: usize, ascending: bool) -> bool {
    let Some(lead_range) = ranges.get(lead).copied().flatten() else {
        return false;
    };
    let tightest_floor = if ascending {
        lead_range.min
    } else {
        lead_range.max
    };
    ranges.iter().enumerate().any(|(i, range)| {
        i != lead && !segment_can_contribute(*range, Some(tightest_floor), ascending)
    })
}

/// Read a segment's sort-field range from its BKD header (#944).
///
/// Returns `None` when the field has no BKD tree in this segment (not
/// indexed, or no document carries it), when the tree is not 1-D, or on
/// any read error — all of which mean "range unknown", so the caller
/// keeps the segment.
///
/// # Arguments
///
/// * `segment` - The segment to inspect.
/// * `field_name` - The sort field.
///
/// # Returns
///
/// The segment's range, or `None` when it cannot be determined.
fn segment_sort_range(
    segment: &std::sync::RwLock<crate::lexical::index::inverted::reader::SegmentReader>,
    field_name: &str,
) -> Option<SegmentSortRange> {
    let seg = segment.read().ok()?;
    let tree = seg.get_bkd_tree(field_name).ok()??;
    let (min, max, point_count) = tree.value_range(0)?;
    Some(SegmentSortRange {
        min,
        max,
        // One point each, unless a document without the field offsets one
        // with several values.
        covers_every_doc: point_count == seg.segment_info().doc_count,
    })
}

/// Count a query's matches without scoring or reading field values.
///
/// Used for segments that field-sorted search has proven cannot reach
/// the current top-K: their matches still have to be counted so
/// `total_hits` stays the true match count, but none of the per-document
/// work a full collection performs (term frequency, field length, BM25,
/// DocValues, heap) is needed (#944). Used too by
/// [`InvertedIndexSearcher::count`] for any query counted without a score
/// threshold (Issue #1856).
///
/// Deleted documents are already filtered at posting-decode level, so
/// the walk counts live matches only.
///
/// # Arguments
///
/// * `query` - The query to count matches for, already rewritten against
///   the top-level reader.
/// * `reader` - The reader to count against: the whole reader, or a
///   segment's view.
///
/// # Returns
///
/// The number of matching documents.
fn count_matches_only(
    query: &dyn Query,
    reader: &dyn LexicalIndexReader,
    interrupt: Option<&Interrupt>,
) -> Result<u64> {
    let mut matcher = query.matcher(reader)?;
    let mut count = 0u64;
    while !matcher.is_exhausted() {
        if let Some(interrupt) = interrupt
            && let Err(err) = interrupt.check_every(Site::Count, count)
        {
            // Issue #1980: a search that allows partial results keeps the
            // count so far, which the engine reports as a lower bound.
            interrupt.keep_at_cut(err)?;
            break;
        }
        if matcher.doc_id() == u64::MAX {
            break;
        }
        count += 1;
        if !matcher.next()? {
            break;
        }
    }
    Ok(count)
}

/// What a clause of a `BooleanQuery` contributes to a parallel search.
enum ClauseDocs {
    /// The documents of a scored clause, with their scores.
    Scored(Vec<SearchHit>),
    /// The documents of a clause that is not scored.
    Matched(RoaringTreemap),
}

/// The documents `query` matches, in every segment of `reader`.
///
/// # Arguments
///
/// * `query` - The query to match.
/// * `reader` - The reader to match against.
/// * `deadline` - The deadline of the search, checked as documents are read.
///
/// # Errors
///
/// Returns an error if the query cannot be matched or the deadline has passed.
fn matched_docs(
    query: &dyn Query,
    reader: &dyn LexicalIndexReader,
    deadline: Option<&Interrupt>,
) -> Result<RoaringTreemap> {
    let mut matcher = query.matcher(reader)?;
    let mut docs = RoaringTreemap::new();
    let mut scanned: u64 = 0;
    while !matcher.is_exhausted() {
        if let Some(deadline) = deadline {
            deadline.check_every(Site::Scan, scanned)?;
        }
        scanned = scanned.wrapping_add(1);
        let doc_id = matcher.doc_id();
        if doc_id == u64::MAX {
            break;
        }
        docs.insert(doc_id);
        if !matcher.next()? {
            break;
        }
    }
    Ok(docs)
}

/// How many documents the default loop scores together, in
/// [`read_blocks_until_floor`] and, but for a Boolean query, in the loop that
/// follows it.
const BATCH_SIZE: usize = 8;

#[cfg(test)]
thread_local! {
    /// The batches [`read_blocks_until_floor`] has read on this thread, so
    /// that a test can tell it ran (Issue #588).
    static BLOCK_BATCHES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The matcher-driven loop of `search_with_collector_deadline`: score the
/// documents of `matcher` with `scorer` and give them to `collector`, which
/// is returned.
///
/// SIMD-batched (#506): once the collector has a floor, it gathers `BATCH`
/// per-doc inputs (doc id / TF / field length) and lowers the cross-doc
/// kernel through [`Scorer::batch_score`], whose BM25 override is an `f32x8`
/// SIMD kernel. Other scorers inherit the trait's per-element default, so
/// behaviour is identical there.
///
/// Trade-off: the cumulative early-break (#403 PR-C) and the count-cap
/// `needs_more()` check both consume the latest `min_competitive()`, so
/// batching delays them by up to `BATCH - 1` docs. The buffer flushes also
/// fire before any per-block skip so the skip target stays accurate.
///
/// While the collector has no floor, [`read_blocks_until_floor`] reads whole
/// batches first, one call to the matcher for each batch (Issue #588). This
/// loop goes on from the first batch that starts with a floor, and is the
/// one that skips.
fn score_matches<C: Collector, S: Scorer + ?Sized, const BATCH: usize>(
    matcher: &mut dyn Matcher,
    scorer: &S,
    mut collector: C,
    deadline: Option<&Interrupt>,
) -> Result<C> {
    let mut doc_buf: [u64; BATCH] = [0; BATCH];
    let mut tf_buf: [f32; BATCH] = [0.0; BATCH];
    let mut fl_buf: [f32; BATCH] = [0.0; BATCH];
    let mut score_buf: [f32; BATCH] = [0.0; BATCH];
    let mut n: usize = 0;
    let avg_fl = scorer.avg_field_length();
    // Taken from the scorer that consumes them, so a query wrapping its
    // leaf still scores each document at its own length (#1289). The
    // scorer resolved them once when it was built, so a document's length
    // costs no lock, downcast or field-name lookup (#1298).
    let field_lengths = scorer.field_lengths();

    // Running count of scanned documents, used to throttle the deadline
    // clock read (Issue #600). Starts at 0 so the first iteration checks
    // immediately, which makes a zero/expired budget fail fast.
    let mut scanned: u64 = 0;

    if read_blocks_until_floor(
        matcher,
        scorer,
        &mut collector,
        deadline,
        field_lengths,
        avg_fl,
        &mut scanned,
    )? {
        return Ok(collector);
    }

    // Iterate through matching documents
    while !matcher.is_exhausted() {
        if let Some(d) = deadline
            && let Err(err) = d.check_every(Site::Scan, scanned)
        {
            // Issue #1980: a search that allows partial results keeps
            // what it collected; the buffered batch is flushed below.
            d.keep_at_cut(err)?;
            break;
        }
        scanned = scanned.wrapping_add(1);

        let doc_id = matcher.doc_id();

        if doc_id == u64::MAX {
            break;
        }

        // Block-Max skip-ahead pre-check (#403 PR-E). Before paying
        // the score / field-length cost on this doc, see whether
        // the block containing it is even competitive. The current
        // block's bound (`current_block_max_score`) is non-cumulative
        // — when it falls below the K-th score, jumping past the
        // block via `next_block_boundary` is sound (the global
        // `block_max_score_at` cumulative bound, queried right
        // below, still controls the hard `break`).
        //
        // While the collector has no floor (`NEG_INFINITY`: its top K
        // is not full yet, it counts an exact total, or it only counts),
        // no bound can be at or below it, so nothing can be skipped and
        // the bound is not looked up at all (Issue #1855). With valid
        // boosts (finite, at least 0) no bound is `-inf`, so this
        // changes no result.
        let min_comp = collector.min_competitive();
        if min_comp != f32::NEG_INFINITY && scorer.current_block_max_score(doc_id) <= min_comp {
            // Flush the buffered batch before deciding the skip
            // target. The skip relies on `block_max_score_at`,
            // which factors in the K-th score; that score can only
            // be tight once buffered hits have been collected.
            if n > 0 {
                scorer.batch_score(
                    &doc_buf[..n],
                    &tf_buf[..n],
                    &fl_buf[..n],
                    &mut score_buf[..n],
                )?;
                for i in 0..n {
                    collector.collect(doc_buf[i], score_buf[i])?;
                    if !collector.needs_more() {
                        return Ok(collector);
                    }
                }
                n = 0;
            }
            let min_comp = collector.min_competitive();
            if scorer.block_max_score_at(doc_id) <= min_comp {
                // Cumulative suffix bound already non-competitive
                // → no later block can produce a top-K hit.
                break;
            }
            if let Some(target) = scorer.next_block_boundary(doc_id) {
                if target == u64::MAX || target <= doc_id {
                    break;
                }
                if !matcher.skip_to(target)? || matcher.is_exhausted() {
                    break;
                }
                continue;
            }
            // No per-block info → fall through to existing PR-C
            // break path after scoring this doc.
        }

        // Gather per-doc inputs into the batch buffer, substituting the
        // scorer's avg when no per-doc length is available so the dense
        // SIMD slice stays valid.
        let term_freq = matcher.score_input()?;
        let field_length = field_lengths
            .and_then(|lengths| lengths.get(doc_id))
            .map_or(avg_fl, |len| len as f32);

        doc_buf[n] = doc_id;
        tf_buf[n] = term_freq;
        fl_buf[n] = field_length;
        n += 1;

        if n == BATCH {
            scorer.batch_score(
                &doc_buf[..n],
                &tf_buf[..n],
                &fl_buf[..n],
                &mut score_buf[..n],
            )?;
            let last_doc = doc_buf[n - 1];
            for i in 0..n {
                collector.collect(doc_buf[i], score_buf[i])?;
                if !collector.needs_more() {
                    return Ok(collector);
                }
            }
            n = 0;

            // Cumulative early-break (#403 PR-C) once per batch.
            // The K-th score is at its tightest right after the
            // batch is collected; if the right-cumulative suffix
            // bound has already fallen below it, no later doc can
            // enter the top-K. Without a floor nothing can be cut, so
            // the bound is not looked up (Issue #1855). The floor is
            // read once, as other segments' searches can raise it.
            // Without batches the check of the next document does it.
            let min_comp = collector.min_competitive();
            if BATCH > 1
                && min_comp != f32::NEG_INFINITY
                && scorer.block_max_score_at(last_doc) <= min_comp
            {
                return Ok(collector);
            }
        }

        // Move to next document
        if !matcher.next()? {
            break;
        }
    }

    // Final flush for any partial batch left when the matcher is
    // exhausted (or a `break` above was taken without flushing).
    if n > 0 {
        scorer.batch_score(
            &doc_buf[..n],
            &tf_buf[..n],
            &fl_buf[..n],
            &mut score_buf[..n],
        )?;
        for i in 0..n {
            collector.collect(doc_buf[i], score_buf[i])?;
            if !collector.needs_more() {
                return Ok(collector);
            }
        }
    }

    Ok(collector)
}

/// Read, score and collect whole batches from `matcher` while `collector`
/// has no floor, as [`score_matches`] would one document at a time (Issue
/// #588).
///
/// Without a floor (`min_competitive()` is `-inf`) that loop skips nothing,
/// and on one thread the floor changes only when the loop hands a batch to
/// the collector. So a batch that starts without a floor is read whole: one
/// [`Matcher::fill_block`] and one [`FieldLengths::fill_lengths`] call for the
/// batch, instead of several dynamic calls for each document. It stops before
/// the first batch that starts with a floor, and the default loop goes on
/// from there. It calls `deadline` once for each document it reads, with the
/// running count `scanned` the default loop goes on with.
///
/// The per-segment fanout runs it on each segment, where another segment's
/// search can also raise the floor, which the collectors share (Issue #1866).
/// This function asks for the floor twice per batch rather than about once
/// per document, and the collector reads the shared floor again only after a
/// number of asks, so it can go on reading batches for a while after another
/// segment raised the floor. It then scores documents the default loop would
/// have skipped, none of which can enter the top k, and never skips one the
/// default loop would score.
///
/// Returns whether the search is done: the matcher has no document left, the
/// collector needs no more, or, after a full batch, no later document can beat
/// the floor (the check the default loop makes after each batch).
///
/// It is not inlined: inlined into its caller, it made the searches with a
/// floor, which run only the default loop, cost up to 1.8% more instructions.
///
/// [`Matcher::fill_block`]: crate::lexical::query::matcher::Matcher::fill_block
/// [`FieldLengths::fill_lengths`]: crate::lexical::reader::FieldLengths::fill_lengths
#[inline(never)]
fn read_blocks_until_floor<C: Collector, S: Scorer + ?Sized>(
    matcher: &mut dyn Matcher,
    scorer: &S,
    collector: &mut C,
    deadline: Option<&Interrupt>,
    field_lengths: Option<&dyn crate::lexical::reader::FieldLengths>,
    avg_fl: f32,
    scanned: &mut u64,
) -> Result<bool> {
    let mut doc_buf: [u64; BATCH_SIZE] = [0; BATCH_SIZE];
    let mut tf_buf: [f32; BATCH_SIZE] = [0.0; BATCH_SIZE];
    let mut fl_buf: [f32; BATCH_SIZE] = [0.0; BATCH_SIZE];
    let mut score_buf: [f32; BATCH_SIZE] = [0.0; BATCH_SIZE];
    while collector.min_competitive() == f32::NEG_INFINITY {
        let (got, more) = matcher.fill_block(&mut doc_buf, &mut tf_buf)?;
        // `fill_block` fills the buffer unless no document is left, so the
        // batches start where the default loop's do.
        debug_assert!(
            !more || got == BATCH_SIZE,
            "{got} documents, with some left"
        );
        #[cfg(test)]
        BLOCK_BATCHES.with(|batches| batches.set(batches.get() + 1));
        for _ in 0..got {
            if let Some(d) = deadline
                && let Err(err) = d.check_every(Site::Scan, *scanned)
            {
                // Issue #1980: a search that allows partial results keeps
                // what it collected, without this batch.
                d.keep_at_cut(err)?;
                return Ok(true);
            }
            *scanned = scanned.wrapping_add(1);
        }
        if got > 0 {
            match field_lengths {
                Some(lengths) => lengths.fill_lengths(&doc_buf[..got], avg_fl, &mut fl_buf[..got]),
                None => fl_buf[..got].fill(avg_fl),
            }
            scorer.batch_score(
                &doc_buf[..got],
                &tf_buf[..got],
                &fl_buf[..got],
                &mut score_buf[..got],
            )?;
            for i in 0..got {
                collector.collect(doc_buf[i], score_buf[i])?;
                if !collector.needs_more() {
                    return Ok(true);
                }
            }
        }
        if !more {
            return Ok(true);
        }
        let min_comp = collector.min_competitive();
        if got == BATCH_SIZE
            && min_comp != f32::NEG_INFINITY
            && scorer.block_max_score_at(doc_buf[got - 1]) <= min_comp
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// A top-K search of every segment, for [`fanout::run`]: what
/// [`InvertedIndexSearcher::search_per_segment_fanout`] sets up once for all
/// of them.
struct TopKJobs {
    /// The query, rewritten against the whole reader.
    query: Box<dyn Query>,
    views: SegmentViews,
    segments: Vec<Arc<std::sync::RwLock<SegmentReader>>>,
    /// The hits each segment returns at most.
    k: usize,
    min_score: f32,
    total_hits_threshold: Option<u64>,
    /// The count the segments share, when a total is asked for (Issue #1472).
    shared_total: Option<Arc<AtomicU64>>,
    /// The floor the segments share (Issue #1866).
    shared_floor: Arc<SharedFloor>,
    interrupt: Option<Interrupt>,
}

/// What one thread of a top-K fan-out found in the segments it searched.
struct TopKPart {
    /// The hits of its segments, at most `k` of each, as `(doc id, score)`,
    /// one segment after the other.
    hits: Vec<(u64, f32)>,
    /// Each segment's position, and where its hits end in `hits`.
    ends: Vec<(usize, usize)>,
    /// The matches its segments counted.
    counted: u64,
}

impl fanout::SegmentJobs for TopKJobs {
    type Part = TopKPart;

    fn len(&self) -> usize {
        self.segments.len()
    }

    fn new_part(&self) -> TopKPart {
        TopKPart {
            hits: Vec::new(),
            ends: Vec::new(),
            counted: 0,
        }
    }

    fn search(&self, segment: usize, part: &mut TopKPart) -> Result<()> {
        let interrupt = self.interrupt.as_ref();
        // Issue #1965: the job reads its own search's interrupt where it
        // walks terms or a filter's documents.
        let _entered = Interrupt::enter_or_never(interrupt);
        let view: Arc<dyn LexicalIndexReader> =
            Arc::new(self.views.view(segment, &self.segments[segment]));
        let searcher = InvertedIndexSearcher::from_arc(view);
        let mut collector = TopDocsCollector::with_min_score(self.k, self.min_score)
            .with_total_hits_threshold(self.total_hits_threshold)
            .with_shared_floor(Arc::clone(&self.shared_floor));
        if let Some(total) = &self.shared_total {
            collector = collector.with_shared_total_hits(total.clone());
        }
        // Propagate the deadline so each per-segment search aborts mid-flight
        // too — segments run in parallel, so a single slow segment would
        // otherwise leave the whole fanout unbounded (Issue #600).
        let mut collected = searcher.search_with_collector_deadline(
            self.query.clone_box(),
            collector,
            false,
            interrupt,
        )?;
        // The segments searched after this one see all it counted.
        collected.flush_shared_count();
        part.counted += collected.total_hits();
        let hits = collected.results();
        part.hits
            .extend(hits.iter().map(|hit| (hit.doc_id, hit.score)));
        part.ends.push((segment, part.hits.len()));
        Ok(())
    }
}

/// A field-sorted search of the segments, for [`fanout::run`]: what
/// [`InvertedIndexSearcher::search_field_sorted_fanout`] sets up once for all
/// of them.
struct FieldSortJobs {
    /// The query, rewritten against the whole reader.
    query: Box<dyn Query>,
    views: SegmentViews,
    segments: Vec<Arc<std::sync::RwLock<SegmentReader>>>,
    sort: SortSpec,
    /// The hits each segment returns at most.
    limit: usize,
    min_score: f32,
    interrupt: Option<Interrupt>,
    /// Each segment's range of sort keys and the floor of the lead segment
    /// (#944), when a segment may be ruled out by them.
    prune: Option<(Vec<Option<SegmentSortRange>>, Option<f64>)>,
    /// The positions in `segments` of those left to search.
    to_search: Vec<usize>,
}

/// What one thread of a field-sorted fan-out found in the segments it searched.
#[derive(Default)]
struct FieldSortPart {
    hits: Vec<FieldHit>,
    /// The matches of its segments.
    counted: u64,
}

impl FieldSortJobs {
    /// The top hits and the matches of the segment at `position`.
    fn collect(&self, position: usize) -> Result<FieldSortPart> {
        let interrupt = self.interrupt.as_ref();
        // Issue #1965: as in the per-segment fanout.
        let _entered = Interrupt::enter_or_never(interrupt);
        let view: Arc<dyn LexicalIndexReader> =
            Arc::new(self.views.view(position, &self.segments[position]));
        let searcher = InvertedIndexSearcher::from_arc(view);
        let collector = TopFieldCollector::sorted_by(
            self.limit,
            self.min_score,
            &self.sort,
            searcher.reader.as_ref(),
        );
        let collected = searcher.search_with_collector_deadline(
            self.query.clone_box(),
            collector,
            false,
            interrupt,
        )?;
        let counted = collected.total_hits();
        Ok(FieldSortPart {
            hits: collected.into_field_hits(),
            counted,
        })
    }
}

impl fanout::SegmentJobs for FieldSortJobs {
    type Part = FieldSortPart;

    fn len(&self) -> usize {
        self.to_search.len()
    }

    fn new_part(&self) -> FieldSortPart {
        FieldSortPart::default()
    }

    fn search(&self, segment: usize, part: &mut FieldSortPart) -> Result<()> {
        let position = self.to_search[segment];
        if let Some((ranges, floor)) = &self.prune
            && !segment_can_contribute(ranges[position], *floor, self.sort.ascending)
        {
            // Cannot reach the top-K: count the matches so `total_hits` stays
            // exact, and skip the rest.
            let interrupt = self.interrupt.as_ref();
            let _entered = Interrupt::enter_or_never(interrupt);
            let view = self.views.view(position, &self.segments[position]);
            part.counted += count_matches_only(self.query.as_ref(), &view, interrupt)?;
            return Ok(());
        }
        let found = self.collect(position)?;
        part.counted += found.counted;
        part.hits.extend(found.hits);
        Ok(())
    }
}

/// A count of a query's matches in every segment, for [`fanout::run`].
struct CountJobs {
    /// The query, rewritten against the whole reader.
    query: Box<dyn Query>,
    views: SegmentViews,
    segments: Vec<Arc<std::sync::RwLock<SegmentReader>>>,
    interrupt: Option<Interrupt>,
}

impl fanout::SegmentJobs for CountJobs {
    /// The matches of the segments a thread counted.
    type Part = u64;

    fn len(&self) -> usize {
        self.segments.len()
    }

    fn new_part(&self) -> u64 {
        0
    }

    fn search(&self, segment: usize, counted: &mut u64) -> Result<()> {
        let interrupt = self.interrupt.as_ref();
        let _entered = Interrupt::enter_or_never(interrupt);
        let view = self.views.view(segment, &self.segments[segment]);
        *counted += count_matches_only(self.query.as_ref(), &view, interrupt)?;
        Ok(())
    }
}

/// A searcher that executes queries against an index reader.
#[derive(Debug)]
pub struct InvertedIndexSearcher {
    /// The index reader to search against.
    reader: Arc<dyn LexicalIndexReader>,
    /// Default fields to search if none specified in query.
    default_fields: Vec<String>,
    /// Snapshot-scoped parsed-DSL query cache (Issue #590). The analyzer and
    /// `default_fields` are fixed for this searcher's lifetime, so a DSL string
    /// alone keys it; rebuilt (empty) whenever the store rebuilds the searcher.
    parsed_query_cache: ParsedQueryCache,
}

impl InvertedIndexSearcher {
    /// Create a new searcher with the given index reader.
    pub fn new(reader: Box<dyn LexicalIndexReader>) -> Self {
        InvertedIndexSearcher {
            reader: Arc::from(reader),
            default_fields: Vec::new(),
            parsed_query_cache: ParsedQueryCache::new(DEFAULT_PARSED_QUERY_CACHE_CAPACITY),
        }
    }

    /// Create a new searcher with an `Arc<dyn LexicalIndexReader>`.
    pub fn from_arc(reader: Arc<dyn LexicalIndexReader>) -> Self {
        InvertedIndexSearcher {
            reader,
            default_fields: Vec::new(),
            parsed_query_cache: ParsedQueryCache::new(DEFAULT_PARSED_QUERY_CACHE_CAPACITY),
        }
    }

    /// Set default fields for search.
    pub fn with_default_fields(mut self, fields: Vec<String>) -> Self {
        self.default_fields = fields;
        self
    }

    /// Set the capacity (entries) of the parsed-DSL query cache (Issue #590).
    /// `0` disables the cache. Replaces the default-capacity cache.
    pub fn with_parsed_query_cache_capacity(mut self, capacity: usize) -> Self {
        self.parsed_query_cache = ParsedQueryCache::new(capacity);
        self
    }

    /// Get the index reader.
    pub fn reader(&self) -> &Arc<dyn LexicalIndexReader> {
        &self.reader
    }

    /// Snapshot of the parsed-DSL query cache hit / miss counters (Issue #590).
    pub fn parsed_query_cache_stats(
        &self,
    ) -> crate::lexical::index::inverted::parsed_query_cache::ParsedQueryCacheStats {
        self.parsed_query_cache.stats()
    }

    /// Execute a search with a custom collector.
    pub fn search_with_collector<C: Collector>(
        &self,
        query: Box<dyn Query>,
        collector: C,
    ) -> Result<C> {
        self.search_with_collector_parallel(query, collector, false)
    }

    /// Execute a search with a custom collector, with optional parallel execution.
    pub fn search_with_collector_parallel<C: Collector>(
        &self,
        query: Box<dyn Query>,
        collector: C,
        parallel: bool,
    ) -> Result<C> {
        self.search_with_collector_deadline(query, collector, parallel, None)
    }

    /// Internal search entry point that additionally honours an optional
    /// [`Interrupt`] (Issues #600 and #1965). The public
    /// [`Self::search_with_collector_parallel`] delegates here with
    /// `deadline = None`, so a search without a time limit or a flag pays
    /// nothing; a search with one passes `Some(..)` and every scan loop below
    /// (plus the per-segment fanout it recurses into) stops mid-flight at its
    /// next check once the limit is reached or the flag raised.
    fn search_with_collector_deadline<C: Collector>(
        &self,
        query: Box<dyn Query>,
        collector: C,
        parallel: bool,
        deadline: Option<&Interrupt>,
    ) -> Result<C> {
        // Query rewrite (Issue #613): lower multi-term queries whose terms
        // are scored (a fuzzy one, by default) into Boolean-of-TermQuery
        // ONCE, against the top-level reader, before any gating below. This
        // (a) halves the term-dictionary enumerations (matcher and
        // scorer used to re-enumerate independently), and (b) picks the
        // terms by the index's document frequencies, which the fanout's
        // `PerSegmentReaderView` does not know: it enumerates its own
        // segment's terms. `None` (nothing to rewrite, such as a
        // constant-scored multi-term query, or the reader is itself a
        // per-segment view) keeps the original query; an already-lowered
        // query rewrites to `None`, so the fanout's recursion back into
        // this method is a cheap no-op.
        let (query, bounded) = self.prepared(query)?;
        if let Some(bounded) = bounded {
            let _entered = bounded.enter();
            // Not in parallel, which would run each clause alone, not only on
            // the documents picked.
            return self.search_with_collector_deadline(query, collector, false, Some(&bounded));
        }

        // For BooleanQuery with multiple clauses, try to execute sub-queries
        // in parallel. Not over two or more segments for a query that does
        // not match by segment (Issue #1869): its clauses that do would fan
        // out and score with each segment's average field length, the
        // others on the whole reader with the index's, so `parallel` would
        // change the scores. Such a query runs on the whole reader below, as
        // without `parallel`.
        if parallel
            && let Some(boolean_query) = query.as_any().downcast_ref::<BooleanQuery>()
            && (!self.has_several_segments() || query.matches_by_segment())
        {
            return self.search_boolean_query_parallel(boolean_query, collector, deadline);
        }

        // A search that only ranks its top hits, counting no total or one up
        // to a bound, runs the query's copy for top scores (Issue #2045): a
        // constant-score multi-term query keeps its most frequent terms'
        // lists unread, which the search reads only as far as its floor lets
        // it. A search of every match, an exact total's included, gathers
        // them. The parallel Boolean path above gathers each clause's
        // documents, so it runs the query as it is. The per-segment fanout
        // below comes back here with the copy, which has no copy of its own.
        let query = if collector.bmw_capable() && collector.total_hits_threshold() != Some(u64::MAX)
        {
            query.for_top_scores().unwrap_or(query)
        } else {
            query
        };

        // Per-segment fanout fast path (#476 Phase 1). For multi-
        // segment top-K queries, each segment's `block_max` table is
        // valid as a per-segment scoring bound; running the query
        // independently on each segment via [`PerSegmentReaderView`]
        // lets block-max MaxScore prune on each one. Cross-
        // segment merge collects the per-segment top-K into the
        // caller's collector.
        //
        // The collector's part of this gate is a performance choice, not
        // a soundness one (#1120): a collector that falls through to the
        // cross-segment matcher-driven path below still scores correctly,
        // because `InvertedIndexReader::term_info`'s bound is only ever
        // tight, never unsound, regardless of whether it went through
        // this fanout. The query's part is a soundness one (Issue #1869):
        // a query that does not match by segment, such as the documents that
        // a nearest query picked, which are the index's, would match them on
        // every segment, so it runs on the whole reader below, as
        // `count_unscored` counts it.
        if collector.bmw_capable() && self.has_several_segments() && query.matches_by_segment() {
            return self.search_per_segment_fanout(query, collector, deadline);
        }

        // Block-max MaxScore (Issue #2024), which replaced the Block-Max
        // WAND pivot loop of #475 PR-F: a top-level disjunction of leaves,
        // alone or with `Must` leaves (Issue #2034), or a lone term with
        // `MustNot` clauses, which either may have too (Issue #2127), or a
        // disjunction beside a cached filter (Issue #2131), against a
        // top-K-style collector. When a clause cannot be made for it, or the
        // filter's set is not cached, the query falls through to the
        // matcher-driven loop below, which makes it again.
        if collector.bmw_capable()
            && let Some(form) = is_maxscore_eligible(query.as_ref())
            && let Ok(Some(executor)) = MaxScoreExecutor::new(form, self.reader.as_ref())
        {
            return executor.run(collector, deadline);
        }

        // Default single-threaded execution
        // Create the matcher and scorer in one pass (#996: queries with
        // an expensive shared candidate computation, e.g. geo, build
        // both from a single run of it).
        let (mut matcher, scorer) = query.matcher_scorer(self.reader.as_ref())?;

        // A Boolean query's matcher has summed its clauses' scores, so
        // that its scorer only scales them (Issue #2121): a batch gains it
        // nothing once there is a floor, and holds the floor back.
        match scorer.as_any().downcast_ref::<ClauseSumScorer>() {
            Some(sum) => score_matches::<C, _, 1>(matcher.as_mut(), sum, collector, deadline),
            None => score_matches::<C, dyn Scorer, BATCH_SIZE>(
                matcher.as_mut(),
                scorer.as_ref(),
                collector,
                deadline,
            ),
        }
    }

    /// Execute a top-K query against a multi-segment reader by
    /// fanning out to per-segment searches (#476 Phase 1). Each
    /// segment runs the query through a [`PerSegmentReaderView`],
    /// which lets block-max MaxScore prune on the segment's local
    /// `block_max` table. Results are merged into the caller's
    /// collector.
    ///
    /// Runs only a query that matches by segment
    /// ([`Query::matches_by_segment`]): its matches on the reader are the
    /// union of its matches on each segment, as
    /// [`Self::search_with_collector_deadline`] checks before calling it
    /// (Issue #1869).
    ///
    /// The segments share a floor (Issue #1866): each skips what cannot
    /// reach the largest k-th best score any of them has reached, and a
    /// document that ties it is not skipped, so the merged top K is the
    /// one the segments return without it.
    fn search_per_segment_fanout<C: Collector>(
        &self,
        query: Box<dyn Query>,
        mut collector: C,
        deadline: Option<&Interrupt>,
    ) -> Result<C> {
        // Downcast ensured by the caller, but re-resolve here to
        // borrow the segment list.
        let inverted_reader = self
            .reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .expect("search_per_segment_fanout requires InvertedIndexReader");

        // The views share the whole reader's `doc_count`, `max_doc` and
        // term statistics, so that every segment scores a term with the
        // index's IDF, and its filter cache, so that each view resolves a
        // cacheable filter clause against the cross-segment snapshot cache
        // (#764) and reads its segment's share of the set (Issue #1743),
        // rather than re-walking postings per segment. The statistics of the
        // query's terms are looked up once, here, rather than by every
        // segment against one cache behind one lock (Issue #2025).
        let views = SegmentViews::for_query(&self.reader, query.as_ref())?;

        // Per-segment K. The collector wants `top_k` hits globally;
        // each segment returns up to `top_k` so the merge has the
        // headroom to pick any combination of per-segment hits.
        let per_segment_k = collector.requested_top_k().unwrap_or(10);
        // With a total asked for (Issue #1472), the segments count their
        // matches at or above the caller's `min_score` into one shared
        // count, and none of them prunes before it reaches the threshold,
        // so the index as a whole counts up to it. The caller's collector
        // sees only the forwarded hits, so the sum of the segments' counts
        // replaces its own after the merge. Without one, each segment
        // collects as before.
        let total_hits_threshold = collector.total_hits_threshold();
        let shared_total = total_hits_threshold.map(|_| Arc::new(AtomicU64::new(0)));
        // The segments share their floor (Issue #1866): each skips what
        // cannot reach the largest k-th best score any of them has reached.
        // It is sound because every segment's hits reach the merge below; a
        // fanout that left a segment's hits out could not use it. A search
        // that allows partial results keeps that: a segment cut at its time
        // limit returns the hits it collected, whose k-th best is the floor
        // it published (Issue #1980).
        let shared_floor = Arc::new(SharedFloor::default());
        let segment_min_score = if total_hits_threshold.is_some() {
            collector.min_score()
        } else {
            0.0
        };

        // The calling thread searches segments too, helped by the threads the
        // pool can spare (Issue #2043). Errors from any one segment
        // short-circuit the whole search.
        let parts = fanout::run(TopKJobs {
            query,
            views,
            segments: inverted_reader.segment_readers().to_vec(),
            k: per_segment_k,
            min_score: segment_min_score,
            total_hits_threshold,
            shared_total,
            shared_floor,
            interrupt: deadline.cloned(),
        })?;

        // Merge every segment's top-K into the caller's collector, in the
        // order of the segments, so that what a collector sees does not depend
        // on which thread searched which.
        let counted: u64 = parts.iter().map(|part| part.counted).sum();
        let mut by_segment: Vec<(usize, &[(u64, f32)])> = parts
            .iter()
            .flat_map(|part| {
                let mut start = 0;
                part.ends.iter().map(move |&(segment, end)| {
                    let hits = &part.hits[start..end];
                    start = end;
                    (segment, hits)
                })
            })
            .collect();
        by_segment.sort_unstable_by_key(|&(segment, _)| segment);
        for &(doc_id, score) in by_segment.into_iter().flat_map(|(_, hits)| hits) {
            collector.collect(doc_id, score)?;
            if !collector.needs_more() {
                break;
            }
        }
        if total_hits_threshold.is_some() {
            collector.set_total_hits(counted);
        }
        Ok(collector)
    }

    /// Whether the reader is an [`InvertedIndexReader`] of two or more
    /// segments, which a search can run segment by segment.
    fn has_several_segments(&self) -> bool {
        self.reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .is_some_and(|r| r.segment_count() >= 2)
    }

    /// Search sorted by a field, or by a distance: through [`Self::search_field_sorted_fanout`]
    /// when the reader has two or more segments and the query matches by
    /// segment, and with a [`TopFieldCollector`] on the whole reader
    /// otherwise. A query that does not match by segment, such as the
    /// documents that a nearest query picked, which are the index's, would
    /// match them on every segment (Issue #1869).
    ///
    /// # Arguments
    ///
    /// * `query` - The query to execute. It is rewritten here against the
    ///   reader, so that [`Query::matches_by_segment`] is asked of the
    ///   rewritten query.
    /// * `sort` - What to sort by, and in which order.
    /// * `params` - The search parameters: the limit, the minimum score and
    ///   whether a `BooleanQuery` may run its clauses in parallel.
    /// * `deadline` - Optional cooperative deadline.
    ///
    /// # Returns
    ///
    /// The field-ordered hits and the true total match count.
    fn search_field_sorted(
        &self,
        query: Box<dyn Query>,
        sort: &SortSpec,
        params: &LexicalSearchParams,
        deadline: Option<&Interrupt>,
    ) -> Result<(Vec<SearchHit>, u64)> {
        let (query, bounded) = self.prepared(query)?;
        if let Some(bounded) = bounded {
            let _entered = bounded.enter();
            // Not in parallel, as in `search_with_collector_deadline`.
            let params = LexicalSearchParams {
                parallel: false,
                ..params.clone()
            };
            return self.search_field_sorted(query, sort, &params, Some(&bounded));
        }
        if self.has_several_segments() && query.matches_by_segment() {
            return self.search_field_sorted_fanout(
                query,
                sort,
                params.limit,
                params.min_score,
                deadline,
            );
        }
        let collector = TopFieldCollector::sorted_by(
            params.limit,
            params.min_score,
            sort,
            self.reader.as_ref(),
        );
        let collected =
            self.search_with_collector_deadline(query, collector, params.parallel, deadline)?;
        Ok((collected.results(), collected.total_hits()))
    }

    /// Field-sorted per-segment fanout (#944 Phase A).
    ///
    /// Runs only a query that matches by segment
    /// ([`Query::matches_by_segment`]), as [`Self::search_field_sorted`]
    /// chooses (Issue #1869).
    ///
    /// Runs the query independently on every segment with a per-segment
    /// [`TopFieldCollector`], on this thread and those the pool can spare
    /// (Issue #2051; one after the other on wasm), then merges the
    /// per-segment top-K through a reader-free `FieldTopK` on the sort
    /// values each collector already ranked by (#1127), so the merge
    /// performs no DocValues or stored-document reads. Ordering —
    /// including the doc-id tie-break — matches the single-pass path
    /// exactly because both go through the same comparator.
    ///
    /// `total_hits` sums the per-segment totals: segments partition the
    /// live documents (tombstoned copies are filtered at posting-decode
    /// level), so the documented true-match-count contract for
    /// field-sorted searches is preserved.
    ///
    /// The generic [`Self::search_per_segment_fanout`] is deliberately
    /// not reused: it is gated on `bmw_capable()` and hard-codes a
    /// per-segment [`TopDocsCollector`], both of which are
    /// score-competitiveness concepts that do not apply to field sort.
    ///
    /// # Arguments
    ///
    /// * `query` - The query to execute on each segment, already rewritten
    ///   against the top-level reader.
    /// * `sort` - What to sort by, and in which order.
    /// * `limit` - Global top-K (also the per-segment K, so the merge
    ///   can pick any combination of per-segment hits).
    /// * `min_score` - Minimum score threshold, applied per segment.
    /// * `deadline` - Optional cooperative deadline, propagated to each
    ///   per-segment search.
    ///
    /// # Returns
    ///
    /// The merged, field-ordered hits and the true total match count.
    fn search_field_sorted_fanout(
        &self,
        query: Box<dyn Query>,
        sort: &SortSpec,
        limit: usize,
        min_score: f32,
        deadline: Option<&Interrupt>,
    ) -> Result<(Vec<SearchHit>, u64)> {
        let inverted_reader = self
            .reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .expect("search_field_sorted_fanout requires InvertedIndexReader");

        // The caller, `search_field_sorted`, rewrote `query` against the
        // top-level reader (Issue #1314), as `search_with_collector_deadline`
        // does for the score-sorted path (#613). Each segment below is
        // searched through a `PerSegmentReaderView`, which does not see the
        // other segments' postings (so a multi-term query would pick its top
        // terms, and `SynonymQuery`/`MultiFieldQuery::CombinedFields` would
        // blend, by their own segment's document frequency only). Rewritten
        // once against the top-level reader, every downstream use of
        // `query` in this function (and the pruning branch's
        // `count_matches_only` call) picks up the index's terms and
        // statistics. The views look the statistics of its terms up once,
        // here, rather than in every segment (Issue #2025).

        let views = SegmentViews::for_query(&self.reader, query.as_ref())?;
        let segments = inverted_reader.segment_readers().to_vec();

        let ascending = sort.ascending;

        // Pruning needs an exact match count from the pruned segments to
        // keep `total_hits` true, and a matcher-only walk can only
        // deliver that when no score threshold applies. The ranges are of
        // the field's values, which say nothing of a distance (Issue #2143).
        let pruned_by = match &sort.key {
            SortKey::Field(name) if min_score <= 0.0 && segments.len() > 1 => Some(name),
            _ => None,
        };

        // Per-segment sort-field ranges, read from the BKD headers in
        // O(1) each (#944). A segment whose best possible key cannot
        // beat the running K-th best only needs its matches counted.
        let ranges: Vec<Option<SegmentSortRange>> = match pruned_by {
            Some(field_name) => segments
                .iter()
                .map(|seg| segment_sort_range(seg, field_name))
                .collect(),
            None => Vec::new(),
        };

        // Collect one segment fully first so later ones have a floor to
        // be pruned against — the most promising one, so the floor is as
        // tight as possible. With time-correlated data (segment-per-
        // commit over a timestamp or monotonic id) this segment holds
        // the whole answer and every other one is pruned.
        //
        // Splitting the fan-out into two waves serializes the lead
        // segment, so it is only worth doing when the ranges actually
        // permit pruning. Otherwise every segment stays in the single
        // parallel wave below, which is exactly the unpruned path.
        let lead = best_segment_index(&ranges, ascending)
            .filter(|&idx| pruning_is_possible(&ranges, idx, ascending));
        let mut jobs = FieldSortJobs {
            query,
            views,
            segments,
            sort: sort.clone(),
            limit,
            min_score,
            interrupt: deadline.cloned(),
            prune: None,
            to_search: Vec::new(),
        };

        // Wave 1: the lead segment, establishing the floor.
        let lead_part = match lead {
            Some(idx) => {
                let part = jobs.collect(idx)?;
                // The K-th best of a full per-segment top-K: nothing
                // ranked below it can enter the global top-K either.
                let floor = lead_floor(&part.hits, limit);
                jobs.prune = Some((ranges, floor));
                Some(part)
            }
            None => None,
        };

        // Wave 2: everything else, on this thread and the pool's (Issue
        // #2051), pruned against the floor.
        jobs.to_search = (0..jobs.segments.len())
            .filter(|&i| Some(i) != lead)
            .collect();
        let parts = fanout::run(jobs)?;

        // Merge on the values the per-segment collectors already ranked
        // by: `FieldTopK` has no reader, so this step performs no
        // DocValues or stored-document reads (#1127). Same comparator +
        // doc-id tie-break as the single-pass path. `min_score` was
        // already applied per segment.
        let mut merged = FieldTopK::new(limit, sort);
        let mut total_hits = 0u64;
        for part in parts.into_iter().chain(lead_part) {
            total_hits += part.counted;
            for hit in part.hits {
                merged.push(hit);
            }
        }
        Ok((merged.sorted_search_hits(), total_hits))
    }

    /// Execute a BooleanQuery with parallel sub-query execution.
    ///
    /// Each clause is executed in parallel, then boolean logic is applied:
    /// - Must/Filter: intersection (all must match)
    /// - Should: counted (adds score if matching; at least
    ///   minimum_should_match of them required, Issue #2035, or one of them
    ///   with a value of 0 and no Must or Filter clause)
    /// - MustNot: exclusion (removes matching documents)
    fn search_boolean_query_parallel<C: Collector>(
        &self,
        boolean_query: &BooleanQuery,
        mut collector: C,
        deadline: Option<&Interrupt>,
    ) -> Result<C> {
        let clauses = boolean_query.clauses();

        if clauses.is_empty() {
            return Ok(collector);
        }

        // More `Should` clauses required than there are matches nothing
        // (Issue #2035), as the sequential matcher does: before the
        // single-clause shortcut, which would run a lone `Must` clause.
        let minimum_should_match = boolean_query.minimum_should_match();
        let should_count = clauses
            .iter()
            .filter(|clause| clause.occur == Occur::Should)
            .count();
        if minimum_should_match > should_count {
            return Ok(collector);
        }

        // MustNot-only booleans have no positive clause to parallelize:
        // the per-clause merge below would invert a single negation (the
        // single-clause shortcut runs the negated query as-is) or return
        // nothing (the survivor set starts empty without Must/Should
        // hits). Route them through the serial matcher path, whose
        // universe is the present-live doc set (#997).
        if clauses.iter().all(|clause| clause.occur == Occur::MustNot) {
            return self.search_with_collector_deadline(
                boolean_query.clone_box(),
                collector,
                false,
                deadline,
            );
        }

        // Single clause: no need for parallel execution. The clause runs
        // standalone, bypassing `BooleanQuery::scorer` (which applies
        // `boolean_query.boost()` via `set_boost`), so the outer boost
        // must be folded into the clause's own boost here (#1290). A lone
        // Filter clause is not scored, so it is matched below.
        let outer_boost = boolean_query.boost();
        if clauses.len() == 1 && clauses[0].occur != Occur::Filter {
            let mut clause_query = clauses[0].query.clone_box();
            if outer_boost != 1.0 {
                clause_query.set_boost(clause_query.boost() * outer_boost);
            }
            return self.search_with_collector_deadline(clause_query, collector, false, deadline);
        }

        // Issue #1980: a clause cut short would let documents an incomplete
        // `MUST_NOT` set excludes through, or score a document without a
        // stopped clause's part, so the clauses of a search that allows
        // partial results fail at a cut, and the search takes no hits from
        // this query.
        let strict = deadline.map(Interrupt::strict);
        let deadline = strict.as_ref();

        // Execute all clauses in parallel, collecting (doc_id, score) per clause
        #[cfg(not(target_arch = "wasm32"))]
        let iter = clauses.par_iter();
        #[cfg(target_arch = "wasm32")]
        let iter = clauses.iter();

        let clause_results: Vec<(Occur, Result<ClauseDocs>)> = iter
            .map(|clause| {
                // Issue #1965: as in the per-segment fanout.
                let _entered = Interrupt::enter_or_never(deadline);
                let result = match clause.occur {
                    // Boolean operations (intersection/union/exclusion) require the
                    // full result set from each clause, so we use an unbounded collector.
                    Occur::Must | Occur::Should => self
                        .search_with_collector_deadline(
                            clause.query.clone_box(),
                            TopDocsCollector::new(usize::MAX),
                            false,
                            deadline,
                        )
                        .map(|c| ClauseDocs::Scored(c.results())),
                    // The documents alone, which a search need not all score: a
                    // multi-term query may limit the terms it scores (Issue #1740).
                    Occur::Filter | Occur::MustNot => {
                        matched_docs(clause.query.as_ref(), self.reader.as_ref(), deadline)
                            .map(ClauseDocs::Matched)
                    }
                };
                (clause.occur, result)
            })
            .collect();

        // Fold each clause's hits into Roaring bitmaps for the set logic (#587)
        // and a flat `(doc_id, score)` list for Must/Should score accumulation.
        // The set operations (AND / ANDNOT / OR) run as Roaring word-walks
        // instead of `HashMap::retain` / `HashSet::remove`, and the final
        // selection is delegated to the collector's bounded top-K heap rather
        // than a full sort over the whole candidate set.
        //
        // Filter clauses contribute to membership only (score 0), so their docs
        // go into `must_bitmaps` but never into `scored_hits`.
        let mut must_bitmaps: Vec<RoaringTreemap> = Vec::new();
        // `should_levels[j]` holds the documents in more than `j` Should
        // clauses, up to the number a document must be in (Issue #2035):
        // each clause's documents lift those of the level below into the
        // level above. With one level, it is the clauses' union.
        let mut should_levels = vec![RoaringTreemap::new(); minimum_should_match.max(1)];
        let mut must_not_bitmap = RoaringTreemap::new();
        let mut scored_hits: Vec<(u64, f32)> = Vec::new();
        let mut first_error: Option<LaurusError> = None;

        for (occur, result) in clause_results {
            match result {
                Ok(docs) => {
                    let bitmap: RoaringTreemap = match docs {
                        ClauseDocs::Scored(hits) => {
                            scored_hits.extend(hits.iter().map(|hit| (hit.doc_id, hit.score)));
                            hits.iter().map(|hit| hit.doc_id).collect()
                        }
                        ClauseDocs::Matched(docs) => docs,
                    };
                    match occur {
                        Occur::Must | Occur::Filter => must_bitmaps.push(bitmap),
                        Occur::Should => {
                            for level in (1..should_levels.len()).rev() {
                                let lifted = &should_levels[level - 1] & &bitmap;
                                should_levels[level] |= lifted;
                            }
                            should_levels[0] |= bitmap;
                        }
                        Occur::MustNot => must_not_bitmap |= bitmap,
                    }
                }
                Err(e) => {
                    if first_error.is_none() {
                        first_error = Some(e);
                    }
                }
            }
        }

        // If any clause produced an error, fail the whole query
        if let Some(e) = first_error {
            return Err(e);
        }

        // The documents in enough Should clauses: `minimum_should_match` of
        // them, or one with a value of 0.
        let should_bitmap = should_levels.pop().unwrap_or_default();
        let has_must = !must_bitmaps.is_empty();

        // Build the survivor membership set via Roaring set operations.
        let mut survivor = if has_must {
            // Intersect smallest-first so the running result shrinks fastest.
            must_bitmaps.sort_unstable_by_key(|b| b.len());
            let mut bitmaps = must_bitmaps.into_iter();
            let mut acc = bitmaps.next().unwrap_or_default();
            for bitmap in bitmaps {
                acc &= &bitmap;
            }
            acc
        } else {
            // No Must/Filter clauses: the documents in enough Should clauses
            // are the candidate set.
            should_bitmap.clone()
        };

        // With minimum_should_match > 0 a Must candidate must also appear in
        // that many Should clauses.
        if has_must && minimum_should_match > 0 {
            survivor &= &should_bitmap;
        }

        // Exclude MustNot documents.
        if !must_not_bitmap.is_empty() {
            survivor -= &must_not_bitmap;
        }

        // Accumulate scores for survivors only (one pass over Must/Should hits),
        // then feed the collector. The collector keeps the top-K via a bounded
        // min-heap, so no full sort over the candidate set is needed.
        let mut score_acc: AHashMap<u64, f32> = AHashMap::with_capacity(survivor.len() as usize);
        for (doc_id, score) in scored_hits {
            if survivor.contains(doc_id) {
                *score_acc.entry(doc_id).or_insert(0.0) += score;
            }
        }

        // Distributes the same way the serial path's `BooleanScorer`
        // applies it: `outer_boost * sum(clause_i) == sum(outer_boost * clause_i)`
        // (#1290).
        for doc_id in survivor.iter() {
            let score = score_acc.get(&doc_id).copied().unwrap_or(0.0) * outer_boost;
            collector.collect(doc_id, score)?;
            if !collector.needs_more() {
                break;
            }
        }

        Ok(collector)
    }

    /// Load documents for search hits.
    fn load_documents(&self, hits: &mut [SearchHit]) -> Result<()> {
        for hit in hits {
            if let Some(doc) = self.reader.document(hit.doc_id)? {
                hit.document = Some(doc);
            }
        }
        Ok(())
    }

    /// Load documents in parallel for better performance.
    ///
    /// # Errors
    ///
    /// Returns the first error of a document's read, as
    /// [`Self::load_documents`] does, rather than leaving that hit without its
    /// document (Issue #1906).
    fn load_documents_parallel(&self, hits: &mut [SearchHit]) -> Result<()> {
        // Use a parallel iterator to load documents
        #[cfg(not(target_arch = "wasm32"))]
        let results: Vec<_> = hits
            .par_iter()
            .map(|hit| (hit.doc_id, self.reader.document(hit.doc_id)))
            .collect();
        #[cfg(target_arch = "wasm32")]
        let results: Vec<_> = hits
            .iter()
            .map(|hit| (hit.doc_id, self.reader.document(hit.doc_id)))
            .collect();

        // Update hits with loaded documents
        for (i, (_, doc_result)) in results.into_iter().enumerate() {
            if let Some(doc) = doc_result? {
                hits[i].document = Some(doc);
            }
        }

        Ok(())
    }

    /// Execute a search under an interrupt: a time limit, a cancellation
    /// flag or both (internal implementation).
    ///
    /// The interrupt is threaded through the scan loops (Issue #600), so
    /// that the search stops mid-flight at the next check once its limit
    /// is reached or its flag raised (Issue #1965), instead of only being
    /// detected after the query has already run to completion as the old
    /// post-hoc `elapsed()` check did.
    fn search_with_timeout_internal(
        &self,
        query: Box<dyn Query>,
        params: &LexicalSearchParams,
        interrupt: &Interrupt,
    ) -> Result<LexicalSearchResults> {
        let deadline = interrupt;
        let threshold = params.track_total_hits.threshold();

        // Create collector based on sort type
        let (mut hits, counted) = match SortSpec::of(&params.sort_by) {
            Some(sort) => self.search_field_sorted(query, &sort, params, Some(deadline))?,
            None => {
                // Use TopDocsCollector for score-based sorting
                let collector = TopDocsCollector::with_min_score(params.limit, params.min_score)
                    .with_total_hits_threshold(threshold);

                let result_collector = self.search_with_collector_deadline(
                    query,
                    collector,
                    params.parallel,
                    Some(deadline),
                )?;

                (result_collector.results(), result_collector.total_hits())
            }
        };

        // Final safety net: the scan loops abort mid-flight on the deadline,
        // but a search that finished just over budget (or spent the time
        // outside a scan loop) is still reported as timed out. A search that
        // allows partial results keeps a finished search whole (Issue #1980).
        if !deadline.accepts_partial_results() {
            deadline.check_at(Site::Scan)?;
        }

        // Load documents if requested
        if params.load_documents {
            if params.parallel && hits.len() > 10 {
                self.load_documents_parallel(&mut hits)?;
            } else {
                self.load_documents(&mut hits)?;
            }
        }

        // No need to sort - already sorted during collection

        // Calculate max score
        let max_score = hits.iter().map(|hit| hit.score).fold(0.0f32, f32::max);

        Ok(LexicalSearchResults {
            hits,
            total_hits: threshold.map(|t| TotalHits::from_count(counted, t)),
            max_score,
        })
    }

    /// Search with the given request.
    pub fn search(&self, request: LexicalSearchRequest) -> Result<LexicalSearchResults> {
        // Convert DSL query to Query object if necessary
        let query = match &request.query {
            LexicalSearchQuery::Dsl(dsl_string) => {
                // Parsed-query cache (#590): a popular DSL string is parsed once
                // per snapshot and reused via `clone_box` (cheap — refcount
                // bumps for boolean clause subtrees). The analyzer and
                // `default_fields` are fixed for this searcher, so the DSL
                // string alone keys the cache.
                if let Some(cached) = self.parsed_query_cache.get(dsl_string) {
                    cached.clone_box()
                } else {
                    // Get analyzer from reader
                    let analyzer = if let Some(inverted_index_reader) =
                        self.reader.as_any().downcast_ref::<InvertedIndexReader>()
                    {
                        inverted_index_reader.analyzer().clone()
                    } else {
                        // Fallback to standard analyzer
                        Arc::new(StandardAnalyzer::new()?)
                    };

                    // Parse DSL string into Query object
                    let mut parser = LexicalQueryParser::new(analyzer.clone());
                    if !self.default_fields.is_empty() {
                        parser = parser.with_default_fields(self.default_fields.clone());
                    }
                    let parsed: Arc<dyn Query> = Arc::from(parser.parse(dsl_string)?);
                    self.parsed_query_cache
                        .put(dsl_string.clone(), parsed.clone());
                    parsed.clone_box()
                }
            }
            LexicalSearchQuery::Obj(q) => q.clone_box(),
        };

        // Issue #1550: reject a boost that is not finite or is negative
        // before anything returns early (an empty query below), so the
        // outcome does not depend on the data.
        query.validate_boosts()?;

        // Check if query is empty
        let threshold = request.params.track_total_hits.threshold();
        if query.is_empty(self.reader.as_ref())? {
            return Ok(LexicalSearchResults {
                hits: Vec::new(),
                total_hits: threshold.map(|_| TotalHits::exact(0)),
                max_score: 0.0,
            });
        }

        // Issue #1965: the caller's interrupt, with its time limit brought
        // forward to the request's `timeout_ms` when that is sooner. It is
        // this thread's current one while the search runs, so that the
        // loops behind the query traits (a multi-term query's walk over the
        // terms) read it, and it is threaded through the scan loops.
        let interrupt = match request.params.timeout_ms {
            Some(timeout_ms) => Interrupt::current()
                .tightened(Duration::from_millis(timeout_ms), || {
                    format!("the lexical timeout_ms of {timeout_ms} ms")
                }),
            None => Interrupt::current(),
        };
        let _entered = interrupt.enter();
        if !interrupt.is_never() {
            self.search_with_timeout_internal(query, &request.params, &interrupt)
        } else {
            // Check if we should use field-based sorting during collection
            match SortSpec::of(&request.params.sort_by) {
                Some(sort) => {
                    let (mut hits, counted) =
                        self.search_field_sorted(query, &sort, &request.params, None)?;

                    // Load documents if requested
                    if request.params.load_documents {
                        self.load_documents(&mut hits)?;
                    }

                    // No need to sort - already sorted by TopFieldCollector during collection

                    // Calculate max score
                    let max_score = hits.iter().map(|hit| hit.score).fold(0.0f32, f32::max);

                    // A field sort never prunes, so the count is exact; the
                    // total caps it at the threshold all the same.
                    Ok(LexicalSearchResults {
                        hits,
                        total_hits: threshold.map(|t| TotalHits::from_count(counted, t)),
                        max_score,
                    })
                }
                None => {
                    // Use TopDocsCollector for score-based sorting
                    let collector = TopDocsCollector::with_min_score(
                        request.params.limit,
                        request.params.min_score,
                    )
                    .with_total_hits_threshold(threshold);
                    let result_collector = self.search_with_collector_parallel(
                        query,
                        collector,
                        request.params.parallel,
                    )?;

                    let mut hits = result_collector.results();
                    let counted = result_collector.total_hits();

                    // Load documents if requested
                    if request.params.load_documents {
                        self.load_documents(&mut hits)?;
                    }

                    // No need to sort - already sorted by score in TopDocsCollector

                    // Calculate max score
                    let max_score = hits.iter().map(|hit| hit.score).fold(0.0f32, f32::max);

                    Ok(LexicalSearchResults {
                        hits,
                        total_hits: threshold.map(|t| TotalHits::from_count(counted, t)),
                        max_score,
                    })
                }
            }
        }
    }

    /// Count documents matching the request.
    ///
    /// With a positive `min_score`, only documents with a score equal to or
    /// greater than it are counted, so every match is scored, on the whole
    /// reader. Without one (a `min_score` of 0 or less, or NaN), nothing is
    /// scored (Issue #1856): the query is rewritten once against this reader,
    /// as a search rewrites it, and its matches are counted segment by
    /// segment, in parallel, when
    /// [`Query::matches_by_segment`] allows it, or on the whole reader
    /// otherwise. A bare [`TermQuery`] over an index without deletions is
    /// answered from its document frequency (Issue #610).
    ///
    /// Without a threshold, a match whose score would be NaN is counted, as
    /// a search's exact total counts it, and an error that only scoring
    /// raises is not returned. The request's `limit`, `sort` and
    /// `timeout_ms` are not used.
    pub fn count(&self, request: LexicalSearchRequest) -> Result<u64> {
        let lexical_query = request.query;

        // Parse DSL string if needed
        let query = if let LexicalSearchQuery::Dsl(_) = &lexical_query {
            // Get analyzer from reader
            let analyzer = if let Some(inverted_index_reader) =
                self.reader.as_any().downcast_ref::<InvertedIndexReader>()
            {
                inverted_index_reader.analyzer().clone()
            } else {
                // Fallback to standard analyzer
                Arc::new(StandardAnalyzer::new()?)
            };

            // Parse DSL string into Query object
            lexical_query.into_query(&analyzer)?
        } else {
            match lexical_query {
                LexicalSearchQuery::Obj(q) => q,
                _ => unreachable!(),
            }
        };

        // Issue #1550: reject a boost that is not finite or is negative
        // before an empty query or the shortcuts below return, as a search
        // rejects it, though a count without a threshold scores nothing.
        query.validate_boosts()?;

        // Check if query is empty
        if query.is_empty(self.reader.as_ref())? {
            return Ok(0);
        }

        // Only a positive threshold leaves a match out. A NaN one leaves
        // none out, as the collectors' `score < min_score` does not.
        let thresholded = request.params.min_score > 0.0;

        // O(1) fast path (Issue #610): a bare `TermQuery` with no score
        // threshold over a reader with no deletions equals the term's document
        // frequency, which is already stored in the term dictionary — so the
        // full posting-list walk the slow path performs is unnecessary.
        //
        // All three guards are required for correctness; if any fails we fall
        // through to the slow path, so the fast path can never miscount:
        // - no threshold: with a positive one each doc's score must be
        //   computed, so a count cannot come from `doc_freq` alone.
        // - `!has_effective_deletions()`: the term dictionary's `doc_freq`
        //   counts raw postings, including deleted docs, whereas the slow path
        //   filters deletions out, so the two agree only when no document the
        //   index holds is deleted. This used to be `doc_count() == max_doc()`,
        //   which a segment with gaps in its id range satisfied while it had
        //   deletions (Issue #1211); the predicate is now exact, and treats a
        //   segment of unknown membership with any deletion bit as deleted.
        // - the query is exactly a `TermQuery` (not a Boolean/phrase/etc.).
        // - `term_info_is_authoritative()`: a segment without a term
        //   dictionary matches through the stored-document scan but is
        //   absent from `doc_freq` (Issue #1196), so only a fully indexed
        //   reader may answer from the dictionary.
        if !thresholded
            && !self.reader.has_effective_deletions()
            && self.reader.term_info_is_authoritative()
            && let Some(term_query) = query.as_any().downcast_ref::<TermQuery>()
        {
            return self
                .reader
                .term_doc_freq(term_query.field(), term_query.term());
        }

        if thresholded {
            let collector = CountCollector::with_min_score(request.params.min_score);
            return Ok(self.search_with_collector(query, collector)?.total_hits());
        }
        self.count_unscored(query)
    }

    /// `query` as a search of this reader runs it: rewritten
    /// ([`Query::rewrite`]), then with the documents that its nearest queries
    /// pick in their place ([`Query::pick_nearest`], Issue #2142). They are
    /// picked after the rewrite, so that the clauses beside them match what
    /// they match in the search: a fuzzy clause, its most frequent terms.
    ///
    /// # Returns
    ///
    /// The query, and, when the time limit of a search that allows partial
    /// results (Issue #1980) is reached by then, the interrupt to run
    /// it under instead of the search's: without the time limit, which would
    /// stop it at its first document. The query then matches none but the
    /// documents picked by then, and looks at no others when it does not run
    /// its clauses in parallel; a clause that gathers its documents before it
    /// gives one still gathers them.
    ///
    /// # Errors
    ///
    /// Returns an error if the query cannot be rewritten or the documents
    /// cannot be picked.
    fn prepared(&self, query: Box<dyn Query>) -> Result<(Box<dyn Query>, Option<Interrupt>)> {
        let query = query.rewrite(self.reader.as_ref())?.unwrap_or(query);
        if !query.has_nearest() {
            return Ok((query, None));
        }
        let scope = NearestScope::of_search();
        let picked = query.pick_nearest(self.reader.as_ref(), &scope)?;
        let query = picked.unwrap_or(query);
        if !scope.was_cut() {
            // The limit may have been reached since a pick last checked it,
            // when the documents are found but not returned yet.
            match Interrupt::check_current(Site::Nearest) {
                Ok(()) => return Ok((query, None)),
                Err(err) => Interrupt::keep_current_at_cut(err)?,
            }
        }
        let docs = scope.picked_docs();
        let interrupt = Some(Interrupt::current().flag_only());
        if docs.is_empty() {
            return Ok((Box::new(DocsQuery::new(docs)), interrupt));
        }
        let mut bounded = BooleanQuery::new();
        bounded.add_must(query);
        bounded.add_filter(Box::new(DocsQuery::new(docs)));
        Ok((Box::new(bounded), interrupt))
    }

    /// Count `query`'s matches without scoring them (Issue #1856).
    ///
    /// The query is rewritten once against this reader, as
    /// [`Self::search_with_collector`] rewrites it, so that a multi-term
    /// query counts the terms a search would score. On an
    /// [`InvertedIndexReader`] of two or more segments, a query whose
    /// [`Query::matches_by_segment`] holds is counted on each segment's
    /// view, on this thread and those the pool can spare (Issue #2051; one
    /// after the other on wasm32), and the counts are summed: the segments
    /// hold disjoint live documents. Any other is counted on the whole
    /// reader.
    ///
    /// # Arguments
    ///
    /// * `query` - The query to count matches for.
    ///
    /// # Returns
    ///
    /// The number of matching documents, or the first error of a segment,
    /// in segment order.
    fn count_unscored(&self, query: Box<dyn Query>) -> Result<u64> {
        // Issue #1965: the caller's interrupt, which the rewrite below and
        // the count of each segment check.
        let interrupt = Interrupt::current();
        let interrupt = (!interrupt.is_never()).then_some(&interrupt);
        let (query, bounded) = self.prepared(query)?;
        if let Some(bounded) = bounded {
            let _entered = bounded.enter();
            return self.count_unscored(query);
        }
        if query.matches_by_segment()
            && let Some(inverted_reader) =
                self.reader.as_any().downcast_ref::<InvertedIndexReader>()
            && inverted_reader.segment_count() >= 2
        {
            // The statistics of the query's terms, looked up once for every
            // segment's `is_empty` and `cost` (Issue #2025).
            let views = SegmentViews::for_query(&self.reader, query.as_ref())?;
            let counts = fanout::run(CountJobs {
                query,
                views,
                segments: inverted_reader.segment_readers().to_vec(),
                interrupt: interrupt.cloned(),
            })?;
            return Ok(counts.into_iter().sum());
        }
        count_matches_only(query.as_ref(), self.reader.as_ref(), interrupt)
    }
}

// Implement LexicalSearcher trait for InvertedIndexSearcher
impl crate::lexical::search::searcher::LexicalSearcher for InvertedIndexSearcher {
    fn search(&self, request: LexicalSearchRequest) -> Result<LexicalSearchResults> {
        InvertedIndexSearcher::search(self, request)
    }

    fn count(
        &self,
        request: crate::lexical::search::searcher::LexicalSearchRequest,
    ) -> Result<u64> {
        InvertedIndexSearcher::count(self, request)
    }

    fn live_doc_ids_for_term(&self, field: &str, term: &str) -> Result<Option<Vec<u64>>> {
        match self.reader.as_any().downcast_ref::<InvertedIndexReader>() {
            Some(reader) => reader.live_doc_ids_for_term(field, term),
            None => Ok(None),
        }
    }

    fn doc_values_batch(
        &self,
        field: &str,
        doc_ids: &[u64],
    ) -> Result<Vec<crate::lexical::search::searcher::DocValueLookup>> {
        match self.reader.as_any().downcast_ref::<InvertedIndexReader>() {
            Some(reader) => reader.doc_values_batch(field, doc_ids),
            None => Ok(vec![
                crate::lexical::search::searcher::DocValueLookup::Unknown;
                doc_ids.len()
            ]),
        }
    }

    fn highlight_tokens_batch(
        &self,
        field: &str,
        doc_ids: &[u64],
    ) -> Result<Vec<crate::lexical::search::searcher::HighlightTokensLookup>> {
        match self.reader.as_any().downcast_ref::<InvertedIndexReader>() {
            Some(reader) => reader.highlight_tokens_batch(field, doc_ids),
            None => Ok(vec![
                crate::lexical::search::searcher::HighlightTokensLookup::Unknown;
                doc_ids.len()
            ]),
        }
    }

    fn matching_doc_ids(&self, query: Box<dyn Query>) -> Result<Arc<roaring::RoaringTreemap>> {
        // The common case: the reader is an `InvertedIndexReader`, which owns
        // the snapshot-scoped query/filter cache (Issue #578) and serves
        // cacheable queries without re-walking posting lists.
        if let Some(inverted_reader) = self.reader.as_any().downcast_ref::<InvertedIndexReader>() {
            return inverted_reader.matching_doc_ids(query.as_ref());
        }
        // Fallback for a non-inverted reader (e.g. a transient
        // `PerSegmentReaderView`): no snapshot cache is available, so drain the
        // matcher directly using the shared helper.
        let matcher = query.matcher(self.reader.as_ref())?;
        let bitmap = crate::lexical::index::inverted::query_cache::drain_matcher(matcher)?;
        Ok(Arc::new(bitmap))
    }

    fn index_reader(&self) -> Option<Arc<dyn LexicalIndexReader>> {
        Some(Arc::clone(&self.reader))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexical::index::inverted::fanout::test_hooks::with_own_count;
    use crate::lexical::index::inverted::per_segment_view::PerSegmentReaderView;
    use crate::lexical::index::inverted::reader::{InvertedIndexReader, InvertedIndexReaderConfig};
    use crate::lexical::query::boolean::{BooleanClause, BooleanQuery, BooleanQueryBuilder};
    use crate::lexical::query::term::TermQuery;
    use crate::lexical::search::searcher::TrackTotalHits;

    use crate::storage::memory::MemoryStorage;
    use crate::storage::memory::MemoryStorageConfig;
    use std::sync::Arc;

    /// A budget of the filter cache, in bytes, that holds every set of these
    /// tests.
    const FILTER_CACHE: usize = 1 << 20;

    /// A budget of the filter cache, in bytes, that holds a key, but no set
    /// of these tests that has a document.
    const TOO_SMALL: usize = 300;

    #[allow(dead_code)]
    fn create_test_searcher() -> InvertedIndexSearcher {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let reader = Box::new(
            InvertedIndexReader::new(vec![], storage, InvertedIndexReaderConfig::default())
                .unwrap(),
        );
        InvertedIndexSearcher::new(reader)
    }

    #[test]
    fn test_searcher_creation() {
        let searcher = create_test_searcher();

        // Verify searcher has a valid reader
        let reader = searcher.reader();
        assert!(Arc::strong_count(reader) >= 1, "Reader should be valid");

        // Verify reader has expected initial state
        assert_eq!(
            reader.doc_count(),
            0,
            "New searcher should have 0 documents"
        );
    }

    #[test]
    fn test_search_term_query() {
        let searcher = create_test_searcher();
        let query = Box::new(TermQuery::new("title", "hello")) as Box<dyn Query>;

        let request = LexicalSearchRequest::new(query).track_total_hits(TrackTotalHits::Exact);
        let results = searcher.search(request).unwrap();

        // Should return empty results for non-existent terms
        assert_eq!(results.hits.len(), 0);
        assert_eq!(results.total_hits.unwrap().value, 0);
        assert_eq!(results.max_score, 0.0);
    }

    #[test]
    fn test_search_boolean_query() {
        let searcher = create_test_searcher();

        let query = Box::new(
            BooleanQueryBuilder::new()
                .must(Box::new(TermQuery::new("title", "hello")))
                .should(Box::new(TermQuery::new("body", "world")))
                .build(),
        ) as Box<dyn Query>;

        let request = LexicalSearchRequest::new(query).track_total_hits(TrackTotalHits::Exact);
        let results = searcher.search(request).unwrap();

        // Should return empty results for non-existent terms
        assert_eq!(results.hits.len(), 0);
        assert_eq!(results.total_hits.unwrap().value, 0);
        assert_eq!(results.max_score, 0.0);
    }

    #[test]
    fn test_search_with_config() {
        let searcher = create_test_searcher();
        let query = Box::new(TermQuery::new("title", "hello")) as Box<dyn Query>;

        let request = LexicalSearchRequest::new(query)
            .limit(5)
            .min_score(0.5)
            .load_documents(false)
            .track_total_hits(TrackTotalHits::Exact);

        let results = searcher.search(request).unwrap();

        // Should respect configuration
        assert_eq!(results.hits.len(), 0);
        assert_eq!(results.total_hits.unwrap().value, 0);
    }

    #[test]
    fn test_count_query() {
        let searcher = create_test_searcher();
        let query = Box::new(TermQuery::new("title", "hello")) as Box<dyn Query>;

        let count = searcher.count(LexicalSearchRequest::new(query)).unwrap();

        // Should return 0 for non-existent terms
        assert_eq!(count, 0);
    }

    #[test]
    fn test_search_with_timeout() {
        let searcher = create_test_searcher();
        let query = Box::new(TermQuery::new("title", "hello")) as Box<dyn Query>;

        let request = LexicalSearchRequest::new(query)
            .timeout_ms(1000) // 1 second timeout
            .track_total_hits(TrackTotalHits::Exact);

        let results = searcher.search(request).unwrap();

        // Should complete within timeout
        assert_eq!(results.hits.len(), 0);
        assert_eq!(results.total_hits.unwrap().value, 0);
    }

    /// Build a searcher over a populated index. `segments` commits the docs in
    /// that many batches so we can exercise both the single-segment scan loop
    /// and the multi-segment fanout (Issue #600).
    fn populated_searcher(segments: usize) -> InvertedIndexSearcher {
        use crate::analysis::analyzer::standard::StandardAnalyzer;
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::inverted::{InvertedIndex, InvertedIndexConfig};

        // Through the index (#1024): a standalone writer registers its
        // segments nowhere, so durable fixtures go through the real path.
        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexConfig {
            analyzer: Arc::new(StandardAnalyzer::new().unwrap()),
            ..Default::default()
        };
        let index = InvertedIndex::create(storage, config).unwrap();
        let mut writer = index.writer().unwrap();
        let per_segment = 200;
        for seg in 0..segments.max(1) {
            for i in 0..per_segment {
                let n = seg * per_segment + i;
                writer
                    .add_document(
                        crate::Document::builder()
                            .add_text("content", format!("hello world doc {n}"))
                            .build(),
                    )
                    .unwrap();
            }
            writer.commit().unwrap();
        }
        InvertedIndexSearcher::from_arc(index.reader().unwrap())
    }

    #[test]
    fn search_with_zero_timeout_interrupts_real_docs() {
        // With real matches the scan loop is entered, so the first deadline
        // check (scanned == 0) fires on an already-spent zero budget — proving
        // the timeout interrupts the search rather than only being reported
        // after it completes (Issue #600). A zero budget is spent from the
        // start, even if the clock has not advanced (#1227).
        let searcher = populated_searcher(1);
        let query = Box::new(TermQuery::new("content", "hello")) as Box<dyn Query>;
        let request = LexicalSearchRequest::new(query).timeout_ms(0);

        let err = searcher.search(request).unwrap_err();
        assert!(
            matches!(&err, LaurusError::DeadlineExceeded(message)
                if message == "the request ran past the lexical timeout_ms of 0 ms"),
            "expected a timeout error, got: {err}"
        );
    }

    /// The documents of a clause that is not scored are read under the
    /// deadline (Issue #1740).
    #[test]
    fn matched_docs_honours_the_deadline() {
        let searcher = populated_searcher(2);
        let reader = searcher.reader().as_ref();
        let query = TermQuery::new("content", "hello");
        let docs = matched_docs(&query, reader, None).unwrap();
        assert_eq!(docs.len(), 400);

        let spent = Interrupt::after(Duration::ZERO, "a spent limit");
        let err = matched_docs(&query, reader, Some(&spent)).unwrap_err();
        assert!(matches!(err, LaurusError::DeadlineExceeded(_)), "{err}");
    }

    /// Over several segments, filter clauses alone select each document once,
    /// in parallel or not (Issue #1743): each segment used to return the
    /// documents of every segment.
    #[test]
    fn filter_clauses_alone_select_each_document_once() {
        let searcher = populated_searcher(2);
        for parallel in [false, true] {
            for filters in 1..=2 {
                let mut query = BooleanQueryBuilder::new();
                for _ in 0..filters {
                    query = query.filter(Box::new(TermQuery::new("content", "hello")));
                }
                let hits = searcher
                    .search_with_collector_parallel(
                        Box::new(query.build()),
                        TopDocsCollector::new(1000),
                        parallel,
                    )
                    .unwrap()
                    .results();
                let ids: std::collections::BTreeSet<u64> =
                    hits.iter().map(|hit| hit.doc_id).collect();
                let what = format!("{filters} filters, parallel {parallel}");
                assert_eq!(hits.len(), 400, "{what}");
                assert_eq!(ids.len(), 400, "{what}");
            }
        }
    }

    /// Issue #580: over several segments a `ConstantScoreQuery` selects each
    /// document once, in parallel or not: at the top of a search, scoring
    /// its constant; in a `Filter` clause, scoring 0; and in a `Must` clause
    /// with a constant of 0, which is rewritten into a filter, or of 2.
    #[test]
    fn a_constant_score_query_selects_each_document_once() {
        use crate::lexical::query::constant_score::ConstantScoreQuery;

        let searcher = populated_searcher(2);
        let constant = |score: f32| -> Box<dyn Query> {
            Box::new(
                ConstantScoreQuery::new(Box::new(TermQuery::new("content", "hello")))
                    .with_boost(score),
            )
        };
        for parallel in [false, true] {
            let cases: [(&str, Box<dyn Query>, f32); 4] = [
                ("at the top", constant(2.0), 2.0),
                (
                    "in a Filter clause",
                    Box::new(BooleanQueryBuilder::new().filter(constant(2.0)).build()),
                    0.0,
                ),
                (
                    "in a Must clause of 0",
                    Box::new(BooleanQueryBuilder::new().must(constant(0.0)).build()),
                    0.0,
                ),
                (
                    "in a Must clause of 2",
                    Box::new(BooleanQueryBuilder::new().must(constant(2.0)).build()),
                    2.0,
                ),
            ];
            for (what, query, score) in cases {
                let hits = searcher
                    .search_with_collector_parallel(query, TopDocsCollector::new(1000), parallel)
                    .unwrap()
                    .results();
                let ids: std::collections::BTreeSet<u64> =
                    hits.iter().map(|hit| hit.doc_id).collect();
                let what = format!("{what}, parallel {parallel}");
                assert_eq!(hits.len(), 400, "{what}");
                assert_eq!(ids.len(), 400, "{what}");
                assert!(
                    hits.iter().all(|hit| hit.score == score),
                    "{what}: every hit scores {score}"
                );
            }
        }
    }

    /// A view's share of a cached set is the documents its segment holds live
    /// (Issue #1743): of its range, or of its recorded ids, minus its
    /// deletions, even for an id another segment holds live. The set keeps how
    /// many they are for each segment (Issue #2128).
    #[test]
    fn a_views_share_of_a_cached_set_is_its_segments_live_documents() {
        use crate::lexical::index::inverted::filter_docs::FilterDocs;
        use crate::lexical::index::inverted::per_segment_view::{
            PerSegmentReaderView, SegmentViews,
        };
        use crate::lexical::index::inverted::query_cache::{CachedFilter, OnMiss};
        use crate::lexical::index::inverted::segment::Membership;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::builder().build()).unwrap();
        let doc = || crate::Document::builder().add_text("body", "word").build();
        for ids in [&[0u64, 1, 2, 3][..], &[10, 12, 14], &[11, 13]] {
            for id in ids {
                store.upsert_document(*id, doc()).unwrap();
            }
            store.commit().unwrap();
        }
        // 12 goes; 1 moves to a fourth segment.
        store.delete_document_by_internal_id(12).unwrap();
        store.upsert_document(1, doc()).unwrap();
        store.commit().unwrap();

        let reader = store.reader_for_tests().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        let read = |docs: FilterDocs| -> Vec<u64> {
            let mut matcher = docs.matcher();
            let mut ids = Vec::new();
            while !matcher.is_exhausted() {
                ids.push(matcher.doc_id());
                matcher.next().unwrap();
            }
            assert_eq!(matcher.cost(), ids.len() as u64, "the count of {ids:?}");
            ids
        };
        let query = TermQuery::new("body", "word");
        // A set that has ids no segment holds live.
        let whole = Arc::new(CachedFilter::new(Arc::new((0..=20).collect()), 4));
        // The reader's own set, which each segment asks its cache for.
        let views = SegmentViews::new(&reader);
        // Twice: the counts are there the second time.
        for time in ["first", "second"] {
            let mut shares = Vec::new();
            for (position, segment) in inverted.segment_readers().iter().enumerate() {
                let kind = match segment.read().unwrap().membership() {
                    Membership::Range => "range",
                    Membership::Set(_) => "set",
                    Membership::Empty => "empty",
                    Membership::Unknown => "unknown",
                };
                let whole = Arc::clone(&whole);
                let view = PerSegmentReaderView::new(
                    Arc::clone(segment),
                    position,
                    inverted.doc_count(),
                    inverted.max_doc(),
                    Arc::new(|_: &str, _: &str| Ok(None)),
                    Arc::new(move |_: &dyn Query, _| Ok(Some(Arc::clone(&whole)))),
                );
                let compute = OnMiss::Compute;
                let share = read(view.matching_doc_ids(&query, compute).unwrap().unwrap());
                let view = views.view(position, segment);
                let of_reader = read(view.matching_doc_ids(&query, compute).unwrap().unwrap());
                assert_eq!(of_reader, share, "{time} time, segment {position}");
                shares.push((kind, share));
            }
            assert_eq!(
                shares,
                [
                    ("range", vec![0, 2, 3]),
                    ("set", vec![10, 14]),
                    ("set", vec![11, 13]),
                    ("range", vec![1]),
                ],
                "{time} time"
            );
        }

        // Of any set, smaller or larger than the segment, the share is what it
        // has in common with the segment's live documents.
        let sets: Vec<RoaringTreemap> = vec![
            RoaringTreemap::new(),
            [1].into_iter().collect(),
            [0, 1, 2].into_iter().collect(),
            [2, 11, 12].into_iter().collect(),
            [9, 10, 12, 14, 15].into_iter().collect(),
            [3, 4, 5, 10, 11].into_iter().collect(),
            (0..=20).collect(),
            (11..=13).collect(),
        ];
        for segment in inverted.segment_readers() {
            let segment = segment.read().unwrap();
            let live = segment.live_doc_ids().unwrap();
            for docs in &sets {
                let filter = CachedFilter::new(Arc::new(docs.clone()), 1);
                assert_eq!(
                    read(segment.filter_docs(&filter, 0).unwrap()),
                    (&live & docs).iter().collect::<Vec<_>>(),
                    "{:?} of {:?}",
                    docs.iter().collect::<Vec<_>>(),
                    live.iter().collect::<Vec<_>>()
                );
            }
        }
    }

    /// A segment that records no doc ids, and a reader that keeps no cache,
    /// give a view no set: its own matcher selects the segment's documents,
    /// and no set of the whole index is drained per segment (Issue #1743).
    #[test]
    fn a_view_without_a_cache_or_recorded_ids_matches_the_filter_itself() {
        use crate::lexical::index::config::InvertedIndexConfig;
        use crate::lexical::index::inverted::per_segment_view::PerSegmentReaderView;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;
        use crate::storage::Storage;

        let doc = || crate::Document::builder().add_text("body", "word").build();
        let filter = || -> Box<dyn Query> {
            Box::new(
                BooleanQueryBuilder::new()
                    .filter(Box::new(TermQuery::new("body", "word")))
                    .build(),
            )
        };
        for (budget, recorded) in [(FILTER_CACHE, false), (0, true)] {
            let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
            let config = LexicalIndexConfig::Inverted(InvertedIndexConfig {
                use_compound: false,
                max_filter_cache_memory: budget,
                ..Default::default()
            });
            let store = LexicalStore::new(storage.clone(), config).unwrap();
            // {1, 3} has a gap, so it needs its recorded ids to tell them.
            for ids in [&[1u64, 3][..], &[2], &[4, 5]] {
                for id in ids {
                    store.upsert_document(*id, doc()).unwrap();
                }
                store.commit().unwrap();
            }
            if !recorded {
                for file in storage.list_files().unwrap() {
                    if file.ends_with(".ids") || file.ends_with(".norms") {
                        storage.delete_file(&file).unwrap();
                    }
                }
                store.refresh().unwrap();
            }
            let what = format!("budget {budget}, recorded ids {recorded}");

            let reader = store.reader_for_tests().unwrap();
            let inverted = reader
                .as_any()
                .downcast_ref::<InvertedIndexReader>()
                .unwrap();
            let segment = &inverted.segment_readers()[0];
            let reader_arc = Arc::clone(&reader);
            let view = PerSegmentReaderView::new(
                Arc::clone(segment),
                0,
                inverted.doc_count(),
                inverted.max_doc(),
                Arc::new(|_: &str, _: &str| Ok(None)),
                Arc::new(move |query: &dyn Query, on_miss| {
                    reader_arc
                        .as_any()
                        .downcast_ref::<InvertedIndexReader>()
                        .unwrap()
                        .cached_matching_doc_ids(query, None, on_miss)
                }),
            );
            let share = view
                .matching_doc_ids(
                    &TermQuery::new("body", "word"),
                    crate::lexical::index::inverted::query_cache::OnMiss::Compute,
                )
                .unwrap();
            assert!(share.is_none(), "{what}: {share:?}");
            let before = inverted.query_cache_stats();

            let searcher = InvertedIndexSearcher::from_arc(Arc::clone(&reader));
            let hits = searcher
                .search_with_collector(filter(), TopDocsCollector::new(100))
                .unwrap()
                .results();
            let mut ids: Vec<u64> = hits.iter().map(|hit| hit.doc_id).collect();
            ids.sort_unstable();
            assert_eq!(ids, [1, 2, 3, 4, 5], "{what}");
            if budget == 0 {
                assert_eq!(
                    inverted.query_cache_stats(),
                    before,
                    "{what}: the views looked a set up"
                );
            }
        }
    }

    /// In a parallel search a lone Filter clause selects documents without a
    /// score, as several do (Issue #1740).
    #[test]
    fn a_lone_filter_clause_in_parallel_gives_no_score() {
        let searcher = populated_searcher(2);
        for filters in 1..=2 {
            let mut query = BooleanQueryBuilder::new();
            for _ in 0..filters {
                query = query.filter(Box::new(TermQuery::new("content", "hello")));
            }
            let collector = searcher
                .search_with_collector_parallel(
                    Box::new(query.build()),
                    TopDocsCollector::new(1000),
                    true,
                )
                .unwrap();
            let hits = collector.results();
            assert_eq!(hits.len(), 400, "{filters} filters");
            assert!(hits.iter().all(|hit| hit.score == 0.0), "{filters} filters");
        }
    }

    #[test]
    fn search_with_zero_timeout_interrupts_multi_segment_fanout() {
        // The per-segment fanout must honour the deadline too (a single slow
        // segment would otherwise leave the parallel fanout unbounded). Each
        // segment's first check fires on the zero budget, even if the clock
        // has not advanced (#1227).
        let searcher = populated_searcher(3);
        let query = Box::new(TermQuery::new("content", "hello")) as Box<dyn Query>;
        let request = LexicalSearchRequest::new(query).timeout_ms(0);

        let err = searcher.search(request).unwrap_err();
        assert!(
            matches!(&err, LaurusError::DeadlineExceeded(message)
                if message == "the request ran past the lexical timeout_ms of 0 ms"),
            "expected a timeout error, got: {err}"
        );
    }

    /// [`populated_searcher`] of three segments whose documents also hold
    /// their number in `n`, rising from one segment to the next, to sort by.
    fn sortable_searcher() -> InvertedIndexSearcher {
        use crate::analysis::analyzer::standard::StandardAnalyzer;
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::inverted::{InvertedIndex, InvertedIndexConfig};

        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexConfig {
            analyzer: Arc::new(StandardAnalyzer::new().unwrap()),
            ..Default::default()
        };
        let index = InvertedIndex::create(storage, config).unwrap();
        let mut writer = index.writer().unwrap();
        for segment in 0..3 {
            for i in 0..200 {
                let n = segment * 200 + i;
                writer
                    .add_document(
                        crate::Document::builder()
                            .add_text("content", format!("hello world doc {n}"))
                            .add_integer("n", n)
                            .build(),
                    )
                    .unwrap();
            }
            writer.commit().unwrap();
        }
        InvertedIndexSearcher::from_arc(index.reader().unwrap())
    }

    /// A constant-scored wildcard over `content` (`doc` in every document).
    fn wildcard() -> Box<dyn Query> {
        Box::new(crate::lexical::query::wildcard::WildcardQuery::new("content", "do*").unwrap())
    }

    /// Issue #1965: the lexical `timeout_ms` bounds the walk over a field's
    /// terms that a multi-term query takes, not only the scan loops: the
    /// searcher makes its limit the thread's current interrupt while it
    /// runs. The caller's interrupt holds a flag that is never raised, to see
    /// where the search stopped.
    #[test]
    fn the_lexical_timeout_bounds_the_walk_over_the_terms() {
        use crate::engine::interrupt::{CancelFlag, test_hooks};

        let searcher = populated_searcher(1);
        let flag = CancelFlag::new();
        let armed = test_hooks::arm(&flag, None);
        let _caller = Interrupt::never().cancelled_by(&flag).enter();
        let err = searcher
            .search(LexicalSearchRequest::new(wildcard()).timeout_ms(0))
            .unwrap_err();
        assert!(
            matches!(&err, LaurusError::DeadlineExceeded(message)
                if message == "the request ran past the lexical timeout_ms of 0 ms"),
            "{err:?}"
        );
        assert_eq!(
            armed.stops().first(),
            Some(&Site::Terms),
            "stopped at {:?}",
            armed.stops()
        );
    }

    /// Issue #1965: each job of a search reads the search's interrupt, not
    /// the one current on the thread that runs it. On a pool of one thread,
    /// where another request's cancelled interrupt is current, the jobs of
    /// the per-segment fanout and of a Boolean query's parallel clauses walk
    /// the wildcard's terms under this search's interrupt, which is not
    /// cancelled.
    #[test]
    fn the_jobs_of_a_search_read_its_interrupt() {
        use crate::engine::interrupt::{CancelFlag, test_hooks};

        let other = CancelFlag::new();
        other.raise();
        let other_armed = test_hooks::arm(&other, None);
        let own = Interrupt::never().cancelled_by(&CancelFlag::new());
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        pool.install(|| {
            let _other = Interrupt::never().cancelled_by(&other).enter();
            // Three segments: the per-segment fanout.
            let fanned = populated_searcher(3);
            let collected = fanned
                .search_with_collector_deadline(
                    wildcard(),
                    TopDocsCollector::new(10),
                    false,
                    Some(&own),
                )
                .unwrap();
            assert_eq!(collected.results().len(), 10);
            // One segment, so that each clause runs in its job alone.
            let single = populated_searcher(1);
            let boolean = Box::new(
                BooleanQueryBuilder::new()
                    .should(wildcard())
                    .filter(wildcard())
                    .build(),
            ) as Box<dyn Query>;
            let collected = single
                .search_with_collector_deadline(
                    boolean,
                    TopDocsCollector::new(10),
                    true,
                    Some(&own),
                )
                .unwrap();
            assert_eq!(collected.results().len(), 10);
            // A field sort over three segments: the first segment's hits on
            // this thread, and the others, which cannot reach its top 10,
            // counted in their jobs.
            let sortable = sortable_searcher();
            let params = LexicalSearchRequest::new(wildcard()).limit(10).params;
            let (hits, counted) = sortable
                .search_field_sorted(
                    wildcard(),
                    &SortSpec::of_field("n", true),
                    &params,
                    Some(&own),
                )
                .unwrap();
            assert_eq!((hits.len(), counted), (10, 600));
        });
        assert_eq!(other_armed.stops(), Vec::<Site>::new());
    }

    /// Issue #1980: a count cut at its time limit keeps what it counted
    /// under the interrupt of a search that allows partial results, which
    /// the engine reports as a lower bound; any other count fails.
    #[test]
    fn a_count_cut_keeps_what_it_counted_only_for_partial_results() {
        use crate::engine::interrupt::{CancelFlag, test_hooks};

        let searcher = populated_searcher(3);
        let both = || {
            Box::new(
                BooleanQueryBuilder::new()
                    .must(Box::new(TermQuery::new("content", "hello")))
                    .must(Box::new(TermQuery::new("content", "doc")))
                    .build(),
            ) as Box<dyn Query>
        };
        let limited = |flag: &CancelFlag| {
            Interrupt::after(Duration::from_secs(3600), "the test's limit").cancelled_by(flag)
        };

        let flag = CancelFlag::new();
        let _armed = test_hooks::expire(&flag, Site::Count, 1);
        let err = {
            let _caller = limited(&flag).enter();
            searcher
                .count(LexicalSearchRequest::new(both()))
                .unwrap_err()
        };
        assert!(matches!(err, LaurusError::DeadlineExceeded(_)), "{err:?}");

        let flag = CancelFlag::new();
        let _armed = test_hooks::expire(&flag, Site::Count, 1);
        let partial = limited(&flag).for_partial_results();
        let count = {
            let _caller = partial.enter();
            searcher.count(LexicalSearchRequest::new(both())).unwrap()
        };
        assert!(count < 600, "{count}");
        assert_eq!(partial.cut().and_then(|cut| cut.site), Some(Site::Count));
    }

    /// Issue #1980: block-max MaxScore keeps what it collected at its
    /// time limit under the interrupt of a search that allows partial
    /// results; any other search fails there.
    #[test]
    fn a_block_max_maxscore_cut_keeps_what_it_collected_only_for_partial_results() {
        use crate::engine::interrupt::{CancelFlag, test_hooks};

        let searcher = populated_searcher(1);
        let either = || {
            Box::new(
                BooleanQueryBuilder::new()
                    .should(Box::new(TermQuery::new("content", "hello")))
                    .should(Box::new(TermQuery::new("content", "doc")))
                    .build(),
            ) as Box<dyn Query>
        };
        assert!(is_maxscore_eligible(either().as_ref()).is_some());
        let limited = |flag: &CancelFlag| {
            Interrupt::after(Duration::from_secs(3600), "the test's limit").cancelled_by(flag)
        };

        let flag = CancelFlag::new();
        let _armed = test_hooks::expire(&flag, Site::Scan, 1);
        let err = {
            let _caller = limited(&flag).enter();
            searcher
                .search(LexicalSearchRequest::new(either()))
                .unwrap_err()
        };
        assert!(matches!(err, LaurusError::DeadlineExceeded(_)), "{err:?}");

        let flag = CancelFlag::new();
        let _armed = test_hooks::expire(&flag, Site::Scan, 1);
        let partial = limited(&flag).for_partial_results();
        let results = {
            let _caller = partial.enter();
            searcher
                .search(LexicalSearchRequest::new(either()))
                .unwrap()
        };
        assert!(results.hits.is_empty(), "cut at its first document");
        assert_eq!(partial.cut().and_then(|cut| cut.site), Some(Site::Scan));
    }

    /// Issue #1965: a count over several segments stops at the caller's
    /// interrupt, in the walk over the terms. The calling thread, where it is
    /// set, does some of the jobs or all of them (Issue #2051), so that this
    /// does not show that a job sets it:
    /// `a_counts_job_reads_its_own_interrupt` does.
    #[test]
    fn a_count_over_several_segments_stops_at_its_interrupt() {
        use crate::engine::interrupt::{CancelFlag, test_hooks};

        let searcher = populated_searcher(3);
        assert_eq!(
            searcher
                .count(LexicalSearchRequest::new(wildcard()))
                .unwrap(),
            600
        );
        let flag = CancelFlag::new();
        flag.raise();
        let armed = test_hooks::arm(&flag, None);
        let err = {
            let _caller = Interrupt::never().cancelled_by(&flag).enter();
            searcher
                .count(LexicalSearchRequest::new(wildcard()))
                .unwrap_err()
        };
        assert!(matches!(err, LaurusError::OperationCancelled(_)), "{err:?}");
        assert!(
            armed.stops().contains(&Site::Terms),
            "stopped at {:?}",
            armed.stops()
        );

        // Two terms walk no terms: the count of each segment stops.
        let both = || {
            Box::new(
                BooleanQueryBuilder::new()
                    .must(Box::new(TermQuery::new("content", "hello")))
                    .must(Box::new(TermQuery::new("content", "doc")))
                    .build(),
            ) as Box<dyn Query>
        };
        assert_eq!(
            searcher.count(LexicalSearchRequest::new(both())).unwrap(),
            600
        );
        let flag = CancelFlag::new();
        flag.raise();
        let armed = test_hooks::arm(&flag, None);
        let err = {
            let _caller = Interrupt::never().cancelled_by(&flag).enter();
            searcher
                .count(LexicalSearchRequest::new(both()))
                .unwrap_err()
        };
        assert!(matches!(err, LaurusError::OperationCancelled(_)), "{err:?}");
        assert_eq!(armed.stops(), [Site::Count]);
    }

    #[test]
    fn search_with_zero_timeout_and_no_matches_times_out() {
        // `hello` keeps the query from being short-circuited as empty before
        // the timeout path, but `absent` has no postings, so the conjunction
        // is an empty matcher and no scan loop is entered. Only the final
        // safety net sees the deadline, and it must treat a zero budget as
        // spent too, even if the clock has not advanced (#1227).
        let searcher = populated_searcher(1);
        let query = Box::new(
            BooleanQueryBuilder::new()
                .must(Box::new(TermQuery::new("content", "hello")))
                .must(Box::new(TermQuery::new("content", "absent")))
                .build(),
        ) as Box<dyn Query>;
        let request = LexicalSearchRequest::new(query).timeout_ms(0);

        let err = searcher.search(request).unwrap_err();
        assert!(
            matches!(&err, LaurusError::DeadlineExceeded(message)
                if message == "the request ran past the lexical timeout_ms of 0 ms"),
            "expected a timeout error, got: {err}"
        );
    }

    #[test]
    fn search_without_timeout_returns_hits() {
        // Regression guard: a search with no timeout still returns results
        // (the deadline path is inert when `timeout_ms` is unset).
        let searcher = populated_searcher(1);
        let query = Box::new(TermQuery::new("content", "hello")) as Box<dyn Query>;

        let results = searcher.search(LexicalSearchRequest::new(query)).unwrap();
        assert!(
            !results.hits.is_empty(),
            "a non-timed search must return matching docs"
        );
    }

    #[test]
    fn test_search_with_collector() {
        let searcher = create_test_searcher();
        let query = Box::new(TermQuery::new("title", "hello"));
        let collector = TopDocsCollector::new(10);

        let result_collector = searcher.search_with_collector(query, collector).unwrap();

        assert_eq!(result_collector.total_hits(), 0);
        assert_eq!(result_collector.results().len(), 0);
    }

    #[test]
    fn test_search_empty_query() {
        let searcher = create_test_searcher();
        // Create a boolean query with no clauses (empty query)
        let query = Box::new(BooleanQuery::new()) as Box<dyn Query>;

        let request = LexicalSearchRequest::new(query).track_total_hits(TrackTotalHits::Exact);
        let results = searcher.search(request).unwrap();

        // Should return empty results for empty query
        assert_eq!(results.hits.len(), 0);
        assert_eq!(results.total_hits.unwrap().value, 0);
        assert_eq!(results.max_score, 0.0);
    }

    #[test]
    fn test_count_empty_query() {
        let searcher = create_test_searcher();
        let query = Box::new(BooleanQuery::new()) as Box<dyn Query>;

        let count = searcher.count(LexicalSearchRequest::new(query)).unwrap();

        // Should return 0 for empty query
        assert_eq!(count, 0);
    }

    #[test]
    fn test_search_request_builder() {
        let query = Box::new(TermQuery::new("title", "hello")) as Box<dyn Query>;

        let request = LexicalSearchRequest::new(query)
            .limit(20)
            .min_score(0.1)
            .load_documents(false)
            .timeout_ms(5000);

        assert_eq!(request.params.limit, 20);
        assert_eq!(request.params.min_score, 0.1);
        assert!(!request.params.load_documents);
        assert_eq!(request.params.timeout_ms, Some(5000));
    }

    /// Wrapper that suppresses the block-max MaxScore dispatch by returning
    /// `bmw_capable() = false`, so we can run the same query against
    /// the existing matcher-driven path for equivalence comparison.
    #[derive(Debug)]
    struct NonBmwTopDocs(TopDocsCollector);

    impl Collector for NonBmwTopDocs {
        fn collect(&mut self, doc_id: u64, score: f32) -> Result<()> {
            self.0.collect(doc_id, score)
        }
        fn results(&self) -> Vec<crate::lexical::query::SearchHit> {
            self.0.results()
        }
        fn total_hits(&self) -> u64 {
            self.0.total_hits()
        }
        fn needs_more(&self) -> bool {
            self.0.needs_more()
        }
        fn min_score(&self) -> f32 {
            self.0.min_score()
        }
        fn min_competitive(&self) -> f32 {
            self.0.min_competitive()
        }
        fn reset(&mut self) {
            self.0.reset()
        }
        // bmw_capable defaults to false → searcher uses the legacy path.
    }

    /// A collector like [`NonBmwTopDocs`] that reports the floor `f32::MIN`
    /// where the collector it wraps has none (`-inf`), so the default loop reads one
    /// document at a time, as it did before Issue #588. The scores' bounds
    /// the loop compares with the floor are at least 0, so this floor skips
    /// nothing; once the wrapped collector has a floor, it reports that one,
    /// and the loop skips as it does.
    #[derive(Debug)]
    struct OneDocumentAtATime(TopDocsCollector);

    impl Collector for OneDocumentAtATime {
        fn collect(&mut self, doc_id: u64, score: f32) -> Result<()> {
            self.0.collect(doc_id, score)
        }
        fn results(&self) -> Vec<crate::lexical::query::SearchHit> {
            self.0.results()
        }
        fn total_hits(&self) -> u64 {
            self.0.total_hits()
        }
        fn needs_more(&self) -> bool {
            self.0.needs_more()
        }
        fn min_score(&self) -> f32 {
            self.0.min_score()
        }
        fn min_competitive(&self) -> f32 {
            let floor = self.0.min_competitive();
            if floor == f32::NEG_INFINITY {
                f32::MIN
            } else {
                floor
            }
        }
        fn reset(&mut self) {
            self.0.reset()
        }
    }

    /// The posting cache lookups, hits and misses, each segment of `reader`
    /// has had, in the segments' order.
    fn posting_lookups(reader: &dyn LexicalIndexReader) -> Vec<u64> {
        let reader = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        reader
            .segment_readers()
            .iter()
            .map(|segment| {
                let stats = segment.read().unwrap().posting_cache_stats();
                stats.hits + stats.misses
            })
            .collect()
    }

    /// Issue #2121: a Boolean query opens each of its terms' lists once in a
    /// segment, scoring its matches from the lists that found them, at any
    /// depth. The first segment holds a match of every query; the second
    /// holds "alpha" and "beta" in different documents, and the third lacks
    /// "beta". A term a segment lacks is looked up too, and a conjunction
    /// looks up none after a clause that matches nothing. A filter's set is
    /// made for the whole index at once (Issue #1743), from a lookup in every
    /// segment.
    #[test]
    fn a_boolean_query_opens_each_term_s_list_once_in_a_segment() {
        use crate::Document;
        use crate::lexical::query::advanced_query::{
            AdvancedQuery, MultiFieldQuery, MultiFieldQueryType,
        };
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        let segments: [&[&str]; 3] = [
            &["alpha beta", "alpha", "beta"],
            &["alpha", "beta"],
            &["alpha", "gamma"],
        ];
        let mut id = 0;
        for texts in segments {
            for text in texts {
                let doc = Document::builder()
                    .add_text("body", *text)
                    .add_text("title", *text)
                    .build();
                store.upsert_document(id, doc).unwrap();
                id += 1;
            }
            store.commit().unwrap();
        }
        let reader = store.reader_for_tests().unwrap();

        let term = |term: &str| -> Box<dyn Query> { Box::new(TermQuery::new("body", term)) };
        let boolean = |clauses: Vec<(Occur, Box<dyn Query>)>| -> Box<dyn Query> {
            let mut query = BooleanQuery::new();
            for (occur, clause) in clauses {
                query.add_clause(BooleanClause::new(clause, occur));
            }
            Box::new(query)
        };
        use Occur::{Filter, Must, MustNot, Should};
        let and = || boolean(vec![(Must, term("alpha")), (Must, term("beta"))]);
        let or = || boolean(vec![(Should, term("alpha")), (Should, term("beta"))]);
        let both_fields = |word: &str| -> Box<dyn Query> {
            Box::new(
                MultiFieldQuery::new(word.to_string())
                    .add_field("body".to_string(), 1.0)
                    .add_field("title".to_string(), 2.0)
                    .query_type(MultiFieldQueryType::MostFields),
            )
        };
        let cases: [(&str, Box<dyn Query>, [u64; 3]); 9] = [
            ("+alpha +beta", and(), [2, 2, 2]),
            (
                "+alpha +beta gamma",
                boolean(vec![
                    (Must, term("alpha")),
                    (Must, term("beta")),
                    (Should, term("gamma")),
                ]),
                [3, 2, 2],
            ),
            (
                "alpha beta -gamma",
                boolean(vec![
                    (Should, term("alpha")),
                    (Should, term("beta")),
                    (MustNot, term("gamma")),
                ]),
                [3, 3, 3],
            ),
            (
                "+(+alpha +beta) #title:alpha",
                boolean(vec![
                    (Must, and()),
                    (Filter, Box::new(TermQuery::new("title", "alpha"))),
                ]),
                [3, 3, 3],
            ),
            (
                "+(+(alpha beta) +title:beta) title:alpha",
                boolean(vec![
                    (
                        Must,
                        boolean(vec![
                            (Must, or()),
                            (Must, Box::new(TermQuery::new("title", "beta"))),
                        ]),
                    ),
                    (Should, Box::new(TermQuery::new("title", "alpha"))),
                ]),
                [4, 4, 3],
            ),
            (
                "+(+alpha +beta), boosted from outside",
                Box::new(AdvancedQuery::new(and()).with_boost(2.0)),
                [2, 2, 2],
            ),
            (
                "+(+alpha +beta), boosted within",
                boolean(vec![(
                    Must,
                    Box::new(AdvancedQuery::new(and()).with_boost(2.0)),
                )]),
                [2, 2, 2],
            ),
            ("alpha in both fields", both_fields("alpha"), [2, 2, 2]),
            (
                "+alpha +(beta in both fields)",
                boolean(vec![(Must, term("alpha")), (Must, both_fields("beta"))]),
                [3, 3, 2],
            ),
        ];
        let mut wrong = Vec::new();
        for (name, query, want) in cases {
            let before = posting_lookups(reader.as_ref());
            assert_eq!(before.len(), 3, "segments of the fixture");
            let hits = InvertedIndexSearcher::from_arc(reader.clone())
                .search_with_collector(query, TopDocsCollector::new(10))
                .unwrap()
                .results();
            assert!(hits.iter().any(|hit| hit.doc_id == 0), "{name}: {hits:?}");
            let lookups: Vec<u64> = posting_lookups(reader.as_ref())
                .iter()
                .zip(&before)
                .map(|(after, before)| after - before)
                .collect();
            if lookups != want {
                wrong.push(format!("{name}: {lookups:?}, want {want:?}"));
            }
        }
        assert!(wrong.is_empty(), "lookups of each segment: {wrong:#?}");
    }

    /// Issue #588: reading whole batches while the collector has no floor
    /// returns what reading one document at a time returns: the same top
    /// documents, with the same score bits, in the same order, and the same
    /// total. Over one segment, whose posting iterator copies a batch at
    /// once, and three, whose merged iterator reads one posting at a time;
    /// for a term, an AND, an OR with `minimum_should_match` 1, and synonym
    /// queries with and without weights; with k of 1, 10 and 1000, counting
    /// no total, up to 5, up to 300 and every match. The first 100 documents
    /// hold the term with the highest frequency, so a search that stops
    /// counting soon gets a floor that later blocks fall below.
    #[test]
    fn reading_batches_without_a_floor_returns_what_reading_one_document_at_a_time_returns() {
        use crate::Document;
        use crate::lexical::query::boolean::BooleanQueryBuilder;
        use crate::lexical::query::synonym::SynonymQuery;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let body = |id: u64| {
            let mut words = Vec::new();
            if id.is_multiple_of(2) {
                let alpha = if id < 100 { 8 } else { 1 + id % 3 };
                words.extend(std::iter::repeat_n("alpha", alpha as usize));
            }
            if id.is_multiple_of(3) {
                words.push("beta");
            }
            if id % 5 < 2 {
                words.extend(std::iter::repeat_n("gamma", 1 + (id % 3) as usize));
            }
            words.extend(std::iter::repeat_n("filler", (id * 7 % 13) as usize));
            words.join(" ")
        };
        let query = |name: &str| -> Box<dyn Query> {
            let term = |t: &str| Box::new(TermQuery::new("body", t)) as Box<dyn Query>;
            match name {
                "term" => term("alpha"),
                "and" => Box::new(
                    BooleanQueryBuilder::new()
                        .must(term("alpha"))
                        .must(term("gamma"))
                        .build(),
                ),
                "or msm 1" => Box::new(
                    BooleanQueryBuilder::new()
                        .should(term("alpha"))
                        .should(term("beta"))
                        .should(term("gamma"))
                        .minimum_should_match(1)
                        .build(),
                ),
                "synonym" => Box::new(SynonymQuery::new("body", vec!["alpha", "gamma"])),
                _ => Box::new(SynonymQuery::weighted(
                    "body",
                    vec![("alpha", 1.0), ("gamma", 0.5)],
                )),
            }
        };
        let batches = || BLOCK_BATCHES.with(|batches| batches.get());

        let (mut compared, mut skipped) = (0, 0);
        for segments in [1u64, 3] {
            let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
            let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
            for id in 0..700u64 {
                let doc = Document::builder().add_text("body", body(id)).build();
                store.upsert_document(id, doc).unwrap();
                if (id + 1) % 700u64.div_ceil(segments) == 0 || id == 699 {
                    store.commit().unwrap();
                }
            }
            let reader = store.reader_for_tests().unwrap();
            let count = reader
                .as_any()
                .downcast_ref::<InvertedIndexReader>()
                .unwrap()
                .segment_count();
            assert_eq!(count as u64, segments, "segments of the fixture");
            let searcher = InvertedIndexSearcher::from_arc(reader);
            for name in ["term", "and", "or msm 1", "synonym", "weighted synonym"] {
                let matches = searcher
                    .search_with_collector(
                        query(name),
                        TopDocsCollector::new(1).with_total_hits_threshold(Some(u64::MAX)),
                    )
                    .unwrap()
                    .total_hits();
                for k in [1, 10, 1000] {
                    for threshold in [None, Some(5), Some(300), Some(u64::MAX)] {
                        let case = format!(
                            "{segments} segment(s), {name}, k {k}, threshold {threshold:?}"
                        );
                        let collector =
                            || TopDocsCollector::new(k).with_total_hits_threshold(threshold);
                        let before = batches();
                        let batched = searcher
                            .search_with_collector(query(name), NonBmwTopDocs(collector()))
                            .unwrap();
                        let read = batches() - before;
                        let one = searcher
                            .search_with_collector(query(name), OneDocumentAtATime(collector()))
                            .unwrap();
                        assert_eq!(
                            batches() - before,
                            read,
                            "{case}: one at a time read a batch"
                        );
                        let hits = |hits: Vec<SearchHit>| {
                            hits.iter()
                                .map(|hit| (hit.doc_id, hit.score.to_bits()))
                                .collect::<Vec<_>>()
                        };
                        assert_eq!(
                            hits(batched.results()),
                            hits(one.results()),
                            "{case}: top documents"
                        );
                        assert_eq!(batched.total_hits(), one.total_hits(), "{case}: total");
                        assert!(read > 0, "{case}: no batch read");
                        if threshold == Some(u64::MAX) {
                            assert_eq!(batched.total_hits(), matches, "{case}: every match");
                            assert!(
                                read * 8 >= matches,
                                "{case}: {read} batches for {matches} matches"
                            );
                        }
                        // The floor came and the loop skipped documents.
                        skipped += usize::from(batched.total_hits() < matches);
                        compared += 1;
                    }
                }
            }
        }
        assert_eq!(compared, 2 * 5 * 3 * 4);
        assert!(skipped >= 6, "{skipped} searches skipped a document");
    }

    /// Issue #588: the block read checks the deadline as it reads, so a
    /// search that counts every match stops in its first batch on a spent
    /// budget instead of reading every match. It calls
    /// `search_with_collector_deadline` directly, so that the check `search`
    /// makes after the search cannot hide a missing one.
    #[test]
    fn the_block_read_checks_the_deadline() {
        let searcher = populated_searcher(1);
        let before = BLOCK_BATCHES.with(|batches| batches.get());
        let err = searcher
            .search_with_collector_deadline(
                Box::new(TermQuery::new("content", "hello")),
                TopDocsCollector::new(10).with_total_hits_threshold(Some(u64::MAX)),
                false,
                Some(&Interrupt::after(Duration::ZERO, "a spent limit")),
            )
            .unwrap_err();
        assert!(
            matches!(err, LaurusError::DeadlineExceeded(_)),
            "expected a timeout error, got: {err}"
        );
        assert_eq!(
            BLOCK_BATCHES.with(|batches| batches.get()) - before,
            1,
            "batches read before the timeout"
        );
    }

    /// PR-F, Issue #2024: the top-k of a Should-only OR equals the regular
    /// path's on a real committed index. A skewed frequency distribution
    /// fills the heap quickly, so that clauses become non-essential and
    /// windows are skipped.
    #[test]
    fn a_should_only_or_returns_the_regular_paths_top_k() {
        use crate::Document;
        use crate::lexical::query::boolean::BooleanQueryBuilder;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();

        // Skewed-TF corpus: alpha clusters at the start of the doc id
        // range; beta middle, gamma tail. With BLOCK_SIZE = 128 this
        // produces a non-trivial distribution of per-block bounds.
        for id in 0..512u64 {
            let mut body = String::new();
            if id < 60 {
                body.push_str("alpha alpha alpha ");
            } else if id < 200 {
                body.push_str("alpha ");
            }
            if (100..400).contains(&id) {
                body.push_str("beta ");
            }
            if id >= 350 && id % 3 == 0 {
                body.push_str("gamma ");
            }
            body.push_str("filler text content body");
            let doc = Document::builder()
                .add_text("title", format!("doc-{id}"))
                .add_text("body", &body)
                .build();
            store.upsert_document(id, doc).unwrap();
        }
        store.commit().unwrap();

        let make_query = || -> Box<dyn Query> {
            Box::new(
                BooleanQueryBuilder::new()
                    .should(Box::new(TermQuery::new("body", "alpha")))
                    .should(Box::new(TermQuery::new("body", "beta")))
                    .should(Box::new(TermQuery::new("body", "gamma")))
                    .build(),
            )
        };

        // Through the store, whose search takes block-max MaxScore, against a
        // search of every match.
        let top = store
            .search(LexicalSearchRequest::new(make_query()).limit(10))
            .unwrap();
        let mut every = store
            .search(LexicalSearchRequest::new(make_query()).limit(usize::MAX))
            .unwrap()
            .hits
            .into_iter()
            .map(|h| (h.doc_id, h.score.to_bits()))
            .collect::<Vec<_>>();
        every.sort_by(|x, y| {
            f32::from_bits(y.1)
                .total_cmp(&f32::from_bits(x.1))
                .then(x.0.cmp(&y.0))
        });
        every.truncate(10);
        let top: Vec<_> = top
            .hits
            .iter()
            .map(|h| (h.doc_id, h.score.to_bits()))
            .collect();
        assert_eq!(top, every, "the store's top 10");

        // And against the regular path's scores (#1287).
        let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
        for k in [1, 10, 100] {
            assert_top_k_is_exact(&searcher, make_query().as_ref(), k, "skewed TF");
        }
    }

    /// #1256, Issue #2024: the outer `BooleanQuery`'s own boost reaches
    /// block-max MaxScore, which multiplies the clauses' sum by it as the
    /// query's own scorer does, so that a boosted query scores to the bit
    /// what the regular path scores.
    #[test]
    fn maxscore_applies_the_boolean_query_boost() {
        use crate::Document;
        use crate::lexical::query::boolean::BooleanQueryBuilder;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();

        // Every document's "body" gets the same total token count (padded
        // with "filler"), so every doc's field length is `BODY_LEN` and
        // the reference score below can pass that constant directly
        // instead of resolving it per document.
        const BODY_LEN: usize = 8;
        for id in 0..64u64 {
            let alpha_count = if id % 2 == 0 { 2 } else { 0 };
            let beta_count = if id % 3 == 0 { 1 } else { 0 };
            let filler_count = BODY_LEN - alpha_count - beta_count;
            let mut words = Vec::with_capacity(BODY_LEN);
            words.extend(std::iter::repeat_n("alpha", alpha_count));
            words.extend(std::iter::repeat_n("beta", beta_count));
            words.extend(std::iter::repeat_n("filler", filler_count));
            let doc = Document::builder()
                .add_text("title", format!("doc-{id}"))
                .add_text("body", words.join(" "))
                .build();
            store.upsert_document(id, doc).unwrap();
        }
        store.commit().unwrap();

        let make_query = |boost: f32| -> Box<dyn Query> {
            Box::new(
                BooleanQueryBuilder::new()
                    .should(Box::new(TermQuery::new("body", "alpha")))
                    .should(Box::new(TermQuery::new("body", "beta")))
                    .boost(boost)
                    .build(),
            )
        };

        let reader = store.reader_for_tests().unwrap();
        let searcher = InvertedIndexSearcher::from_arc(reader);

        // `TopDocsCollector::bmw_capable()` is true, so the searcher
        // dispatches to `MaxScoreExecutor`.
        let maxscore_unboosted = searcher
            .search_with_collector(make_query(1.0), TopDocsCollector::new(64))
            .unwrap();
        let maxscore_boosted = searcher
            .search_with_collector(make_query(2.0), TopDocsCollector::new(64))
            .unwrap();

        let sort_hits = |hits: Vec<SearchHit>| -> Vec<(u64, f32)> {
            let mut v: Vec<_> = hits.into_iter().map(|h| (h.doc_id, h.score)).collect();
            v.sort_by_key(|h| h.0);
            v
        };
        let maxscore_unboosted_hits = sort_hits(maxscore_unboosted.results());
        let maxscore_boosted_hits = sort_hits(maxscore_boosted.results());

        assert!(!maxscore_unboosted_hits.is_empty(), "expected matches");
        assert_eq!(maxscore_unboosted_hits.len(), maxscore_boosted_hits.len());

        // A boosted Should-only BooleanQuery of TermQuery scores twice as
        // high with boost=2 as with boost=1, to the bit, since the boost
        // multiplies the sum.
        for ((doc, unboosted), (doc2, boosted)) in maxscore_unboosted_hits
            .iter()
            .zip(maxscore_boosted_hits.iter())
        {
            assert_eq!(
                doc, doc2,
                "doc_id mismatch between boost=1 and boost=2 runs"
            );
            assert_eq!(
                boosted.to_bits(),
                (unboosted * 2.0).to_bits(),
                "doc {doc}: boosted score {boosted} is not double the unboosted score {unboosted}"
            );
        }

        // It scores a boosted query as `BooleanScorer` does, which sums each
        // clause's score and then multiplies by `self.boost`
        // (`boolean_scorer.set_boost`). Every doc's "body" is
        // `BODY_LEN` tokens, so that constant is this reference scorer's
        // field length too.
        let reference_scorer = make_query(2.0).scorer(searcher.reader().as_ref()).unwrap();
        for (doc, score) in maxscore_boosted_hits.iter() {
            let reference_score = reference_scorer
                .score(*doc, 0.0, Some(BODY_LEN as f32))
                .unwrap();
            assert_eq!(
                score.to_bits(),
                reference_score.to_bits(),
                "doc {doc}: score {score} != BooleanQuery::scorer score {reference_score}"
            );
        }
        // A boost other than 1 and 2, whose product rounds.
        for k in [1, 5, 64] {
            assert_top_k_is_exact(&searcher, make_query(0.7).as_ref(), k, "boost 0.7");
        }
    }

    /// Each hit's score, keyed by doc id.
    fn scores_by_doc(hits: Vec<SearchHit>) -> std::collections::HashMap<u64, f32> {
        hits.into_iter().map(|h| (h.doc_id, h.score)).collect()
    }

    /// A Should-only `BooleanQuery` of one `TermQuery` per term on `body`.
    fn should_terms(terms: &[&str]) -> Box<dyn Query> {
        let mut builder = BooleanQueryBuilder::new();
        for term in terms {
            builder = builder.should(Box::new(TermQuery::new("body", *term)));
        }
        Box::new(builder.build())
    }

    /// #1287: a `BooleanQuery` scores each clause with that clause's own
    /// per-document field length, so a document scores as the sum of its
    /// clauses' `TermQuery` scores whichever path runs the query. The regular
    /// path used to hand every clause length 0.
    #[test]
    fn boolean_clauses_score_with_each_documents_own_length() {
        use crate::Document;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        // Docs 0..30 match the query, with lengths growing with the id so
        // length normalization tells them apart; docs 30..60 match nothing
        // and keep the idf away from its floor.
        for id in 0..60u64 {
            let mut words = if id < 30 {
                vec!["alpha"]
            } else {
                vec!["gamma"]
            };
            if id % 2 == 0 && id < 30 {
                words.push("beta");
            }
            words.extend(std::iter::repeat_n("filler", (id % 30) as usize));
            let doc = Document::builder()
                .add_text("body", words.join(" "))
                .build();
            store.upsert_document(id, doc).unwrap();
        }
        store.commit().unwrap();

        let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
        let search = |query: Box<dyn Query>| {
            scores_by_doc(
                searcher
                    .search_with_collector(query, TopDocsCollector::new(100))
                    .unwrap()
                    .results(),
            )
        };
        let alpha = search(Box::new(TermQuery::new("body", "alpha")));
        let beta = search(Box::new(TermQuery::new("body", "beta")));

        // Single-segment block-max MaxScore: `TopDocsCollector` is
        // `bmw_capable`.
        let maxscore = search(should_terms(&["alpha", "beta"]));
        let regular = scores_by_doc(
            searcher
                .search_with_collector(
                    should_terms(&["alpha", "beta"]),
                    NonBmwTopDocs(TopDocsCollector::new(100)),
                )
                .unwrap()
                .0
                .results(),
        );
        // A Must clause keeps the query off block-max MaxScore.
        let must_should = search(Box::new(
            BooleanQueryBuilder::new()
                .must(Box::new(TermQuery::new("body", "alpha")))
                .should(Box::new(TermQuery::new("body", "beta")))
                .build(),
        ));

        for doc in 0..30u64 {
            let want = alpha[&doc] + beta.get(&doc).copied().unwrap_or(0.0);
            for (path, scores) in [
                ("MaxScore", &maxscore),
                ("regular", &regular),
                ("must+should", &must_should),
            ] {
                let got = scores[&doc];
                assert!(
                    (got - want).abs() < 1e-5,
                    "{path}: doc {doc} scored {got}, but its clauses sum to {want}"
                );
            }
        }
    }

    /// #1287: inside the per-segment fanout, Block-Max WAND scored every
    /// clause at the average length, because it could only read field
    /// lengths through an `InvertedIndexReader`, not a `PerSegmentReaderView`.
    /// Every segment here holds both terms, so each one runs block-max
    /// MaxScore, which took its place (Issue #2024).
    #[test]
    fn fanout_boolean_clauses_score_with_each_documents_own_length() {
        use crate::Document;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        // Two segments of 40 documents; in each, the first 20 match the query
        // and the other 20 keep the idf away from its floor.
        let matches = |id: u64| id % 40 < 20;
        for id in 0..80u64 {
            let mut words = if matches(id) {
                vec!["alpha"]
            } else {
                vec!["gamma"]
            };
            if matches(id) && id % 2 == 0 {
                words.push("beta");
            }
            words.extend(std::iter::repeat_n("filler", (id % 20) as usize));
            let doc = Document::builder()
                .add_text("body", words.join(" "))
                .build();
            store.upsert_document(id, doc).unwrap();
            if id == 39 {
                store.commit().unwrap();
            }
        }
        store.commit().unwrap();

        let search = |query: Box<dyn Query>| {
            scores_by_doc(
                store
                    .search(LexicalSearchRequest::new(query).limit(100))
                    .unwrap()
                    .hits,
            )
        };
        let alpha = search(Box::new(TermQuery::new("body", "alpha")));
        let beta = search(Box::new(TermQuery::new("body", "beta")));
        let boolean = search(should_terms(&["alpha", "beta"]));

        assert_eq!(boolean.len(), 40);
        for doc in (0..80u64).filter(|&id| matches(id)) {
            let want = alpha[&doc] + beta.get(&doc).copied().unwrap_or(0.0);
            let got = boolean[&doc];
            assert!(
                (got - want).abs() < 1e-5,
                "doc {doc} scored {got}, but its clauses sum to {want}"
            );
        }
    }

    /// #1298: a lone `TermQuery` on the default loop scores each document
    /// with that document's own length, over a whole index and over one
    /// segment's view. Checked against `BM25Scorer` fed the length
    /// `SegmentReader::field_length` reports, since the #1287 tests compare
    /// paths that now share one length source.
    #[test]
    fn term_query_scores_each_document_with_its_own_length() {
        use crate::Document;
        use crate::lexical::index::inverted::per_segment_view::PerSegmentReaderView;
        use crate::lexical::query::scorer::{BM25Scorer, Scorer};
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        // Two segments. A matching document holds `alpha` once, so only its
        // length tells its score apart; every third one matches nothing.
        for id in 0..60u64 {
            let mut words = vec![if id % 3 == 0 { "gamma" } else { "alpha" }];
            words.extend(std::iter::repeat_n("filler", (id % 13) as usize));
            let doc = Document::builder()
                .add_text("body", words.join(" "))
                .build();
            store.upsert_document(id, doc).unwrap();
            if id == 29 {
                store.commit().unwrap();
            }
        }
        store.commit().unwrap();
        let reader = store.reader_for_tests().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        assert_eq!(inverted.segment_count(), 2);

        // `reader` supplies the statistics, `length` each document's length.
        let check = |reader: Arc<dyn LexicalIndexReader>, length: &dyn Fn(u64) -> u32| {
            let term = reader.term_info("body", "alpha").unwrap().unwrap();
            let stats = reader.field_stats("body").unwrap().unwrap();
            let bm25 = BM25Scorer::new(
                term.doc_freq,
                term.total_freq,
                stats.doc_count,
                stats.avg_length,
                reader.doc_count(),
                1.0,
            );
            let mut hits = InvertedIndexSearcher::from_arc(reader)
                .search_with_collector(
                    Box::new(TermQuery::new("body", "alpha")),
                    NonBmwTopDocs(TopDocsCollector::new(100)),
                )
                .unwrap()
                .0
                .results();
            assert!(hits.len() >= 10);
            for hit in &hits {
                let want = bm25
                    .score(hit.doc_id, 1.0, Some(length(hit.doc_id) as f32))
                    .unwrap();
                assert!(
                    (hit.score - want).abs() <= want * 1e-5,
                    "doc {} scored {}, but its length gives {want}",
                    hit.doc_id,
                    hit.score
                );
            }
            // With equal tf, the shorter document scores higher.
            hits.sort_by_key(|hit| length(hit.doc_id));
            for pair in hits.windows(2) {
                if length(pair[0].doc_id) < length(pair[1].doc_id) {
                    assert!(pair[0].score > pair[1].score);
                }
            }
        };

        check(Arc::clone(&reader), &|doc_id| {
            inverted.field_length(doc_id, "body").unwrap().unwrap()
        });
        for (position, segment) in inverted.segment_readers().iter().enumerate() {
            let view = PerSegmentReaderView::new(
                Arc::clone(segment),
                position,
                inverted.doc_count(),
                inverted.max_doc(),
                Arc::new(|_: &str, _: &str| Ok(None)),
                Arc::new(|_: &dyn Query, _| Ok(None)),
            );
            check(Arc::new(view), &|doc_id| {
                segment
                    .read()
                    .unwrap()
                    .field_length(doc_id, "body")
                    .unwrap()
                    .unwrap()
            });
        }
    }

    /// #1289: a top-level `AdvancedQuery` scores each document as its bare
    /// core does. The regular loop took the lengths from `query.field()`,
    /// which the wrapper does not report, so it scored every document at the
    /// average length.
    #[test]
    fn advanced_query_scores_each_document_as_its_core() {
        use crate::Document;
        use crate::lexical::query::AdvancedQuery;
        use crate::lexical::query::synonym::SynonymQuery;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        // Two segments, both holding `alpha` and `beta`: a wrapped
        // `SynonymQuery` is not rewritten, so the fanout blends its statistics
        // in each segment, which matches the global blend only then. Every
        // third document holds neither term.
        for id in 0..60u64 {
            let mut words = vec![["gamma", "alpha", "beta"][(id % 3) as usize]];
            words.extend(std::iter::repeat_n("filler", (id % 13) as usize));
            let doc = Document::builder()
                .add_text("body", words.join(" "))
                .build();
            store.upsert_document(id, doc).unwrap();
            if id == 29 {
                store.commit().unwrap();
            }
        }
        store.commit().unwrap();
        let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());

        // `NonBmwTopDocs` keeps the query on the regular loop over the whole
        // index; `store.search` fans out to each segment.
        let regular = |query: Box<dyn Query>| {
            scores_by_doc(
                searcher
                    .search_with_collector(query, NonBmwTopDocs(TopDocsCollector::new(100)))
                    .unwrap()
                    .0
                    .results(),
            )
        };
        let fanout = |query: Box<dyn Query>| {
            scores_by_doc(
                store
                    .search(LexicalSearchRequest::new(query).limit(100))
                    .unwrap()
                    .hits,
            )
        };
        type Core = fn() -> Box<dyn Query>;
        type Search<'a> = &'a dyn Fn(Box<dyn Query>) -> std::collections::HashMap<u64, f32>;
        let cores: [(&str, Core); 2] = [
            ("term", || Box::new(TermQuery::new("body", "alpha"))),
            ("synonym", || {
                Box::new(SynonymQuery::new("body", vec!["alpha", "beta"]))
            }),
        ];
        let paths: [(&str, Search); 2] = [("regular", &regular), ("fanout", &fanout)];

        for (core_name, core) in cores {
            for (path, search) in paths {
                let want = search(core());
                let got = search(Box::new(AdvancedQuery::new(core())));

                assert!(want.len() >= 10, "{core_name}/{path}: {} hits", want.len());
                let first = want.values().next().copied().unwrap();
                assert!(
                    want.values().any(|&score| (score - first).abs() > 1e-4),
                    "{core_name}/{path}: lengths must set the scores apart"
                );
                let mut want_docs: Vec<u64> = want.keys().copied().collect();
                let mut got_docs: Vec<u64> = got.keys().copied().collect();
                want_docs.sort_unstable();
                got_docs.sort_unstable();
                assert_eq!(got_docs, want_docs, "{core_name}/{path}");
                for (doc, &want_score) in &want {
                    let got_score = got[doc];
                    assert!(
                        (got_score - want_score).abs() <= want_score * 1e-5,
                        "{core_name}/{path}: doc {doc} scored {got_score}, \
                         but its core scores {want_score}"
                    );
                }
            }
        }
    }

    /// #1287: scored with length 0, a `BooleanQuery` on the regular path
    /// exceeded the per-block bounds its early termination skips by (those
    /// are computed from each document's real length), so a small top-K
    /// could skip the true best document.
    #[test]
    fn regular_path_early_termination_keeps_the_true_top_hit() {
        use crate::Document;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        // `alpha`'s first posting block: short documents, tf 1. Its second
        // block: long documents, tf 2 -- a lower real score, but a higher
        // score than the first block when every length reads as 0.
        for id in 0..256u64 {
            let body = if id < 128 {
                "alpha filler".to_string()
            } else {
                let mut words = vec!["alpha", "alpha"];
                words.extend(std::iter::repeat_n("filler", 38));
                words.join(" ")
            };
            let doc = Document::builder().add_text("body", body).build();
            store.upsert_document(id, doc).unwrap();
        }
        // Documents without `alpha` keep its idf away from the floor.
        for id in 256..556u64 {
            let doc = Document::builder().add_text("body", "gamma filler").build();
            store.upsert_document(id, doc).unwrap();
        }
        store.commit().unwrap();

        let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
        // A lone Must clause keeps the query off block-max MaxScore, and its block bounds are
        // the only ones the regular loop's skip consults.
        let query = || -> Box<dyn Query> {
            Box::new(
                BooleanQueryBuilder::new()
                    .must(Box::new(TermQuery::new("body", "alpha")))
                    .build(),
            )
        };
        let top = |k: usize| {
            let mut hits = searcher
                .search_with_collector(query(), TopDocsCollector::new(k))
                .unwrap()
                .results();
            hits.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.doc_id.cmp(&b.doc_id)));
            (hits[0].doc_id, hits[0].score)
        };
        let (pruned, exhaustive) = (top(1), top(1000));
        assert_eq!(
            pruned.0, exhaustive.0,
            "top-1 {pruned:?} vs exhaustive {exhaustive:?}"
        );
        assert!((pruned.1 - exhaustive.1).abs() < 1e-5);
    }

    /// The hits of a search as doc ids and the bits of their scores, best
    /// first and, among equal scores, by doc id.
    fn ranked_bits(mut hits: Vec<SearchHit>) -> Vec<(u64, u32)> {
        hits.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.doc_id.cmp(&b.doc_id)));
        hits.into_iter()
            .map(|hit| (hit.doc_id, hit.score.to_bits()))
            .collect()
    }

    /// Asserts that block-max MaxScore's top-`k` for `query` is the top-`k`
    /// of the regular path, which scores a match as its matcher finds it
    /// (Issue #2024): the same documents, ties included, with the same
    /// scores to the bit. Each hit also scores to the bit what the regular
    /// path scores that document in a search that keeps every match.
    fn assert_top_k_is_exact(
        searcher: &InvertedIndexSearcher,
        query: &dyn Query,
        k: usize,
        label: &str,
    ) {
        let regular = |k: usize| {
            searcher
                .search_with_collector(query.clone_box(), NonBmwTopDocs(TopDocsCollector::new(k)))
                .unwrap()
                .0
                .results()
        };
        let exhaustive = scores_by_doc(regular(1_000_000));
        let maxscore = ranked_bits(
            searcher
                .search_with_collector(query.clone_box(), TopDocsCollector::new(k))
                .unwrap()
                .results(),
        );
        assert_eq!(maxscore, ranked_bits(regular(k)), "{label}: top {k}");
        for (doc_id, bits) in &maxscore {
            assert_eq!(
                *bits,
                exhaustive[doc_id].to_bits(),
                "{label}: doc {doc_id} scored apart from a search of every match"
            );
        }
    }

    /// #1286: Block-Max WAND's pivot loop, which block-max MaxScore replaced
    /// (Issue #2024), picked the pivot from each clause's current-block
    /// bound, then skipped the lagging clauses to the pivot -- straight over a
    /// later block with a higher bound. Here `bravo`'s second block (docs
    /// 128..=255, tf 30) was skipped once doc 0 set the threshold, and K = 1
    /// returned doc 0 (1.79) instead of doc 128 (2.93).
    #[test]
    fn maxscore_does_not_skip_a_later_higher_block() {
        use crate::Document;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        const LEN: usize = 40;
        for id in 0..2000u64 {
            let bravo = match id {
                128..=255 => 30,
                0..=399 => 1,
                _ => 0,
            };
            let charlie = match id {
                0 | 1001..=1799 => 1,
                1000 => 3,
                _ => 0,
            };
            let mut words = Vec::with_capacity(LEN);
            words.extend(std::iter::repeat_n("bravo", bravo));
            words.extend(std::iter::repeat_n("charlie", charlie));
            words.extend(std::iter::repeat_n("filler", LEN - bravo - charlie));
            let doc = Document::builder()
                .add_text("body", words.join(" "))
                .build();
            store.upsert_document(id, doc).unwrap();
        }
        store.commit().unwrap();

        let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
        let query = should_terms(&["bravo", "charlie"]);
        let top = searcher
            .search_with_collector(query.clone_box(), TopDocsCollector::new(1))
            .unwrap()
            .results();
        assert_eq!(top[0].doc_id, 128, "top hit {top:?}");
        assert_top_k_is_exact(&searcher, query.as_ref(), 1, "repro");
    }

    /// A deterministic single-segment corpus over `red`, `green` and `blue`.
    /// Each term's presence and term frequency change from one stretch of doc
    /// ids to the next, in an order `seed` decides:
    ///
    /// - a term's posting blocks carry low and high bounds in turn, and
    /// - a term common across the index can be absent from whole stretches,
    ///   which puts it -- as a low-idf term -- far ahead of the other terms.
    fn build_varied_block_store(seed: u64) -> crate::lexical::store::LexicalStore {
        use crate::Document;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as u32
        };

        const TERMS: [&str; 3] = ["red", "green", "blue"];
        const DOCS: u64 = 3000;
        const STRETCH: u64 = 100;
        // Per term and stretch: the percent of documents holding the term,
        // and how high its tf can go.
        let stretches = DOCS.div_ceil(STRETCH) as usize;
        let shape: Vec<Vec<(u32, u32)>> = TERMS
            .iter()
            .map(|_| {
                (0..stretches)
                    .map(|_| {
                        let presence = [0, 0, 0, 3, 40, 90][(next() % 6) as usize];
                        let max_tf = [1, 1, 2, 4, 12, 30][(next() % 6) as usize];
                        (presence, max_tf)
                    })
                    .collect()
            })
            .collect();

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        for id in 0..DOCS {
            let stretch = (id / STRETCH) as usize;
            let mut words = Vec::new();
            for (t, term) in TERMS.iter().enumerate() {
                let (presence, max_tf) = shape[t][stretch];
                if next() % 100 < presence {
                    let tf = 1 + next() % max_tf;
                    words.extend(std::iter::repeat_n(*term, tf as usize));
                }
            }
            words.extend(std::iter::repeat_n("filler", (1 + next() % 40) as usize));
            let doc = Document::builder()
                .add_text("body", words.join(" "))
                .build();
            store.upsert_document(id, doc).unwrap();
        }
        store.commit().unwrap();
        store
    }

    /// #1286: across varied corpora and K, block-max MaxScore returns exactly the top-K that
    /// exhaustive scoring does. The miss is rare in these corpora (2 of 2400
    /// seed/query/K combinations over seeds 0..400 before the fix); seeds 127
    /// and 321 are the two that hit it.
    #[test]
    fn maxscore_top_k_is_exact_on_varied_blocks() {
        for seed in [0u64, 1, 2, 3, 127, 321] {
            let store = build_varied_block_store(seed);
            let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
            for terms in [
                &["red", "green", "blue"][..],
                &["red", "green"][..],
                &["red", "blue"][..],
                &["green", "blue"][..],
            ] {
                for k in [1usize, 3, 10] {
                    let label = format!("seed {seed}, {terms:?}, k {k}");
                    assert_top_k_is_exact(&searcher, should_terms(terms).as_ref(), k, &label);
                }
            }
        }
    }

    /// A Should-only `BooleanQuery` on `body` with one clause per entry: a
    /// `TermQuery` for a single term, a `SynonymQuery` for several.
    fn should_clauses(clauses: &[&[&str]]) -> Box<dyn Query> {
        use crate::lexical::query::synonym::SynonymQuery;

        let mut builder = BooleanQueryBuilder::new();
        for terms in clauses {
            let clause: Box<dyn Query> = match terms {
                [term] => Box::new(TermQuery::new("body", *term)),
                _ => Box::new(SynonymQuery::new("body", terms.to_vec())),
            };
            builder = builder.should(clause);
        }
        Box::new(builder.build())
    }

    /// #1283: a clause without a block-max table -- a `SynonymQuery`, or a
    /// `TermQuery` whose term the index lacks -- joins block-max MaxScore with
    /// its scorer's `max_score()` as a constant bound instead of sending the
    /// whole query to the regular path, which still returns the exact top-K.
    #[test]
    fn maxscore_runs_clauses_without_block_max_metadata() {
        let queries: [&[&[&str]]; 3] = [
            &[&["red"], &["green", "blue"]],
            &[&["red", "green"], &["blue"]],
            &[&["red"], &["green"], &["absent"]],
        ];
        for seed in [0u64, 1, 2, 3, 127, 321] {
            let store = build_varied_block_store(seed);
            let reader = store.reader_for_tests().unwrap();
            let searcher = InvertedIndexSearcher::from_arc(reader.clone());
            for clauses in queries {
                let query = should_clauses(clauses);
                let boolean = is_maxscore_eligible(query.as_ref()).expect("Should-only leaves");
                assert!(
                    matches!(MaxScoreExecutor::new(boolean, reader.as_ref()), Ok(Some(_))),
                    "{clauses:?}: the query must run on block-max MaxScore"
                );
                for k in [1usize, 3, 10] {
                    let label = format!("seed {seed}, {clauses:?}, k {k}");
                    assert_top_k_is_exact(&searcher, query.as_ref(), k, &label);
                }
            }
        }
    }

    /// Issue #1936: one clause of a `BooleanQuery` on `body`.
    #[derive(Clone, Copy, Debug)]
    enum PhraseOrClause {
        /// A `TermQuery`.
        Term(&'static str),
        /// A `SynonymQuery` of its terms.
        Synonym(&'static [&'static str]),
        /// A `PhraseQuery` of one term per position, with a slop.
        Phrase(&'static [&'static str], u32),
        /// A `PhraseQuery` whose positions each hold alternative terms.
        Alternatives(&'static [&'static [&'static str]]),
        /// A `GraphPhraseQuery` of these arcs (from, to, terms), with a slop
        /// and, when given, one boost per arc.
        Graph(GraphArcs, u32, Option<&'static [f32]>),
    }

    /// The arcs of a [`PhraseOrClause::Graph`]: from, to and terms.
    type GraphArcs = &'static [(u32, u32, &'static [&'static str])];

    /// Issue #1936: the graph of the paths "red green" (arcs 0-1 and 1-3) and
    /// "blue green" (arcs 0-2 and 2-3).
    const RED_BLUE_GREEN: GraphArcs = &[
        (0, 1, &["red"]),
        (0, 2, &["blue"]),
        (1, 3, &["green"]),
        (2, 3, &["green"]),
    ];

    /// Issue #1936: arc boosts for [`RED_BLUE_GREEN`] that weigh "blue
    /// green" half as much as "red green".
    const RED_OVER_BLUE: &[f32] = &[1.0, 0.5, 1.0, 1.0];

    /// Issue #1936: arc boosts for [`RED_BLUE_GREEN`] whose heaviest path
    /// product, "red green"'s, is 2, a factor the graph phrase's scorer
    /// multiplies its boost by, so that a factor lost on the way to a score
    /// or a bound shows.
    const RED_DOUBLED: &[f32] = &[2.0, 0.5, 1.0, 1.0];

    /// Issue #1936: Should-only disjunctions with phrase clauses: exact and
    /// sloppy phrases, alternatives at a position, a phrase of one term and
    /// one whose term the index lacks, beside terms and synonyms; and graph
    /// phrases of two paths, without arc boosts and with boosts whose
    /// heaviest path product is 1 and 2, with an arc of a term the index
    /// lacks, and sloppy.
    fn phrase_ors() -> Vec<Vec<PhraseOrClause>> {
        use PhraseOrClause::*;
        vec![
            vec![Phrase(&["red", "green"], 0), Term("blue")],
            vec![Phrase(&["red", "green"], 0), Phrase(&["green", "blue"], 0)],
            vec![Phrase(&["red", "blue"], 2), Term("green")],
            vec![Alternatives(&[&["red", "blue"], &["green"]]), Term("blue")],
            vec![
                Phrase(&["red", "green"], 0),
                Synonym(&["blue", "green"]),
                Term("red"),
            ],
            vec![Phrase(&["red", "absent"], 0), Term("blue")],
            vec![Phrase(&["green"], 0), Term("red")],
            vec![
                Phrase(&["green", "red", "blue"], 1),
                Phrase(&["blue", "blue"], 0),
            ],
            vec![Graph(RED_BLUE_GREEN, 0, None), Term("blue")],
            vec![
                Graph(RED_BLUE_GREEN, 0, Some(RED_OVER_BLUE)),
                Synonym(&["blue", "green"]),
            ],
            vec![Graph(RED_BLUE_GREEN, 0, Some(RED_DOUBLED)), Term("red")],
            vec![
                Graph(
                    &[
                        (0, 1, &["red"]),
                        (0, 2, &["absent"]),
                        (1, 3, &["green"]),
                        (2, 3, &["green"]),
                    ],
                    0,
                    None,
                ),
                Term("blue"),
            ],
            vec![
                Graph(&[(0, 1, &["green"]), (1, 2, &["red", "blue"])], 1, None),
                Phrase(&["red", "green"], 0),
            ],
        ]
    }

    /// Issue #1936: a Should-only `BooleanQuery` on `body` of `clauses`,
    /// boosted by `boost`.
    fn should_phrase_clauses(clauses: &[PhraseOrClause], boost: f32) -> Box<dyn Query> {
        let clauses: Vec<(bool, PhraseOrClause)> = clauses.iter().map(|&c| (false, c)).collect();
        phrase_clauses(&clauses, boost)
    }

    /// A `BooleanQuery` on `body` of `clauses`, each a `Must` clause when
    /// marked `true` and a `Should` clause otherwise, boosted by `boost`.
    fn phrase_clauses(clauses: &[(bool, PhraseOrClause)], boost: f32) -> Box<dyn Query> {
        counted_phrase_clauses(clauses, 0, boost)
    }

    /// [`phrase_clauses`], with a `minimum_should_match` of `minimum`
    /// (Issue #2036).
    fn counted_phrase_clauses(
        clauses: &[(bool, PhraseOrClause)],
        minimum: usize,
        boost: f32,
    ) -> Box<dyn Query> {
        use crate::lexical::query::phrase::PhraseQuery;
        use crate::lexical::query::synonym::SynonymQuery;

        let words = |terms: &[&str]| terms.iter().map(|t| t.to_string()).collect::<Vec<_>>();
        let mut builder = BooleanQueryBuilder::new();
        for &(must, ref clause) in clauses {
            let query: Box<dyn Query> = match *clause {
                PhraseOrClause::Term(term) => Box::new(TermQuery::new("body", term)),
                PhraseOrClause::Synonym(terms) => {
                    Box::new(SynonymQuery::new("body", terms.to_vec()))
                }
                PhraseOrClause::Phrase(terms, slop) => {
                    Box::new(PhraseQuery::new("body", words(terms)).with_slop(slop))
                }
                PhraseOrClause::Alternatives(positions) => Box::new(PhraseQuery::from_positions(
                    "body",
                    positions.iter().map(|terms| words(terms)).collect(),
                )),
                PhraseOrClause::Graph(arcs, slop, boosts) => {
                    Box::new(graph_phrase(arcs, slop, boosts))
                }
            };
            builder = if must {
                builder.must(query)
            } else {
                builder.should(query)
            };
        }
        let mut query = builder.build().with_minimum_should_match(minimum);
        query.set_boost(boost);
        Box::new(query)
    }

    /// Issue #1936: 2,000 documents on `body`, in `segments` segments, whose
    /// words are drawn from weights that change every 100 documents, so that
    /// the terms' and the phrases' frequencies, from none to many, change
    /// from block to block; in some stretches, documents end with "red
    /// green" repeated.
    fn build_phrase_block_store(seed: u64, segments: u64) -> crate::lexical::store::LexicalStore {
        use crate::Document;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as u32
        };

        const WORDS: [&str; 4] = ["red", "green", "blue", "filler"];
        const DOCS: u64 = 2000;
        const STRETCH: u64 = 100;
        let per_segment = DOCS.div_ceil(segments);
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        let mut weights = [0u32; 4];
        let mut repeat = 0u32;
        for id in 0..DOCS {
            if id % STRETCH == 0 {
                for weight in weights.iter_mut().take(3) {
                    *weight = [0, 1, 5, 20, 60][(next() % 5) as usize];
                }
                weights[3] = 40;
                repeat = [0, 0, 3, 10][(next() % 4) as usize];
            }
            let total: u32 = weights.iter().sum();
            let mut words: Vec<&str> = (0..3 + next() % 30)
                .map(|_| {
                    let mut pick = next() % total;
                    let mut word = 0;
                    while pick >= weights[word] {
                        pick -= weights[word];
                        word += 1;
                    }
                    WORDS[word]
                })
                .collect();
            if repeat > 0 && next() % 4 == 0 {
                for _ in 0..1 + next() % repeat {
                    words.extend(["red", "green"]);
                }
            }
            let doc = Document::builder()
                .add_text("body", words.join(" "))
                .build();
            store.upsert_document(id, doc).unwrap();
            if (id + 1) % per_segment == 0 && id + 1 < DOCS {
                store.commit().unwrap();
            }
        }
        store.commit().unwrap();
        store
    }

    /// Issue #1936: a Should-only `BooleanQuery` with `PhraseQuery` clauses --
    /// exact and sloppy phrases, alternatives at a position, a phrase of one
    /// term -- or `GraphPhraseQuery` clauses runs on block-max MaxScore: a
    /// phrase's or a graph phrase's scorer bounds its scores, as a
    /// `SynonymQuery`'s does, and its matcher reports the frequency the
    /// scorer scores.
    #[test]
    fn maxscore_takes_phrase_clauses() {
        let store = build_phrase_block_store(0, 1);
        let reader = store.reader_for_tests().unwrap();
        for clauses in phrase_ors() {
            let query = should_phrase_clauses(&clauses, 1.0);
            // The searcher builds the executor from the rewritten query.
            let query = query.rewrite(reader.as_ref()).unwrap().unwrap_or(query);
            let boolean = is_maxscore_eligible(query.as_ref())
                .unwrap_or_else(|| panic!("{clauses:?}: not eligible for block-max MaxScore"));
            assert!(
                matches!(MaxScoreExecutor::new(boolean, reader.as_ref()), Ok(Some(_))),
                "{clauses:?}: the query must run on block-max MaxScore"
            );
        }
    }

    /// Issue #1936: with phrase and graph phrase clauses, block-max MaxScore
    /// returns the top k exhaustive scoring does, across corpora, boosts
    /// and k.
    #[test]
    fn maxscore_top_k_is_exact_with_phrase_clauses() {
        for seed in [0u64, 1, 2, 3] {
            let store = build_phrase_block_store(seed, 1);
            let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
            for clauses in phrase_ors() {
                for boost in [1.0f32, 2.5] {
                    let query = should_phrase_clauses(&clauses, boost);
                    for k in [1usize, 3, 10] {
                        let label = format!("seed {seed}, {clauses:?}, boost {boost}, k {k}");
                        assert_top_k_is_exact(&searcher, query.as_ref(), k, &label);
                    }
                }
            }
        }
    }

    /// Issue #1936: the same inside the per-segment fanout.
    #[test]
    fn fanout_top_k_is_exact_with_phrase_clauses() {
        for seed in [0u64, 1] {
            let store = build_phrase_block_store(seed, 4);
            for clauses in phrase_ors() {
                let query = should_phrase_clauses(&clauses, 1.0);
                for k in [1usize, 3, 10] {
                    let label = format!("seed {seed}, {clauses:?}, k {k}");
                    assert_fanout_top_k_is_exact(&store, query.as_ref(), k, &label);
                }
            }
        }
    }

    /// Issue #1936: once the top k holds documents that score above the
    /// bound of `first`, a phrase or a graph phrase clause, block-max MaxScore
    /// skips, unchecked, its candidates that no other clause holds. `first`
    /// matches "red green", which is in most of 1,000 documents, so its IDFs
    /// and its bound are low; "gold", the other clause, many times, is in
    /// every 50th document only. A search for the top 3 checks fewer
    /// candidates than one whose k no heap fills, and fewer than the
    /// matcher-driven path does for the top 3. Without a full heap both
    /// paths check each candidate once: the matcher-driven one scores a
    /// match from the matcher that found it (Issue #2121).
    fn assert_maxscore_skips_candidates_beside_gold(first: PhraseOrClause) {
        use crate::Document;
        use crate::lexical::query::phrase::test_hooks::candidates_checked;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        for id in 0..1000u64 {
            let text = if id % 50 == 0 {
                "gold gold gold gold gold filler".to_string()
            } else {
                format!("red green {}", "filler ".repeat(1 + (id % 7) as usize))
            };
            let doc = Document::builder().add_text("body", text).build();
            store.upsert_document(id, doc).unwrap();
        }
        store.commit().unwrap();
        let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
        let query = || should_phrase_clauses(&[first, PhraseOrClause::Term("gold")], 1.0);
        let checked = |k: usize, maxscore: bool| {
            let before = candidates_checked();
            if maxscore {
                searcher
                    .search_with_collector(query(), TopDocsCollector::new(k))
                    .unwrap();
            } else {
                searcher
                    .search_with_collector(query(), NonBmwTopDocs(TopDocsCollector::new(k)))
                    .unwrap();
            }
            candidates_checked() - before
        };
        let pruned = checked(3, true);
        let regular = checked(3, false);
        // Every document but the 20 of "gold" holds "red green".
        assert_eq!(
            (checked(1_000_000, true), checked(1_000_000, false)),
            (980, 980),
            "{first:?}: candidates checked unpruned, by MaxScore and by the matcher-driven path"
        );
        assert!(
            pruned < regular && regular < 980,
            "{first:?}: MaxScore checked {pruned} candidates for the top 3, the matcher-driven \
             path {regular}, of 980"
        );
    }

    /// Issue #1936: block-max MaxScore skips a phrase's candidates that cannot
    /// reach the top k (see `assert_maxscore_skips_candidates_beside_gold`).
    #[test]
    fn maxscore_skips_phrase_candidates_that_cannot_reach_the_top_k() {
        assert_maxscore_skips_candidates_beside_gold(PhraseOrClause::Phrase(&["red", "green"], 0));
    }

    /// Issue #1936: as a phrase's, block-max MaxScore skips a graph phrase's
    /// candidates that cannot reach the top k (see
    /// `assert_maxscore_skips_candidates_beside_gold`): the graph of "red green"
    /// and "blue green".
    #[test]
    fn maxscore_skips_graph_phrase_candidates_that_cannot_reach_the_top_k() {
        assert_maxscore_skips_candidates_beside_gold(PhraseOrClause::Graph(
            RED_BLUE_GREEN,
            0,
            None,
        ));
    }

    /// Issue #1936: a store of 200 long documents of "filler" and a short
    /// one repeating "red green" 30 times.
    fn red_green_repeated_store() -> crate::lexical::store::LexicalStore {
        use crate::Document;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        for id in 0..200u64 {
            let doc = Document::builder()
                .add_text("body", "filler ".repeat(200))
                .build();
            store.upsert_document(id, doc).unwrap();
        }
        let doc = Document::builder()
            .add_text("body", "red green ".repeat(30))
            .build();
        store.upsert_document(200, doc).unwrap();
        store.commit().unwrap();
        store
    }

    /// Issue #1936: `query`, rewritten as a search rewrites it, scores the
    /// best document of `red_green_repeated_store` at most its scorer's
    /// `max_score()`, the bound block-max MaxScore prunes with, and above 95% of
    /// it, so that a bound even 5% too low fails.
    fn assert_scores_up_to_its_bound(query: Box<dyn Query>, label: &str) {
        let store = red_green_repeated_store();
        let reader = store.reader_for_tests().unwrap();
        let query = query.rewrite(reader.as_ref()).unwrap().unwrap_or(query);
        let bound = query.scorer(reader.as_ref()).unwrap().max_score();
        let hits = InvertedIndexSearcher::from_arc(reader)
            .search_with_collector(query.clone_box(), TopDocsCollector::new(1))
            .unwrap()
            .results();
        assert_eq!(hits.len(), 1, "{label}");
        let score = hits[0].score;
        assert!(
            score <= bound,
            "{label}: scored {score}, above its bound {bound}"
        );
        assert!(
            score > 0.95 * bound,
            "{label}: scored {score}, not within 5% of its bound {bound}"
        );
    }

    /// Issue #1936: a phrase's BM25 bound, which block-max MaxScore prunes with,
    /// holds and is nearly reached by a short document repeating the phrase
    /// (see `assert_scores_up_to_its_bound`).
    #[test]
    fn a_phrase_scores_up_to_its_bound() {
        use crate::lexical::query::phrase::PhraseQuery;

        let phrase = PhraseQuery::new("body", vec!["red".to_string(), "green".to_string()]);
        assert_scores_up_to_its_bound(Box::new(phrase), "the phrase");
    }

    /// Issue #1936: a graph phrase on `body` of `arcs` (from, to, terms),
    /// with `slop` and, when given, one boost per arc.
    fn graph_phrase(
        arcs: GraphArcs,
        slop: u32,
        boosts: Option<&'static [f32]>,
    ) -> crate::lexical::query::graph_phrase::GraphPhraseQuery {
        use crate::lexical::query::graph_phrase::GraphPhraseQuery;
        use crate::lexical::query::graph_phrase::test_support::arc;

        let arcs = arcs
            .iter()
            .map(|&(from, to, terms)| arc(from, to, terms))
            .collect();
        let graph = GraphPhraseQuery::from_arcs("body", arcs).with_slop(slop);
        match boosts {
            Some(boosts) => graph.with_arc_boosts(boosts.to_vec()),
            None => graph,
        }
    }

    /// Issue #1936: a graph phrase's BM25 bound, which block-max MaxScore prunes
    /// with, holds and is nearly reached by a short document repeating its
    /// heaviest path (see `assert_scores_up_to_its_bound`): without arc
    /// boosts, with boosts whose heaviest path product is 1, and with
    /// boosts whose heaviest path product, 2, multiplies the boost.
    #[test]
    fn a_graph_phrase_scores_up_to_its_bound() {
        for boosts in [None, Some(RED_OVER_BLUE), Some(RED_DOUBLED)] {
            let graph = graph_phrase(RED_BLUE_GREEN, 0, boosts);
            assert_scores_up_to_its_bound(
                Box::new(graph),
                &format!("the graph phrase with boosts {boosts:?}"),
            );
        }
    }

    /// #1283: the same inside the per-segment fanout.
    #[test]
    fn fanout_runs_clauses_without_block_max_metadata() {
        let store = build_interleaved_store(4);
        let queries: [&[&[&str]]; 2] = [
            &[&["alpha"], &["beta", "gamma"]],
            &[&["alpha"], &["beta"], &["absent"]],
        ];
        for clauses in queries {
            let query = should_clauses(clauses);
            for k in [1usize, 3, 10] {
                let label = format!("{clauses:?}, k {k}");
                assert_fanout_top_k_is_exact(&store, query.as_ref(), k, &label);
            }
        }
    }

    /// #1283: `count()` on a `SynonymQuery` counts the union of its
    /// alternatives' postings without scoring them, and agrees with the
    /// scoring `CountCollector` path, across segments and deletions.
    #[test]
    fn count_of_a_synonym_query_is_the_union_of_its_postings() {
        use crate::Document;
        use crate::lexical::query::synonym::SynonymQuery;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        // Two segments, whose documents hold `big`, `large`, both, or neither.
        let body = |id: u64| match id % 4 {
            0 => "big filler",
            1 => "large filler",
            2 => "big large",
            _ => "filler",
        };
        for id in 0..40u64 {
            let doc = Document::builder().add_text("body", body(id)).build();
            store.upsert_document(id, doc).unwrap();
            if id == 19 {
                store.commit().unwrap();
            }
        }
        store.commit().unwrap();
        let deleted = [0u64, 5, 22, 26];
        for id in deleted {
            store.delete_document_by_internal_id(id).unwrap();
        }
        store.commit().unwrap();

        let union = (0..40u64)
            .filter(|id| id % 4 != 3 && !deleted.contains(id))
            .count() as u64;
        let query =
            || -> Box<dyn Query> { Box::new(SynonymQuery::new("body", vec!["big", "large"])) };
        let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
        let counted = searcher.count(LexicalSearchRequest::new(query())).unwrap();
        let collected = searcher
            .search_with_collector(query(), CountCollector::new())
            .unwrap()
            .total_hits();
        assert_eq!(counted, union);
        assert_eq!(collected, union);
    }

    /// Helper for #476 Phase 1 tests: build a `LexicalStore` with
    /// the same skewed-TF corpus as the equivalence test, but split
    /// the writes across `segment_count` commits so the underlying
    /// reader has multiple segments.
    fn build_skewed_store_with_segments(
        segment_count: usize,
    ) -> crate::lexical::store::LexicalStore {
        use crate::Document;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();

        let n: u64 = 512;
        let chunk = n.div_ceil(segment_count as u64);
        let mut next_commit = chunk;
        for id in 0..n {
            let mut body = String::new();
            if id < 60 {
                body.push_str("alpha alpha alpha ");
            } else if id < 200 {
                body.push_str("alpha ");
            }
            if (100..400).contains(&id) {
                body.push_str("beta ");
            }
            if id >= 350 && id % 3 == 0 {
                body.push_str("gamma ");
            }
            body.push_str("filler text content body");
            let doc = Document::builder()
                .add_text("title", format!("doc-{id}"))
                .add_text("body", &body)
                .build();
            store.upsert_document(id, doc).unwrap();

            if id + 1 == next_commit && id + 1 < n {
                store.commit().unwrap();
                next_commit += chunk;
            }
        }
        store.commit().unwrap();
        store
    }

    /// A 512-document store split into `segment_count` segments, in which
    /// every segment holds every one of `alpha`, `beta` and `gamma` (so a
    /// Should query over them runs block-max MaxScore in each segment of the fanout), with
    /// term frequencies and lengths varying from document to document.
    fn build_interleaved_store(segment_count: u64) -> crate::lexical::store::LexicalStore {
        use crate::Document;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        const DOCS: u64 = 512;
        let per_segment = DOCS.div_ceil(segment_count);
        for id in 0..DOCS {
            let mut words = Vec::new();
            if id % 2 == 0 {
                words.extend(std::iter::repeat_n(
                    "alpha",
                    if id % 16 == 0 { 4 } else { 1 },
                ));
            }
            if id % 3 == 0 {
                words.extend(std::iter::repeat_n(
                    "beta",
                    if id % 29 == 0 { 6 } else { 1 },
                ));
            }
            if id % 5 == 0 {
                words.push("gamma");
            }
            words.extend(std::iter::repeat_n("filler", 1 + (id % 11) as usize));
            let doc = Document::builder()
                .add_text("body", words.join(" "))
                .build();
            store.upsert_document(id, doc).unwrap();
            if (id + 1) % per_segment == 0 && id + 1 < DOCS {
                store.commit().unwrap();
            }
        }
        store.commit().unwrap();
        store
    }

    /// Asserts that the per-segment fanout's top-`k` for `query` is a correct
    /// top-`k`: rank by rank, it holds the scores an unpruned fanout (a `k`
    /// no heap fills) holds, and it scores each document it returns as the
    /// unpruned fanout does. (Tied documents may differ.)
    fn assert_fanout_top_k_is_exact(
        store: &crate::lexical::store::LexicalStore,
        query: &dyn Query,
        k: usize,
        label: &str,
    ) {
        let search = |limit: usize| {
            let mut hits = store
                .search(LexicalSearchRequest::new(query.clone_box()).limit(limit))
                .unwrap()
                .hits;
            hits.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.doc_id.cmp(&b.doc_id)));
            hits
        };
        let bits = |hits: Vec<SearchHit>| -> Vec<(u64, u32)> {
            hits.iter()
                .map(|hit| (hit.doc_id, hit.score.to_bits()))
                .collect()
        };
        let mut unpruned = bits(search(1_000_000));
        unpruned.truncate(k);
        // The same documents, ties included, with the same scores to the bit
        // (Issue #2024).
        assert_eq!(bits(search(k)), unpruned, "{label}: top {k}");
    }

    /// PR-F follow-up #476 Phase 1: the per-segment fanout, with block-max MaxScore running
    /// in every segment, returns the top-K an unpruned fanout does.
    ///
    /// The reference is the unpruned fanout rather than the regular
    /// cross-segment path: the fanout normalizes lengths with each segment's
    /// own `avg_field_length`, the regular path with the index-wide one, so
    /// their scores differ by design. They used to agree only because both
    /// scored every `BooleanQuery` clause with length 0 (#1287).
    #[test]
    fn per_segment_fanout_topk_matches_unpruned_fanout() {
        let store = build_interleaved_store(4);
        let query = should_terms(&["alpha", "beta", "gamma"]);
        for k in [1usize, 3, 10] {
            assert_fanout_top_k_is_exact(&store, query.as_ref(), k, &format!("k {k}"));
        }
    }

    /// Issue #2024: a store of three segments whose documents hold one to
    /// four of 40 terms, once each, in bodies of the same length, so that
    /// many documents tie, with every seventh document deleted.
    fn build_tied_store_with_deletes() -> crate::lexical::store::LexicalStore {
        build_tied_store(3)
    }

    /// The words of document `id` of `build_tied_store`: one to four of the
    /// terms `t0` to `t39`, then `filler` up to six words.
    fn tied_words(id: u64) -> Vec<String> {
        let terms = 1 + id % 4;
        let mut words: Vec<String> = (0..terms)
            .map(|i| format!("t{}", (id * 7 + i * 13) % 40))
            .collect();
        words.extend(std::iter::repeat_n(
            "filler".to_string(),
            (6 - terms) as usize,
        ));
        words
    }

    /// The store of `build_tied_store_with_deletes`, of `segments` segments
    /// (Issue #2042).
    fn build_tied_store(segments: u64) -> crate::lexical::store::LexicalStore {
        use crate::Document;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        const DOCS: u64 = 1_500;
        for id in 0..DOCS {
            let doc = Document::builder()
                .add_text("body", tied_words(id).join(" "))
                .build();
            store.upsert_document(id, doc).unwrap();
            if (id + 1).is_multiple_of(DOCS / segments) {
                store.commit().unwrap();
            }
        }
        store.commit().unwrap();
        for id in (0..DOCS).step_by(7) {
            store.delete_document_by_internal_id(id).unwrap();
        }
        store.commit().unwrap();
        store
    }

    /// Issue #2024: over several segments with deleted documents and many
    /// ties, the top k of an OR of 3, 12 and 40 terms (more than 32, which
    /// shortens the inner window) equals the unpruned search's to the bit,
    /// and an exact total counts every live match.
    #[test]
    fn maxscore_is_exact_over_segments_with_deletes_and_ties() {
        let store = build_tied_store_with_deletes();
        let terms: Vec<String> = (0..40).map(|t| format!("t{t}")).collect();
        let terms: Vec<&str> = terms.iter().map(String::as_str).collect();
        let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
        for count in [3, 12, 40] {
            let query = || should_terms(&terms[..count]);
            for k in [1usize, 3, 10, 50] {
                let label = format!("{count} terms, k {k}");
                assert_fanout_top_k_is_exact(&store, query().as_ref(), k, &label);
            }
            let total = store
                .search(
                    LexicalSearchRequest::new(query())
                        .limit(3)
                        .track_total_hits(TrackTotalHits::Exact),
                )
                .unwrap()
                .total_hits
                .unwrap();
            let live = searcher.count(LexicalSearchRequest::new(query())).unwrap();
            assert_eq!(total.value, live, "{count} terms: exact total");
            assert!(
                live < 1_500 && live > 100,
                "{count} terms: {live} live matches"
            );
            // Ties: the top 50 holds equal scores.
            let top = store
                .search(LexicalSearchRequest::new(query()).limit(50))
                .unwrap()
                .hits;
            assert!(
                top.windows(2).any(|w| w[0].score == w[1].score),
                "{count} terms: no tie in the top 50"
            );
            assert!(
                top.iter().all(|hit| !hit.doc_id.is_multiple_of(7)),
                "{count} terms: a deleted document in the top 50"
            );
        }
    }

    // ---- `Must` clauses with `Should` clauses, Issue #2034 ---------------

    /// Issue #2034: `Must` clauses with `Should` clauses (`true` marks a
    /// `Must` clause): one `Must` term, first or not; two; a phrase, a graph
    /// phrase or a synonym among them; a `Must` term the index lacks, which
    /// leaves no match; and a `Should` term it lacks, which leaves the lead
    /// alone.
    fn required_ors() -> Vec<Vec<(bool, PhraseOrClause)>> {
        use PhraseOrClause::*;
        vec![
            vec![
                (true, Term("red")),
                (false, Term("green")),
                (false, Term("blue")),
            ],
            vec![
                (false, Term("green")),
                (true, Term("red")),
                (false, Term("blue")),
            ],
            vec![
                (true, Term("red")),
                (true, Term("green")),
                (false, Term("blue")),
            ],
            vec![
                (false, Term("blue")),
                (true, Term("green")),
                (true, Term("red")),
            ],
            vec![(true, Phrase(&["red", "green"], 0)), (false, Term("blue"))],
            vec![
                (true, Term("blue")),
                (false, Phrase(&["red", "green"], 0)),
                (false, Synonym(&["blue", "green"])),
            ],
            vec![
                (false, Term("red")),
                (true, Graph(RED_BLUE_GREEN, 0, Some(RED_DOUBLED))),
            ],
            vec![(true, Synonym(&["red", "blue"])), (false, Term("green"))],
            vec![(true, Term("absent")), (false, Term("red"))],
            vec![(true, Term("red")), (false, Term("absent"))],
        ]
    }

    /// Issue #2034: a query of one `Must` clause with `Should` clauses runs
    /// on block-max MaxScore; one of two `Must` clauses, on the Boolean's
    /// scorer.
    #[test]
    fn maxscore_takes_a_must_clause_with_should_clauses() {
        let store = build_phrase_block_store(0, 1);
        let reader = store.reader_for_tests().unwrap();
        for clauses in required_ors() {
            let query = phrase_clauses(&clauses, 1.0);
            let query = query.rewrite(reader.as_ref()).unwrap().unwrap_or(query);
            let musts = clauses.iter().filter(|(must, _)| *must).count();
            let Some(boolean) = is_maxscore_eligible(query.as_ref()) else {
                assert_eq!(musts, 2, "{clauses:?}: not eligible for block-max MaxScore");
                continue;
            };
            assert_eq!(musts, 1, "{clauses:?}: eligible for block-max MaxScore");
            assert!(
                matches!(MaxScoreExecutor::new(boolean, reader.as_ref()), Ok(Some(_))),
                "{clauses:?}: the query must run on block-max MaxScore"
            );
        }
    }

    /// Issue #2034: with `Must` clauses, block-max MaxScore returns the top
    /// k exhaustive scoring does, across corpora, boosts and k, on one
    /// segment and in the per-segment fanout. A top 1,000 holds every match,
    /// so that a document a `Must` clause does not hold shows.
    #[test]
    fn maxscore_top_k_is_exact_with_must_clauses() {
        for seed in [0u64, 1, 2, 3] {
            let store = build_phrase_block_store(seed, 1);
            let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
            for clauses in required_ors() {
                for boost in [1.0f32, 2.5, 0.0] {
                    let query = phrase_clauses(&clauses, boost);
                    for k in [1usize, 3, 10, 1_000] {
                        let label = format!("seed {seed}, {clauses:?}, boost {boost}, k {k}");
                        assert_top_k_is_exact(&searcher, query.as_ref(), k, &label);
                    }
                }
            }
        }
        for seed in [0u64, 1] {
            let store = build_phrase_block_store(seed, 4);
            for clauses in required_ors() {
                let query = phrase_clauses(&clauses, 1.0);
                for k in [1usize, 3, 10] {
                    let label = format!("fanout, seed {seed}, {clauses:?}, k {k}");
                    assert_fanout_top_k_is_exact(&store, query.as_ref(), k, &label);
                }
            }
        }
    }

    /// Issue #2034: over several segments with deleted documents and many
    /// ties, the top k of one `Must` term with `Should` terms, on block-max
    /// MaxScore, or of two, on the Boolean's scorer, equals the unpruned
    /// search's to the bit, and an exact total, which the executor counts
    /// without a floor, counts every live match.
    #[test]
    fn maxscore_with_must_clauses_is_exact_over_segments_with_deletes() {
        let store = build_tied_store_with_deletes();
        let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
        let term = |t: u32| -> Box<dyn Query> { Box::new(TermQuery::new("body", format!("t{t}"))) };
        let queries: [(&[u32], &[u32]); 3] = [
            (&[0], &[13, 26, 39]),
            (&[7], &(8..20).collect::<Vec<_>>()),
            (&[7, 20], &[33, 6, 0]),
        ];
        for (musts, shoulds) in queries {
            let query = || -> Box<dyn Query> {
                let mut builder = BooleanQueryBuilder::new();
                for &t in shoulds {
                    builder = builder.should(term(t));
                }
                for &t in musts {
                    builder = builder.must(term(t));
                }
                Box::new(builder.build())
            };
            assert_eq!(
                is_maxscore_eligible(query().as_ref()).is_some(),
                musts.len() == 1
            );
            for k in [1usize, 3, 10, 50] {
                let label = format!("musts {musts:?}, shoulds {shoulds:?}, k {k}");
                assert_fanout_top_k_is_exact(&store, query().as_ref(), k, &label);
            }
            let total = store
                .search(
                    LexicalSearchRequest::new(query())
                        .limit(3)
                        .track_total_hits(TrackTotalHits::Exact),
                )
                .unwrap()
                .total_hits
                .unwrap();
            let live = searcher.count(LexicalSearchRequest::new(query())).unwrap();
            assert_eq!(total.value, live, "musts {musts:?}: exact total");
            assert!(live > 10, "musts {musts:?}: {live} live matches");
            let top = store
                .search(LexicalSearchRequest::new(query()).limit(50))
                .unwrap()
                .hits;
            assert!(
                top.iter().all(|hit| !hit.doc_id.is_multiple_of(7)),
                "musts {musts:?}: a deleted document in the top 50"
            );
        }
    }

    // ---- `MustNot` clauses, Issue #2127 ----------------------------------

    /// `query`, a `BooleanQuery`, with `excluded` as `MustNot` clauses.
    fn without(query: Box<dyn Query>, excluded: &[Box<dyn Query>]) -> Box<dyn Query> {
        let query = query.as_any().downcast_ref::<BooleanQuery>();
        let mut query = query.expect("a BooleanQuery").clone();
        for clause in excluded {
            query.add_clause(BooleanClause::new(clause.clone_box(), Occur::MustNot));
        }
        Box::new(query)
    }

    /// Issue #2127: the scored clauses of queries that run on block-max
    /// MaxScore with `MustNot` clauses, with a `minimum_should_match`: an OR,
    /// one with a phrase, a counted one, a `Must` clause with a `Should` one,
    /// and a lone term, as a `Should` and as a `Must` clause.
    fn excluding_shapes() -> Vec<(Vec<(bool, PhraseOrClause)>, usize)> {
        use PhraseOrClause::*;
        vec![
            (vec![(false, Term("red")), (false, Term("green"))], 0),
            (
                vec![
                    (false, Phrase(&["red", "green"], 0)),
                    (false, Synonym(&["blue", "green"])),
                    (false, Term("red")),
                ],
                0,
            ),
            (
                vec![
                    (false, Term("red")),
                    (false, Term("green")),
                    (false, Term("filler")),
                ],
                2,
            ),
            (vec![(true, Term("red")), (false, Term("green"))], 0),
            (vec![(false, Term("red"))], 0),
            (vec![(true, Term("red"))], 0),
        ]
    }

    /// Issue #2127: sets of `MustNot` clauses over
    /// [`build_phrase_block_store`]: a term; one that most documents hold; a
    /// phrase; a sloppy one; nested Booleans, one with an exclusion of its
    /// own; a prefix; a fuzzy query, which is rewritten; two clauses; and a
    /// term the index lacks.
    fn exclusions() -> Vec<Vec<Box<dyn Query>>> {
        use crate::lexical::query::fuzzy::FuzzyQuery;
        use crate::lexical::query::phrase::PhraseQuery;
        use crate::lexical::query::prefix::PrefixQuery;

        let term = |t: &str| -> Box<dyn Query> { Box::new(TermQuery::new("body", t)) };
        let phrase = |words: [&str; 2], slop: u32| -> Box<dyn Query> {
            let words = words.map(String::from).to_vec();
            Box::new(PhraseQuery::new("body", words).with_slop(slop))
        };
        let both = BooleanQueryBuilder::new()
            .must(term("green"))
            .must(term("blue"));
        let apart = BooleanQueryBuilder::new()
            .should(term("blue"))
            .must_not(phrase(["blue", "blue"], 0));
        vec![
            vec![term("blue")],
            vec![term("filler")],
            vec![phrase(["red", "green"], 0)],
            vec![phrase(["green", "blue"], 2)],
            vec![Box::new(both.build())],
            vec![Box::new(apart.build())],
            vec![Box::new(PrefixQuery::new("body", "gr"))],
            vec![Box::new(FuzzyQuery::new("body", "blur"))],
            vec![phrase(["red", "red"], 0), term("blue")],
            vec![term("absent")],
        ]
    }

    /// Issue #2127: with `MustNot` clauses, block-max MaxScore returns the
    /// top k exhaustive scoring does, where the Boolean's matcher excludes
    /// them, across corpora, boosts and k, on one segment; a top 1,000 holds
    /// every match. In the per-segment fanout, its top k equals the
    /// unpruned one, and an exact total, the count of the Boolean's matcher.
    #[test]
    fn maxscore_top_k_is_exact_with_must_not_clauses() {
        for seed in [0u64, 1, 2] {
            let store = build_phrase_block_store(seed, 1);
            let reader = store.reader_for_tests().unwrap();
            let searcher = InvertedIndexSearcher::from_arc(Arc::clone(&reader));
            let count = |query: Box<dyn Query>| {
                let request = LexicalSearchRequest::new(query);
                searcher.count(request).unwrap()
            };
            for excluded in exclusions() {
                // Every clause but the term the index lacks excludes some
                // documents.
                for clause in &excluded {
                    let lacks = clause.description() == "body:absent";
                    let matches = count(clause.clone_box());
                    assert_eq!(matches == 0, lacks, "seed {seed}: {}", clause.description());
                }
                for (clauses, minimum) in excluding_shapes() {
                    for boost in [1.0f32, 2.5] {
                        let query = counted_phrase_clauses(&clauses, minimum, boost);
                        let query = without(query, &excluded);
                        let label = format!("seed {seed}, {}, boost {boost}", query.description());
                        let rewritten = query.rewrite(reader.as_ref()).unwrap();
                        let rewritten = rewritten.unwrap_or_else(|| query.clone_box());
                        let boolean = is_maxscore_eligible(rewritten.as_ref())
                            .unwrap_or_else(|| panic!("{label}: not eligible"));
                        assert!(
                            matches!(MaxScoreExecutor::new(boolean, reader.as_ref()), Ok(Some(_))),
                            "{label}: the query must run on block-max MaxScore"
                        );
                        for k in [1usize, 3, 10, 1_000] {
                            assert_top_k_is_exact(&searcher, query.as_ref(), k, &label);
                        }
                    }
                }
            }
        }
        let store = build_phrase_block_store(1, 4);
        let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
        for excluded in exclusions() {
            for (clauses, minimum) in excluding_shapes() {
                let query = without(counted_phrase_clauses(&clauses, minimum, 1.0), &excluded);
                let label = format!("fanout, {}", query.description());
                for k in [1usize, 3, 10] {
                    assert_fanout_top_k_is_exact(&store, query.as_ref(), k, &label);
                }
                assert_exact_total_is_the_count(&store, &searcher, query.as_ref(), &label);
            }
        }
    }

    /// Asserts that a top-3 search of `query` with an exact total counts what
    /// `count` does, with the query's own matcher, and returns that count.
    fn assert_exact_total_is_the_count(
        store: &crate::lexical::store::LexicalStore,
        searcher: &InvertedIndexSearcher,
        query: &dyn Query,
        label: &str,
    ) -> u64 {
        let request = LexicalSearchRequest::new(query.clone_box())
            .limit(3)
            .track_total_hits(TrackTotalHits::Exact);
        let total = store.search(request).unwrap().total_hits.unwrap().value;
        let request = LexicalSearchRequest::new(query.clone_box());
        let count = searcher.count(request).unwrap();
        assert_eq!(total, count, "{label}: exact total");
        count
    }

    /// Issue #2127: over several segments with deleted documents and many
    /// ties, the top k of 1, 3 and 12 terms without the documents of two terms
    /// or of three equals the unpruned search's to the bit, holds no document
    /// of those terms, and an exact total counts every live match.
    #[test]
    fn maxscore_with_must_not_clauses_is_exact_over_segments_with_deletes() {
        let store = build_tied_store_with_deletes();
        let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
        let term = |t: u32| -> Box<dyn Query> { Box::new(TermQuery::new("body", format!("t{t}"))) };
        let sets: [&[u32]; 3] = [&[7], &[0, 13, 26], &(8..20).collect::<Vec<_>>()];
        for shoulds in sets {
            for excluded in [&[34u32, 39][..], &[21, 27, 12]] {
                let should = |builder: BooleanQueryBuilder, &t: &u32| builder.should(term(t));
                let any = shoulds.iter().fold(BooleanQueryBuilder::new(), should);
                let any: Box<dyn Query> = Box::new(any.build());
                let clauses: Vec<_> = excluded.iter().map(|&t| term(t)).collect();
                let query = without(any.clone_box(), &clauses);
                let at = format!("shoulds {shoulds:?}, without {excluded:?}");
                assert!(is_maxscore_eligible(query.as_ref()).is_some(), "{at}");
                for k in [1usize, 3, 10, 50] {
                    let label = format!("{at}, k {k}");
                    assert_fanout_top_k_is_exact(&store, query.as_ref(), k, &label);
                }
                let live = assert_exact_total_is_the_count(&store, &searcher, query.as_ref(), &at);
                let all = searcher.count(LexicalSearchRequest::new(any)).unwrap();
                assert!(
                    live > 10 && live < all,
                    "{at}: {live} of {all} live matches"
                );
                let top = store
                    .search(LexicalSearchRequest::new(query).limit(1_500))
                    .unwrap()
                    .hits;
                assert_eq!(top.len() as u64, live, "{at}: every match");
                for hit in top {
                    let words = tied_words(hit.doc_id);
                    assert!(!hit.doc_id.is_multiple_of(7), "{at}: a deleted document");
                    assert!(
                        !excluded.iter().any(|t| words.contains(&format!("t{t}"))),
                        "{at}: document {} of an excluded term",
                        hit.doc_id
                    );
                }
            }
        }
    }

    /// Issue #2127: with geo queries excluded, checked from their index or
    /// from DocValues, block-max MaxScore returns the top k the Boolean's
    /// scorer does, on one segment and on three, and an exact total equals
    /// the count. A `Geo3dNearestQuery` does not match by segment, so that a
    /// query without its matches runs on the whole index as one, where a
    /// term's bound is one for all its segments.
    #[test]
    fn maxscore_is_exact_with_geo_must_not_clauses() {
        use crate::data::GeoPoint;
        use crate::lexical::query::geo::GeoDistanceQuery;
        use crate::lexical::query::geo3d::Geo3dNearestQuery;
        use crate::util::ecef::wgs84_to_ecef;

        let term = |t: &str| -> Box<dyn Query> { Box::new(TermQuery::new("body", t)) };
        let new = BooleanQueryBuilder::new;
        let shapes = [
            new().should(term("word")).should(term("alpha1")).build(),
            new().must(term("beta")).should(term("word")).build(),
            new().should(term("alpha1")).build(),
        ];
        let near = |meters: f64| -> Box<dyn Query> {
            let center = GeoPoint::new(35.03, 139.03);
            Box::new(GeoDistanceQuery::new("loc", center, meters))
        };
        let nearest: Box<dyn Query> = {
            let center = wgs84_to_ecef(35.0, 139.0, 0.0);
            Box::new(Geo3dNearestQuery::new("pos", center, 20))
        };
        let excluded = [
            ("near", near(3_000.0)),
            ("far", near(300.0)),
            ("nearest", nearest),
        ];
        for segments in [1u64, 3] {
            let store = count_fixture(segments, FILTER_CACHE);
            let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
            for shape in &shapes {
                let any: Box<dyn Query> = Box::new(shape.clone());
                let all = searcher
                    .count(LexicalSearchRequest::new(any.clone_box()))
                    .unwrap();
                for (name, clause) in &excluded {
                    let query = without(any.clone_box(), std::slice::from_ref(clause));
                    let at = format!("{}, {name}, {segments} segments", any.description());
                    assert!(is_maxscore_eligible(query.as_ref()).is_some(), "{at}");
                    let left =
                        assert_exact_total_is_the_count(&store, &searcher, query.as_ref(), &at);
                    assert!(left > 3 && left < all, "{at}: {left} of {all} matches");
                    for k in [1usize, 3, 10, 1_000] {
                        // The per-segment fanout scores with each segment's
                        // average length, the whole index with its own.
                        if segments == 1 || !query.matches_by_segment() {
                            assert_top_k_is_exact(&searcher, query.as_ref(), k, &at);
                        } else {
                            assert_fanout_top_k_is_exact(&store, query.as_ref(), k, &at);
                        }
                    }
                }
            }
        }
    }

    /// Issue #2127: the error of a `MustNot` clause in moving to a document
    /// reaches the search, asked last, as when it excludes nothing before it
    /// fails, and first, as when it excludes every document before.
    #[test]
    fn maxscore_returns_a_must_not_clauses_error() {
        let store = build_phrase_block_store(0, 1);
        let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
        let failing = |step: usize, fail_at: u64| -> Box<dyn Query> {
            Box::new(FailingClause {
                docs: (0..2_000).step_by(step).collect(),
                fail_at,
                score_fail_at: u64::MAX,
                drop_at: None,
            })
        };
        use PhraseOrClause::Term;
        for clauses in [
            vec![(false, Term("red")), (false, Term("green"))],
            vec![(true, Term("red")), (false, Term("green"))],
            vec![(false, Term("red"))],
        ] {
            for step in [1, 1_999] {
                for threshold in [None, Some(u64::MAX)] {
                    let search = |fail_at: u64| {
                        let query = phrase_clauses(&clauses, 1.0);
                        let query = without(query, &[failing(step, fail_at)]);
                        assert!(is_maxscore_eligible(query.as_ref()).is_some());
                        let collector =
                            TopDocsCollector::new(3).with_total_hits_threshold(threshold);
                        searcher.search_with_collector(query, collector)
                    };
                    let at = format!("{clauses:?}, step {step}, threshold {threshold:?}");
                    assert!(search(u64::MAX).is_ok(), "{at}");
                    match search(1_000) {
                        Ok(top) => panic!("{at}: {} hits, not an error", top.results().len()),
                        Err(error) => {
                            let error = error.to_string();
                            assert!(error.contains("a move to doc"), "{at}: {error}");
                        }
                    }
                }
            }
        }
    }

    // ---- Beside a `Filter` clause, Issue #2131 ---------------------------

    /// A filter of given documents, cached by its name, or not at all.
    #[derive(Debug, Clone)]
    struct Listed {
        name: String,
        docs: Vec<u64>,
        cached: bool,
    }

    impl Listed {
        fn new(name: &str, docs: impl IntoIterator<Item = u64>) -> Self {
            Listed {
                name: name.to_string(),
                docs: docs.into_iter().collect(),
                cached: true,
            }
        }
    }

    impl Query for Listed {
        fn matcher(
            &self,
            _reader: &dyn LexicalIndexReader,
        ) -> Result<Box<dyn crate::lexical::query::matcher::Matcher>> {
            let docs = self.docs.clone();
            Ok(Box::new(
                crate::lexical::query::matcher::PreComputedMatcher::new(docs),
            ))
        }
        fn scorer(
            &self,
            _reader: &dyn LexicalIndexReader,
        ) -> Result<Box<dyn crate::lexical::query::scorer::Scorer>> {
            panic!("a filter does not score")
        }
        fn boost(&self) -> f32 {
            1.0
        }
        fn set_boost(&mut self, _boost: f32) {}
        fn description(&self) -> String {
            self.name.clone()
        }
        fn clone_box(&self) -> Box<dyn Query> {
            Box::new(self.clone())
        }
        fn is_empty(&self, _reader: &dyn LexicalIndexReader) -> Result<bool> {
            Ok(self.docs.is_empty())
        }
        fn cost(&self, _reader: &dyn LexicalIndexReader) -> Result<u64> {
            Ok(self.docs.len() as u64)
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn cache_key(&self) -> Option<String> {
            self.cached.then(|| self.name.clone())
        }
    }

    /// The searches beside a filter that block-max MaxScore ran on this thread
    /// during `f`: whether each walked the filter's documents.
    fn walks_of<T>(f: impl FnOnce() -> T) -> (T, Vec<bool>) {
        use crate::lexical::index::inverted::maxscore::WALKS;
        WALKS.take();
        let result = f();
        (result, WALKS.take())
    }

    /// `+(clauses) #filter`, with `inside` as `MustNot` clauses of the inner
    /// Boolean and `outside` of the outer one, and the boosts of the two.
    fn beside(
        filter: &dyn Query,
        clauses: Box<dyn Query>,
        [inside, outside]: [&[Box<dyn Query>]; 2],
        boosts: [f32; 2],
    ) -> Box<dyn Query> {
        let mut inner = without(clauses, inside);
        inner.set_boost(boosts[0]);
        let outer = BooleanQueryBuilder::new()
            .must(inner)
            .filter(filter.clone_box())
            .boost(boosts[1]);
        without(Box::new(outer.build()), outside)
    }

    /// Issue #2131: beside a filter that leaves from none to all of the
    /// documents, a disjunction returns the top k exhaustive scoring does,
    /// with the same scores to the bit, on one segment, both by the filter's
    /// documents and in windows. With `MustNot` clauses in either Boolean or
    /// in both, with a boost on either, and written as one Boolean under a
    /// `minimum_should_match` of 1. With two boosts, the Boolean's scorer runs
    /// it.
    #[test]
    fn maxscore_top_k_is_exact_beside_a_filter() {
        use PhraseOrClause::*;
        let shapes: [&[(bool, PhraseOrClause)]; 4] = [
            &[(false, Term("red")), (false, Term("green"))],
            &[(false, Synonym(&["blue", "green"])), (false, Term("red"))],
            &[
                (false, Phrase(&["red", "green"], 0)),
                (false, Synonym(&["blue", "green"])),
                (false, Term("red")),
            ],
            &[
                (false, Term("absent")),
                (false, Term("blue")),
                (false, Term("red")),
            ],
        ];
        let term = |t: &str| -> Box<dyn Query> { Box::new(TermQuery::new("body", t)) };
        let none: &[Box<dyn Query>] = &[];
        let (blue, gone) = ([term("blue")], [term("green"), term("absent")]);
        let exclusions: [[&[Box<dyn Query>]; 2]; 4] =
            [[none, none], [&blue, none], [none, &blue], [&blue, &gone]];
        let (mut walked, mut windowed) = (0, 0);
        for seed in [0u64, 1] {
            let store = build_phrase_block_store(seed, 1);
            let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
            let filters: Vec<Box<dyn Query>> = vec![
                Box::new(Listed::new("every 40th", (0..2_000).step_by(40))),
                Box::new(Listed::new("every 7th", (3..2_000).step_by(7))),
                Box::new(Listed::new("a stretch", 1_200..1_300)),
                Box::new(Listed::new("the last half", 900..2_000)),
                Box::new(Listed::new("all", 0..2_000)),
                Box::new(Listed::new("nothing", [])),
                term("filler"),
                term("blue"),
                term("absent"),
            ];
            for filter in &filters {
                for clauses in shapes {
                    let phrase = clauses
                        .iter()
                        .any(|(_, clause)| matches!(clause, Phrase(..)));
                    let mut queries: Vec<(Box<dyn Query>, bool)> = Vec::new();
                    for (i, excluded) in exclusions.into_iter().enumerate() {
                        let boosts = [[1.0, 1.0], [2.5, 1.0], [1.0, 0.7], [2.5, 0.7]][i];
                        for boosts in [[1.0, 1.0], boosts] {
                            let scored = phrase_clauses(clauses, 1.0);
                            let query = beside(filter.as_ref(), scored, excluded, boosts);
                            queries.push((query, boosts != [2.5, 0.7]));
                        }
                    }
                    let mut flat = counted_phrase_clauses(clauses, 1, 2.5);
                    let boolean = flat.as_any().downcast_ref::<BooleanQuery>().unwrap();
                    let mut boolean = boolean.clone();
                    boolean.add_clause(BooleanClause::new(filter.clone_box(), Occur::Filter));
                    flat = Box::new(boolean);
                    queries.push((flat, true));
                    for (query, eligible) in queries {
                        let label = format!("seed {seed}, {}", query.description());
                        let form = is_maxscore_eligible(query.as_ref());
                        assert_eq!(form.is_some(), eligible, "{label}");
                        for k in [1usize, 3, 10, 1_000] {
                            let ((), ran) = walks_of(|| {
                                assert_top_k_is_exact(&searcher, query.as_ref(), k, &label)
                            });
                            assert!(ran.len() <= usize::from(eligible), "{label}: {ran:?}");
                            assert!(!phrase || !ran.contains(&true), "{label}: walked");
                            walked += ran.iter().filter(|&&walks| walks).count();
                            windowed += ran.iter().filter(|&&walks| !walks).count();
                        }
                    }
                }
            }
        }
        assert!(walked > 500, "{walked} searches walked the filter");
        assert!(windowed > 500, "{windowed} searches ran in windows");
    }

    /// Issue #2131: a disjunction that is the only scored clause of another
    /// Boolean query, without a filter, returns the top k exhaustive scoring
    /// does, with the same scores to the bit: with `MustNot` clauses in either
    /// Boolean or in both, with any `minimum_should_match`, and with a boost on
    /// either. With two boosts, the Boolean's scorer runs it.
    #[test]
    fn maxscore_top_k_is_exact_for_a_disjunction_in_a_boolean() {
        use PhraseOrClause::*;
        let clauses = [
            (false, Term("red")),
            (false, Phrase(&["red", "green"], 0)),
            (false, Term("blue")),
        ];
        let term = |t: &str| -> Box<dyn Query> { Box::new(TermQuery::new("body", t)) };
        let none: &[Box<dyn Query>] = &[];
        let (green, gone) = ([term("green")], [term("blue"), term("absent")]);
        let exclusions: [[&[Box<dyn Query>]; 2]; 4] = [
            [none, none],
            [&green, none],
            [none, &green],
            [&green, &gone],
        ];
        let mut matched = 0;
        for segments in [1, 3] {
            let store = build_phrase_block_store(3, segments);
            let reader = store.reader_for_tests().unwrap();
            let searcher = InvertedIndexSearcher::from_arc(Arc::clone(&reader));
            for [inside, outside] in exclusions {
                for minimum in 0..=clauses.len() + 1 {
                    for boosts in [[1.0, 1.0], [2.5, 1.0], [1.0, 0.7], [2.5, 0.7]] {
                        let inner = counted_phrase_clauses(&clauses, minimum, boosts[0]);
                        let outer = BooleanQueryBuilder::new()
                            .must(without(inner, inside))
                            .boost(boosts[1]);
                        let query = without(Box::new(outer.build()), outside);
                        let label = format!("{segments} segments, {}", query.description());
                        match is_maxscore_eligible(query.as_ref()) {
                            Some(form) => assert!(
                                matches!(MaxScoreExecutor::new(form, reader.as_ref()), Ok(Some(_))),
                                "{label}: the query must run on block-max MaxScore"
                            ),
                            None => assert_eq!(boosts, [2.5, 0.7], "{label}: not eligible"),
                        }
                        for k in [1usize, 10, 1_000] {
                            if segments == 1 {
                                assert_top_k_is_exact(&searcher, query.as_ref(), k, &label);
                            } else {
                                assert_fanout_top_k_is_exact(&store, query.as_ref(), k, &label);
                            }
                        }
                        let collector = TopDocsCollector::new(1);
                        let top = searcher.search_with_collector(query, collector).unwrap();
                        matched += usize::from(!top.results().is_empty());
                    }
                }
            }
        }
        // Of 160, those with a minimum above the clauses match nothing, nor do
        // some with an exclusion.
        assert!(matched >= 80, "{matched} queries match a document");
    }

    /// Issue #2131: a phrase or a graph phrase beside a filter runs on
    /// block-max MaxScore where the filter leaves more than half of the
    /// segment's documents, and on the Boolean's matcher where it leaves half
    /// or fewer, which checks the phrase's positions only in those. A term and
    /// a synonym run on MaxScore beside either, also with a phrase excluded, and
    /// a phrase does without a filter.
    #[test]
    fn a_phrase_beside_a_filter_runs_on_maxscore_where_it_leaves_over_half() {
        use crate::lexical::query::phrase::PhraseQuery;
        use PhraseOrClause::*;
        let store = build_phrase_block_store(0, 1);
        let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
        let graph = Graph(&[(0, 1, &["red"]), (1, 2, &["green"])], 0, None);
        let phrase = Phrase(&["red", "green"], 0);
        for (clause, asks_positions) in [
            (Term("green"), false),
            (Synonym(&["green", "blue"]), false),
            (phrase, true),
            (graph, true),
        ] {
            let any = || phrase_clauses(&[(false, Term("red")), (false, clause)], 1.0);
            assert!(is_maxscore_eligible(any().as_ref()).is_some());
            for (left, runs) in [(1_000, !asks_positions), (1_001, true)] {
                let filter = Listed::new(&format!("the first {left}"), 0..left);
                let words = ["blue", "red"].map(str::to_string).to_vec();
                let excluded: Box<dyn Query> = Box::new(PhraseQuery::new("body", words));
                let query = beside(&filter, any(), [&[excluded], &[]], [1.0, 1.0]);
                assert!(is_maxscore_eligible(query.as_ref()).is_some());
                let search = || {
                    let top = TopDocsCollector::new(10);
                    ranked_bits(
                        searcher
                            .search_with_collector(query.clone_box(), top)
                            .unwrap()
                            .results(),
                    )
                };
                // The first search caches the set.
                let first = search();
                assert_eq!(first.len(), 10);
                let (hits, ran) = walks_of(search);
                assert_eq!(hits, first, "{}", query.description());
                assert_eq!(ran.len(), usize::from(runs), "{}", query.description());
            }
        }
    }

    /// Issue #2131: over several segments with deleted documents and many
    /// ties, the top k of 3 and 12 terms beside a filter equals the unpruned
    /// search's to the bit, and an exact total counts every live match. The
    /// filter leaves few documents, most of them, and those of one segment;
    /// one of them holds deleted documents alone.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn maxscore_beside_a_filter_is_exact_over_segments_with_deletes() {
        let store = build_tied_store_with_deletes();
        let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
        let term = |t: u32| -> Box<dyn Query> { Box::new(TermQuery::new("body", format!("t{t}"))) };
        let filters = [
            Listed::new("every 11th", (0..1_500).step_by(11)),
            Listed::new("not every 5th", (0..1_500).filter(|id| id % 5 != 0)),
            Listed::new("the second segment", 500..1_000),
            Listed::new("deleted", (0..1_500).step_by(7)),
        ];
        let (mut walked, mut windowed) = (0, 0);
        for filter in &filters {
            for shoulds in [0..3u32, 8..20] {
                for excluded in [&[][..], &[21, 27, 12]] {
                    let should = |builder: BooleanQueryBuilder, t: u32| builder.should(term(t));
                    let any = shoulds.clone().fold(BooleanQueryBuilder::new(), should);
                    let clauses: Vec<_> = excluded.iter().map(|&t| term(t)).collect();
                    let any = Box::new(any.build());
                    let query = beside(filter, any, [&[], &clauses], [1.0, 1.0]);
                    let at = format!("{}, {shoulds:?}, without {excluded:?}", filter.name);
                    assert!(is_maxscore_eligible(query.as_ref()).is_some(), "{at}");
                    let (hits, ran) = on_one_thread(|| {
                        walks_of(|| {
                            for k in [1usize, 3, 10, 50] {
                                let label = format!("{at}, k {k}");
                                assert_fanout_top_k_is_exact(&store, query.as_ref(), k, &label);
                            }
                            let query = query.as_ref();
                            let live =
                                assert_exact_total_is_the_count(&store, &searcher, query, &at);
                            let request = LexicalSearchRequest::new(query.clone_box());
                            let hits = store.search(request.limit(1_500)).unwrap().hits;
                            assert_eq!(hits.len() as u64, live, "{at}: every match");
                            hits
                        })
                    });
                    walked += ran.iter().filter(|&&walks| walks).count();
                    windowed += ran.iter().filter(|&&walks| !walks).count();
                    let words_of = |t: u32| format!("t{t}");
                    let expected: Vec<u64> = filter
                        .docs
                        .iter()
                        .copied()
                        .filter(|id| !id.is_multiple_of(7))
                        .filter(|&id| {
                            let words = tied_words(id);
                            let holds = |t: u32| words.contains(&words_of(t));
                            shoulds.clone().any(holds) && !excluded.iter().any(|&t| holds(t))
                        })
                        .collect();
                    let mut ids: Vec<u64> = hits.iter().map(|hit| hit.doc_id).collect();
                    ids.sort_unstable();
                    assert_eq!(ids, expected, "{at}");
                    assert_eq!(ids.is_empty(), filter.name == "deleted", "{at}");
                }
            }
        }
        assert!(walked > 50, "{walked} segments walked the filter");
        assert!(windowed > 50, "{windowed} segments ran in windows");
    }

    /// Issue #2131: block-max MaxScore uses a filter's set only when it is
    /// cached. The first segment of the first search finds none, and the
    /// Boolean's matcher computes it, once; the segments after it, and those
    /// of the next search, which looks the set up once, run on MaxScore. A
    /// filter without a key, and one without a cache, never do. The hits are
    /// the same.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn maxscore_uses_the_set_of_a_filter_once_it_is_cached() {
        for (budget, cached, runs, lookups) in [
            (FILTER_CACHE, true, [2, 3], [(0, 1), (1, 1)]),
            (FILTER_CACHE, false, [0, 0], [(0, 0), (0, 0)]),
            (0, true, [0, 0], [(0, 0), (0, 0)]),
        ] {
            let store = count_fixture(3, budget);
            let reader = store.reader_for_tests().unwrap();
            let inverted = reader.as_any().downcast_ref::<InvertedIndexReader>();
            let inverted = inverted.unwrap();
            let searcher = InvertedIndexSearcher::from_arc(Arc::clone(&reader));
            let mut filter = Listed::new("even", (0..120).step_by(2));
            filter.cached = cached;
            let any = should_terms(&["alpha1", "alpha2"]);
            let query = beside(&filter, any, [&[], &[]], [1.0, 1.0]);
            let mut found = Vec::new();
            for (search, runs) in runs.into_iter().enumerate() {
                let at = format!("budget {budget}, cached {cached}, search {search}");
                let (hits, ran) = on_one_thread(|| {
                    walks_of(|| {
                        let collector = TopDocsCollector::new(200);
                        let top = searcher.search_with_collector(query.clone_box(), collector);
                        ranked_bits(top.unwrap().results())
                    })
                });
                assert_eq!(ran.len(), runs, "{at}: segments on MaxScore");
                let stats = inverted.query_cache_stats();
                assert_eq!((stats.hits, stats.misses), lookups[search], "{at}");
                found.push(hits);
            }
            // The even ids with an `i % 3` of 1 or 2, but the deleted 50.
            let mut ids: Vec<u64> = found[0].iter().map(|&(id, _)| id).collect();
            ids.sort_unstable();
            let expected = (0..120).step_by(2).filter(|id| id % 3 != 0 && *id != 50);
            assert_eq!(ids, expected.collect::<Vec<u64>>());
            assert_eq!(found[0], found[1], "budget {budget}, cached {cached}");
        }
    }

    /// Issue #2131: once a segment of a search found a filter's set missing, the
    /// others that do without it do not ask the cache for it again, even when
    /// another search has cached it since, until their own search has it.
    #[test]
    fn a_search_that_misses_a_filters_set_does_not_ask_again() {
        use crate::lexical::index::inverted::query_cache::{OnMiss, SearchFilters};

        let store = count_fixture(1, FILTER_CACHE);
        let reader = store.reader_for_tests().unwrap();
        let inverted = reader.as_any().downcast_ref::<InvertedIndexReader>();
        let inverted = inverted.unwrap();
        let filter = Listed::new("even", (0..120).step_by(2));
        let has = |search: &SearchFilters, on_miss: OnMiss| {
            let set = inverted.cached_matching_doc_ids(&filter, Some(search), on_miss);
            set.unwrap().is_some()
        };
        let (search, other, later) = Default::default();
        assert!(!has(&search, OnMiss::Leave), "no search has cached it");
        assert!(has(&other, OnMiss::Compute));
        assert!(!has(&search, OnMiss::Leave), "asked again");
        assert!(has(&search, OnMiss::Compute));
        assert!(has(&search, OnMiss::Leave), "kept by the search");
        assert!(has(&later, OnMiss::Leave), "cached");
        let stats = inverted.query_cache_stats();
        assert_eq!((stats.hits, stats.misses), (2, 1));
    }

    /// Issue #2131: a search that only wants a filter's set when it holds more
    /// than half of the index's documents leaves one that holds fewer, or that
    /// is missing, for all of its segments. It keeps the one it left, which its
    /// segments still match the filter from, without the cache.
    #[test]
    fn a_search_that_leaves_a_set_of_few_documents_does_not_ask_again() {
        use crate::lexical::index::inverted::query_cache::{OnMiss, SearchFilters};

        let store = count_fixture(1, FILTER_CACHE);
        let reader = store.reader_for_tests().unwrap();
        let inverted = reader.as_any().downcast_ref::<InvertedIndexReader>();
        let inverted = inverted.unwrap();
        let half = inverted.doc_count() / 2;
        let live = (0..120).filter(|&id| !inverted.is_deleted(id));
        let live: Vec<u64> = live.collect();
        for (left, most) in [(half, false), (half + 1, true)] {
            let docs = live.iter().copied().take(left as usize);
            let filter = Listed::new(&format!("the first {left}"), docs);
            let has = |search: Option<&SearchFilters>, on_miss: OnMiss| {
                let set = inverted.cached_matching_doc_ids(&filter, search, on_miss);
                set.unwrap().is_some()
            };
            let (search, missing) = <(SearchFilters, SearchFilters)>::default();
            assert!(
                !has(None, OnMiss::LeaveFew),
                "{left}: no search has cached it"
            );
            assert!(!has(Some(&missing), OnMiss::LeaveFew), "{left}: nor yet");
            assert!(has(Some(&missing), OnMiss::Compute));
            assert!(
                !has(Some(&missing), OnMiss::LeaveFew),
                "{left}: asked again"
            );

            let hits = || inverted.query_cache_stats().hits;
            let before = hits();
            assert_eq!(has(None, OnMiss::LeaveFew), most, "{left}: the whole index");
            assert_eq!(hits(), before + 1);
            for _ in 0..2 {
                assert_eq!(has(Some(&search), OnMiss::LeaveFew), most, "{left}");
                assert_eq!(search.missed(), !most, "{left}");
            }
            assert!(
                has(Some(&search), OnMiss::Compute),
                "{left}: the filter's own"
            );
            assert!(has(Some(&search), OnMiss::Leave), "{left}: of any size");
            assert_eq!(hits(), before + 2, "{left}: one lookup by the search");
        }
    }

    /// Issue #2131: over several segments, a phrase beside a filter runs on
    /// block-max MaxScore when the filter leaves more than half of the index's
    /// documents, in the segments of which it leaves more than half too.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_phrase_beside_a_filter_runs_on_maxscore_by_the_index_and_the_segment() {
        use PhraseOrClause::*;
        // 500 documents in each segment: of the third, half or one more is left.
        let store = build_phrase_block_store(0, 4);
        let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
        for (left, runs) in [(900, 0), (1_000, 0), (1_250, 2), (1_251, 3), (2_000, 4)] {
            let filter = Listed::new(&format!("the first {left}"), 0..left);
            let clauses = [(false, Term("red")), (false, Phrase(&["red", "green"], 0))];
            let any = phrase_clauses(&clauses, 1.0);
            let query = beside(&filter, any, [&[], &[]], [1.0, 1.0]);
            let search = || {
                let top = TopDocsCollector::new(10);
                let top = searcher.search_with_collector(query.clone_box(), top);
                ranked_bits(top.unwrap().results())
            };
            let first = on_one_thread(search);
            assert_eq!(first.len(), 10);
            let (hits, ran) = on_one_thread(|| walks_of(search));
            assert_eq!(hits, first, "the first {left}");
            assert_eq!(ran, vec![false; runs], "the first {left}");
        }
    }

    /// Issue #2131: a filter beside clauses that match nothing is not
    /// computed, as before (Issue #2121): not by block-max MaxScore, which
    /// computes no set, nor by the Boolean's matcher.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_filter_beside_a_disjunction_without_a_match_is_not_computed() {
        let store = count_fixture(DRAIN_SEGMENTS, FILTER_CACHE);
        let filter = DrainCountingQuery::new(Duration::ZERO, false);
        for (words, computed) in [(["absent", "lacking"], 0), (["alpha1", "alpha2"], 1)] {
            let query = beside(&filter, should_terms(&words), [&[], &[]], [1.0, 1.0]);
            assert!(is_maxscore_eligible(query.as_ref()).is_some());
            let search = || store.search(LexicalSearchRequest::new(query).limit(200));
            let results = on_one_thread(|| with_own_count(search)).unwrap();
            assert_eq!(filter.built(), (computed, 0), "{words:?}");
            assert_eq!(results.hits.is_empty(), computed == 0, "{words:?}");
        }
    }

    /// Issue #2131: the error of a `MustNot` clause in moving to a document
    /// reaches a search beside a filter, by the filter's documents and in
    /// windows.
    #[test]
    fn maxscore_returns_a_must_not_clauses_error_beside_a_filter() {
        let store = build_phrase_block_store(0, 1);
        let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
        for (filter, walks) in [
            (Listed::new("every 10th", (0..2_000).step_by(10)), true),
            (Listed::new("all", 0..2_000), false),
        ] {
            let search = |fail_at: u64| {
                let failing: Box<dyn Query> = Box::new(FailingClause {
                    docs: vec![0, 1_999],
                    fail_at,
                    score_fail_at: u64::MAX,
                    drop_at: None,
                });
                let any = should_terms(&["red", "green", "filler"]);
                let query = beside(&filter, any, [&[], &[failing]], [1.0, 1.0]);
                assert!(is_maxscore_eligible(query.as_ref()).is_some());
                walks_of(|| searcher.search_with_collector(query, TopDocsCollector::new(3)))
            };
            // The first search caches the set.
            assert!(search(u64::MAX).0.is_ok());
            let (top, ran) = search(u64::MAX);
            assert_eq!(top.unwrap().results().len(), 3, "{}", filter.name);
            assert_eq!(ran, [walks], "{}", filter.name);
            let first = if walks { 10 } else { 1 };
            match search(first).0 {
                Ok(top) => panic!("{}: {} hits", filter.name, top.results().len()),
                Err(error) => {
                    let error = error.to_string();
                    assert!(error.contains("a move to doc"), "{}: {error}", filter.name);
                }
            }
        }
    }

    // ---- A `minimum_should_match` above 1, Issue #2036 -------------------

    /// Issue #2036: `Should` clauses for a `minimum_should_match`: three
    /// terms; a phrase, a synonym and a term; a graph phrase and two terms;
    /// and three terms of which the index lacks one.
    fn counted_ors() -> Vec<Vec<(bool, PhraseOrClause)>> {
        use PhraseOrClause::*;
        let should = |clauses: &[PhraseOrClause]| clauses.iter().map(|&c| (false, c)).collect();
        vec![
            should(&[Term("red"), Term("green"), Term("blue")]),
            should(&[
                Phrase(&["red", "green"], 0),
                Synonym(&["blue", "green"]),
                Term("red"),
            ]),
            should(&[
                Graph(RED_BLUE_GREEN, 0, Some(RED_DOUBLED)),
                Term("blue"),
                Term("green"),
            ]),
            should(&[Term("red"), Term("absent"), Term("blue")]),
        ]
    }

    /// Issue #2036: a `Should`-only query, with a `minimum_should_match`
    /// from 1 to one above its clauses, runs on block-max MaxScore and
    /// returns the top k that exhaustive scoring does, where the Boolean's
    /// scorer counts the clauses with `MinShouldMatchMatcher`, across
    /// corpora, boosts and k, on one segment. In the per-segment fanout, its
    /// top k equals the unpruned one, and an exact total equals the count of
    /// the Boolean's matcher.
    #[test]
    fn maxscore_top_k_is_exact_with_a_minimum_should_match() {
        for seed in [0u64, 1, 2, 3] {
            let store = build_phrase_block_store(seed, 1);
            let reader = store.reader_for_tests().unwrap();
            let searcher = InvertedIndexSearcher::from_arc(Arc::clone(&reader));
            for clauses in counted_ors() {
                for minimum in 1..=clauses.len() + 1 {
                    let query = counted_phrase_clauses(&clauses, minimum, 1.0);
                    let query = query.rewrite(reader.as_ref()).unwrap().unwrap_or(query);
                    let boolean = is_maxscore_eligible(query.as_ref())
                        .unwrap_or_else(|| panic!("{clauses:?}, minimum {minimum}: not eligible"));
                    assert!(
                        matches!(MaxScoreExecutor::new(boolean, reader.as_ref()), Ok(Some(_))),
                        "{clauses:?}, minimum {minimum}: the query must run on block-max MaxScore"
                    );
                    for boost in [1.0f32, 2.5, 0.0] {
                        let query = counted_phrase_clauses(&clauses, minimum, boost);
                        for k in [1usize, 3, 10, 1_000] {
                            let label = format!(
                                "seed {seed}, {clauses:?}, minimum {minimum}, boost {boost}, k {k}"
                            );
                            assert_top_k_is_exact(&searcher, query.as_ref(), k, &label);
                        }
                    }
                }
            }
        }
        for seed in [0u64, 1] {
            let store = build_phrase_block_store(seed, 4);
            let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
            for clauses in counted_ors() {
                for minimum in 2..=clauses.len() + 1 {
                    let query = || counted_phrase_clauses(&clauses, minimum, 1.0);
                    for k in [1usize, 3, 10] {
                        let label =
                            format!("fanout, seed {seed}, {clauses:?}, minimum {minimum}, k {k}");
                        assert_fanout_top_k_is_exact(&store, query().as_ref(), k, &label);
                    }
                    let total = store
                        .search(
                            LexicalSearchRequest::new(query())
                                .limit(3)
                                .track_total_hits(TrackTotalHits::Exact),
                        )
                        .unwrap()
                        .total_hits
                        .unwrap();
                    let count = searcher.count(LexicalSearchRequest::new(query())).unwrap();
                    assert_eq!(
                        total.value, count,
                        "fanout, seed {seed}, {clauses:?}, minimum {minimum}: exact total"
                    );
                }
            }
        }
    }

    /// Issue #2036: over several segments with deleted documents and many
    /// ties, the top k of 3, 12 and 40 terms under a `minimum_should_match`
    /// of 2, 3, their number and one more equals the unpruned search's to
    /// the bit, and an exact total, which the executor counts without a
    /// floor, equals the count of the Boolean's matcher.
    #[test]
    fn maxscore_with_a_minimum_should_match_is_exact_over_segments_with_deletes() {
        let store = build_tied_store_with_deletes();
        let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
        let terms: Vec<String> = (0..40).map(|t| format!("t{t}")).collect();
        let terms: Vec<&str> = terms.iter().map(String::as_str).collect();
        let sets: [&[&str]; 3] = [&terms[..3], &terms[8..20], &terms[..]];
        for set in sets {
            for minimum in [2, 3, set.len(), set.len() + 1] {
                let query = || -> Box<dyn Query> {
                    let mut builder = BooleanQueryBuilder::new();
                    for term in set {
                        builder = builder.should(Box::new(TermQuery::new("body", *term)));
                    }
                    Box::new(builder.minimum_should_match(minimum).build())
                };
                let at = format!("{} terms, minimum {minimum}", set.len());
                assert!(is_maxscore_eligible(query().as_ref()).is_some(), "{at}");
                for k in [1usize, 3, 10, 50] {
                    assert_fanout_top_k_is_exact(
                        &store,
                        query().as_ref(),
                        k,
                        &format!("{at}, k {k}"),
                    );
                }
                let total = store
                    .search(
                        LexicalSearchRequest::new(query())
                            .limit(3)
                            .track_total_hits(TrackTotalHits::Exact),
                    )
                    .unwrap()
                    .total_hits
                    .unwrap();
                let live = searcher.count(LexicalSearchRequest::new(query())).unwrap();
                assert_eq!(total.value, live, "{at}: exact total");
                if minimum == 2 {
                    assert!(live > 10, "{at}: {live} live matches");
                }
                let top = store
                    .search(LexicalSearchRequest::new(query()).limit(50))
                    .unwrap()
                    .hits;
                assert!(
                    top.iter().all(|hit| !hit.doc_id.is_multiple_of(7)),
                    "{at}: a deleted document in the top 50"
                );
                if minimum == 2 && set.len() > 3 {
                    assert!(
                        top.windows(2).any(|w| w[0].score == w[1].score),
                        "{at}: no tie in the top 50"
                    );
                }
            }
        }
    }

    /// Issue #2036: under a `minimum_should_match` of 2, block-max MaxScore
    /// checks a phrase's positions on fewer candidates once the top k holds
    /// documents above the other clauses' bounds, and the searcher's top-k
    /// entry takes this path. "red green" is in all of 1,000 documents,
    /// "gold", many times, in every 50th, and "silver" in every 10th of the
    /// others, so that 100 documents match two clauses, the 20 of "gold"
    /// above the rest. A search for the top 3 checks fewer candidates than
    /// one whose k no heap fills, which reads the two cheaper clauses'
    /// documents, as a `minimum_should_match` allows without a floor, and
    /// that one fewer than the matcher-driven path, which checks a match
    /// twice (its matcher's and its scorer's own).
    #[test]
    fn maxscore_checks_fewer_phrase_candidates_under_a_minimum_should_match() {
        use crate::Document;
        use crate::lexical::query::phrase::test_hooks::candidates_checked;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;
        use PhraseOrClause::*;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        for id in 0..1000u64 {
            let text = if id.is_multiple_of(50) {
                "red green gold gold gold gold gold filler"
            } else if id.is_multiple_of(10) {
                "red green silver filler filler filler"
            } else {
                "red green filler filler filler filler"
            };
            let doc = Document::builder().add_text("body", text).build();
            store.upsert_document(id, doc).unwrap();
        }
        store.commit().unwrap();
        let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
        let clauses = [
            (false, Phrase(&["red", "green"], 0)),
            (false, Term("gold")),
            (false, Term("silver")),
        ];
        let query = || counted_phrase_clauses(&clauses, 2, 1.0);
        let checked = |k: usize, maxscore: bool| {
            let before = candidates_checked();
            if maxscore {
                let found = searcher
                    .search_with_collector(query(), TopDocsCollector::new(k))
                    .unwrap();
                assert_eq!(found.results().len(), k.min(100), "top {k}");
            } else {
                searcher
                    .search_with_collector(query(), NonBmwTopDocs(TopDocsCollector::new(k)))
                    .unwrap();
            }
            candidates_checked() - before
        };
        for k in [3usize, 1_000_000] {
            assert_top_k_is_exact(&searcher, query().as_ref(), k, "red green, gold, silver");
        }
        let pruned = checked(3, true);
        let unpruned = checked(1_000_000, true);
        let regular = checked(3, false);
        assert!(
            pruned < unpruned,
            "MaxScore checked {pruned} candidates for the top 3, {unpruned} unpruned"
        );
        assert!(
            unpruned < regular,
            "MaxScore checked {unpruned} candidates unpruned, the matcher-driven path {regular}"
        );
    }

    // ---- Multi-term clauses that score by a constant, Issue #2042 ------

    /// Issue #2042: Boolean queries on the stores of `build_tied_store`,
    /// whose terms are `t0` to `t39`, with prefix, wildcard, regexp and
    /// fuzzy clauses that score by a constant, each with whether block-max
    /// MaxScore takes it: `Should` clauses alone, boosted or under a
    /// `minimum_should_match` of 2; two prefixes, whose documents tie; a
    /// `Must` prefix with `Should` terms; a `Must` term with a `Should`
    /// prefix; and a prefix under a scoring rewrite, which it does not take.
    fn constant_ors() -> Vec<(&'static str, bool, Box<dyn Query>)> {
        use crate::lexical::query::fuzzy::FuzzyQuery;
        use crate::lexical::query::multi_term::RewriteMethod;
        use crate::lexical::query::prefix::PrefixQuery;
        use crate::lexical::query::regexp::RegexpQuery;
        use crate::lexical::query::wildcard::WildcardQuery;

        let term = |t: &str| -> Box<dyn Query> { Box::new(TermQuery::new("body", t)) };
        let prefix = |p: &str| -> Box<dyn Query> { Box::new(PrefixQuery::new("body", p)) };
        let shoulds = |clauses: Vec<Box<dyn Query>>| -> Box<dyn Query> {
            let mut builder = BooleanQueryBuilder::new();
            for clause in clauses {
                builder = builder.should(clause);
            }
            Box::new(builder.build())
        };
        let wildcard = Box::new(WildcardQuery::new("body", "t2?").unwrap());
        let regexp = Box::new(RegexpQuery::new("body", "t3[0-4]").unwrap());
        let fuzzy = Box::new(
            FuzzyQuery::new("body", "t13")
                .max_edits(1)
                .with_rewrite_method(RewriteMethod::ConstantScore),
        );
        let boosted = Box::new(PrefixQuery::new("body", "t1").with_boost(2.5));
        let scoring = Box::new(
            PrefixQuery::new("body", "t1")
                .with_rewrite_method(RewriteMethod::TopTermsScoring { max_expansions: 50 }),
        );
        vec![
            (
                "a term or a prefix",
                true,
                shoulds(vec![term("t5"), prefix("t1")]),
            ),
            (
                "terms or a wildcard",
                true,
                shoulds(vec![term("t3"), term("t22"), wildcard]),
            ),
            (
                "a term or a regexp",
                true,
                shoulds(vec![term("t7"), regexp]),
            ),
            (
                "a term or a fuzzy term",
                true,
                shoulds(vec![term("t2"), fuzzy]),
            ),
            (
                "a term or a boosted prefix, the query boosted",
                true,
                Box::new(
                    BooleanQueryBuilder::new()
                        .should(term("t5"))
                        .should(boosted)
                        .boost(0.5)
                        .build(),
                ),
            ),
            (
                "two prefixes",
                true,
                shoulds(vec![prefix("t1"), prefix("t2")]),
            ),
            (
                "two terms or a prefix, two to match",
                true,
                Box::new(
                    BooleanQueryBuilder::new()
                        .should(term("t17"))
                        .should(term("t5"))
                        .should(prefix("t3"))
                        .minimum_should_match(2)
                        .build(),
                ),
            ),
            (
                "a Must prefix with Should terms",
                true,
                Box::new(
                    BooleanQueryBuilder::new()
                        .must(prefix("t1"))
                        .should(term("t3"))
                        .should(term("t25"))
                        .build(),
                ),
            ),
            (
                "a Must term with a Should prefix",
                true,
                Box::new(
                    BooleanQueryBuilder::new()
                        .must(term("t7"))
                        .should(prefix("t2"))
                        .should(term("t30"))
                        .build(),
                ),
            ),
            (
                "a term or a scoring prefix",
                false,
                shoulds(vec![term("t5"), scoring]),
            ),
        ]
    }

    /// Issue #2042: block-max MaxScore takes the queries of `constant_ors`
    /// it should, as the store rewrites them, and each one's top k equals
    /// the Boolean's scorer's to the bit on one segment with deleted
    /// documents and many ties. On three segments, the fanout's top k equals
    /// its unpruned one, an exact total counts every live match, and no
    /// deleted document is a hit.
    #[test]
    fn maxscore_takes_multi_term_clauses_that_score_by_a_constant() {
        let one = build_tied_store(1);
        let three = build_tied_store(3);
        let one_reader = one.reader_for_tests().unwrap();
        let one_searcher = InvertedIndexSearcher::from_arc(one_reader.clone());
        let three_searcher = InvertedIndexSearcher::from_arc(three.reader_for_tests().unwrap());
        for (label, takes, query) in constant_ors() {
            let rewritten = query
                .rewrite(one_reader.as_ref())
                .unwrap()
                .unwrap_or_else(|| query.clone_box());
            match is_maxscore_eligible(rewritten.as_ref()) {
                Some(boolean) => {
                    assert!(takes, "{label}: taken by block-max MaxScore");
                    assert!(
                        matches!(
                            MaxScoreExecutor::new(boolean, one_reader.as_ref()),
                            Ok(Some(_))
                        ),
                        "{label}: the query must run on block-max MaxScore"
                    );
                }
                None => assert!(!takes, "{label}: not taken by block-max MaxScore"),
            }
            for k in [1usize, 3, 10, 50] {
                let at = format!("{label}, k {k}");
                assert_top_k_is_exact(&one_searcher, query.as_ref(), k, &at);
                assert_fanout_top_k_is_exact(&three, query.as_ref(), k, &at);
            }
            let total = three
                .search(
                    LexicalSearchRequest::new(query.clone_box())
                        .limit(3)
                        .track_total_hits(TrackTotalHits::Exact),
                )
                .unwrap()
                .total_hits
                .unwrap();
            let live = three_searcher
                .count(LexicalSearchRequest::new(query.clone_box()))
                .unwrap();
            assert_eq!(total.value, live, "{label}: exact total");
            assert!(live > 10, "{label}: {live} live matches");
            let top = three
                .search(LexicalSearchRequest::new(query.clone_box()).limit(50))
                .unwrap()
                .hits;
            assert!(
                top.iter().all(|hit| !hit.doc_id.is_multiple_of(7)),
                "{label}: a deleted document in the top 50"
            );
        }
    }

    /// Issue #2041: on the stores of `build_tied_store`, whose segments
    /// hold the documents of a prefix in a bit set, a prefix, a wildcard and
    /// a regexp that score by a constant match every live document that
    /// holds one of their terms, alone, beside a term and in a conjunction.
    /// The expected documents come from the words the store was built from,
    /// not from the index. An exact total counts them, and each top k equals
    /// the unpruned search's.
    #[test]
    fn dense_multi_term_queries_match_every_live_document_of_their_terms() {
        use crate::lexical::index::inverted::core::automaton::PrefixAutomaton;
        use crate::lexical::index::inverted::reader::InvertedIndexReader;
        use crate::lexical::query::prefix::PrefixQuery;
        use crate::lexical::query::regexp::RegexpQuery;
        use crate::lexical::query::wildcard::WildcardQuery;
        use crate::lexical::reader::MatchingDocs;

        let term = |t: &str| -> Box<dyn Query> { Box::new(TermQuery::new("body", t)) };
        let prefix = |p: &str| -> Box<dyn Query> { Box::new(PrefixQuery::new("body", p)) };
        type Holds = fn(&str) -> bool;
        let cases: Vec<(&str, Box<dyn Query>, Holds, Holds)> = vec![
            ("a prefix", prefix("t1"), |w| w.starts_with("t1"), |_| true),
            (
                "a wildcard",
                Box::new(WildcardQuery::new("body", "t2?").unwrap()),
                |w| w.len() == 3 && w.starts_with("t2"),
                |_| true,
            ),
            (
                "a regexp",
                Box::new(RegexpQuery::new("body", "t3[0-4]").unwrap()),
                |w| ["t30", "t31", "t32", "t33", "t34"].contains(&w),
                |_| true,
            ),
            (
                "a term or a prefix",
                Box::new(
                    BooleanQueryBuilder::new()
                        .should(term("t5"))
                        .should(prefix("t1"))
                        .build(),
                ),
                |w| w == "t5" || w.starts_with("t1"),
                |_| true,
            ),
            (
                "a Must prefix with a Should term",
                Box::new(
                    BooleanQueryBuilder::new()
                        .must(prefix("t1"))
                        .should(term("t3"))
                        .build(),
                ),
                |w| w.starts_with("t1"),
                |_| true,
            ),
            (
                "a Must term and a Must prefix",
                Box::new(
                    BooleanQueryBuilder::new()
                        .must(term("t7"))
                        .must(prefix("t2"))
                        .build(),
                ),
                |w| w.starts_with("t2"),
                |w| w == "t7",
            ),
        ];
        for segments in [1u64, 3] {
            let store = build_tied_store(segments);
            let reader = store.reader_for_tests().unwrap();
            let inverted = reader
                .as_any()
                .downcast_ref::<InvertedIndexReader>()
                .unwrap();
            assert_eq!(inverted.segment_count() as u64, segments);
            for segment in inverted.segment_readers() {
                let docs = segment
                    .read()
                    .unwrap()
                    .matching_docs("body", &PrefixAutomaton::new("t1"))
                    .unwrap();
                assert!(
                    matches!(docs, MatchingDocs::Dense(_)),
                    "a bit set on {segments} segments"
                );
            }
            let searcher = InvertedIndexSearcher::from_arc(reader.clone());
            for (label, query, holds, also) in &cases {
                let at = format!("{label}, {segments} segments");
                let expected: Vec<u64> = (0..1_500u64)
                    .filter(|id| !id.is_multiple_of(7))
                    .filter(|&id| {
                        let words = tied_words(id);
                        words.iter().any(|w| holds(w)) && words.iter().any(|w| also(w))
                    })
                    .collect();
                assert!(expected.len() > 50, "{at}: {} documents", expected.len());
                let result = store
                    .search(
                        LexicalSearchRequest::new(query.clone_box())
                            .limit(1_000_000)
                            .track_total_hits(TrackTotalHits::Exact),
                    )
                    .unwrap();
                let mut hits: Vec<u64> = result.hits.iter().map(|hit| hit.doc_id).collect();
                hits.sort_unstable();
                assert_eq!(hits, expected, "{at}: the documents");
                let total = store
                    .search(
                        LexicalSearchRequest::new(query.clone_box())
                            .limit(3)
                            .track_total_hits(TrackTotalHits::Exact),
                    )
                    .unwrap()
                    .total_hits
                    .unwrap();
                assert_eq!(total.value, expected.len() as u64, "{at}: exact total");
                for k in [1usize, 10] {
                    if segments == 1 {
                        assert_top_k_is_exact(&searcher, query.as_ref(), k, &at);
                    }
                    assert_fanout_top_k_is_exact(&store, query.as_ref(), k, &at);
                }
            }
        }
    }

    /// The words of document `id` of `build_blended_store`: `q<id % 5>`,
    /// then `p<NN>` for each rank `r` below 30 that divides `id` by `r + 2`,
    /// named out of the order of the ranks.
    fn blended_words(id: u64) -> Vec<String> {
        let mut words = vec![format!("q{}", id % 5)];
        for rank in (0..30u64).filter(|rank| id.is_multiple_of(rank + 2)) {
            words.push(format!("p{:02}", (rank * 7) % 30));
        }
        words
    }

    /// A store of 9,000 documents of `blended_words` in `segments` segments,
    /// with every 11th deleted (Issue #2045). On one segment the 16 `p`
    /// terms of ranks 0 to 15 hold more than 512 documents each, which a
    /// top-k search of a prefix keeps unread; on three, those of ranks 0 to
    /// 3 do in each segment.
    fn build_blended_store(segments: u64) -> crate::lexical::store::LexicalStore {
        use crate::Document;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        const DOCS: u64 = 9_000;
        for id in 0..DOCS {
            let doc = Document::builder()
                .add_text("body", blended_words(id).join(" "))
                .build();
            store.upsert_document(id, doc).unwrap();
            if (id + 1).is_multiple_of(DOCS / segments) {
                store.commit().unwrap();
            }
        }
        store.commit().unwrap();
        for id in (0..DOCS).step_by(11) {
            store.delete_document_by_internal_id(id).unwrap();
        }
        store.commit().unwrap();
        store
    }

    /// Issue #2045: a top-k search of a constant-score multi-term query that
    /// keeps its most frequent terms unread, alone, beside a term, in a
    /// conjunction and excluded, finds what a search of every match does: an
    /// exact total, which gathers the terms, counts the live documents its
    /// words give; the top k without a total and with a total up to a bound
    /// are the exact total's top k; a total up to a bound counts up to it.
    /// On one segment, and through the fanout of three.
    #[test]
    fn a_top_k_search_that_keeps_terms_unread_finds_what_a_search_of_every_match_does() {
        use crate::lexical::query::prefix::PrefixQuery;
        use crate::lexical::query::wildcard::WildcardQuery;

        let term = |t: &str| -> Box<dyn Query> { Box::new(TermQuery::new("body", t)) };
        let prefix = |p: &str| -> Box<dyn Query> { Box::new(PrefixQuery::new("body", p)) };
        type Holds = fn(&[String]) -> bool;
        let has_p: Holds = |words| words.iter().any(|w| w.starts_with('p'));
        let cases: Vec<(&str, Box<dyn Query>, Holds)> = vec![
            ("a prefix", prefix("p"), has_p),
            (
                "a wildcard",
                Box::new(WildcardQuery::new("body", "p?1").unwrap()),
                |words| words.iter().any(|w| w.starts_with('p') && w.ends_with('1')),
            ),
            (
                "a term or a prefix",
                Box::new(
                    BooleanQueryBuilder::new()
                        .should(term("q1"))
                        .should(prefix("p"))
                        .build(),
                ),
                |words| words.iter().any(|w| w == "q1" || w.starts_with('p')),
            ),
            (
                "a Must term and a Must prefix",
                Box::new(
                    BooleanQueryBuilder::new()
                        .must(term("q2"))
                        .must(prefix("p"))
                        .build(),
                ),
                |words| words.iter().any(|w| w == "q2") && words.iter().any(|w| w.starts_with('p')),
            ),
            (
                "a Must term without a prefix",
                Box::new(
                    BooleanQueryBuilder::new()
                        .must(term("q3"))
                        .must_not(prefix("p0"))
                        .build(),
                ),
                |words| {
                    words.iter().any(|w| w == "q3") && !words.iter().any(|w| w.starts_with("p0"))
                },
            ),
        ];
        for segments in [1u64, 3] {
            let store = build_blended_store(segments);
            let reader = store.reader_for_tests().unwrap();
            let searcher = InvertedIndexSearcher::from_arc(reader.clone());
            for (label, query, holds) in &cases {
                let at = format!("{label}, {segments} segments");
                let expected: Vec<u64> = (0..9_000u64)
                    .filter(|id| !id.is_multiple_of(11))
                    .filter(|&id| holds(&blended_words(id)))
                    .collect();
                assert!(expected.len() > 300, "{at}: {} documents", expected.len());
                let search = |limit: usize, total: TrackTotalHits| {
                    store
                        .search(
                            LexicalSearchRequest::new(query.clone_box())
                                .limit(limit)
                                .track_total_hits(total),
                        )
                        .unwrap()
                };
                let every = search(1_000_000, TrackTotalHits::Exact);
                let mut docs: Vec<u64> = every.hits.iter().map(|hit| hit.doc_id).collect();
                docs.sort_unstable();
                assert_eq!(docs, expected, "{at}: the documents");
                assert_eq!(
                    every.total_hits.unwrap(),
                    TotalHits::exact(expected.len() as u64),
                    "{at}: exact total"
                );
                let bits = |hits: &[SearchHit]| -> Vec<(u64, u32)> {
                    hits.iter()
                        .map(|hit| (hit.doc_id, hit.score.to_bits()))
                        .collect()
                };
                for k in [1usize, 10, 100] {
                    let exact = search(k, TrackTotalHits::Exact);
                    let top = search(k, TrackTotalHits::Disabled);
                    assert_eq!(bits(&top.hits), bits(&exact.hits), "{at}: top {k}");
                    assert!(top.total_hits.is_none(), "{at}: top {k}");
                    let bounded = search(k, TrackTotalHits::UpTo(200));
                    assert_eq!(
                        bits(&bounded.hits),
                        bits(&exact.hits),
                        "{at}: top {k}, up to 200"
                    );
                    assert_eq!(
                        bounded.total_hits.unwrap(),
                        TotalHits::from_count(expected.len() as u64, 200),
                        "{at}: top {k}, total up to 200"
                    );
                    if segments == 1 {
                        assert_top_k_is_exact(&searcher, query.as_ref(), k, &at);
                    }
                }
            }
        }
    }

    /// Issue #2045: a top-k search keeps a multi-term query's most frequent
    /// terms unread when it counts no total or one up to a bound, alone, in
    /// a disjunction and in a conjunction, and gathers them when it counts
    /// an exact total or its collector cannot prune.
    #[test]
    fn only_a_top_k_search_without_an_exact_total_keeps_terms_unread() {
        use crate::lexical::query::multi_term::BLENDED;
        use crate::lexical::query::prefix::PrefixQuery;

        let store = build_blended_store(1);
        let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
        let prefix = || -> Box<dyn Query> { Box::new(PrefixQuery::new("body", "p")) };
        let queries: Vec<(&str, Box<dyn Query>)> = vec![
            ("alone", prefix()),
            (
                "in a disjunction",
                Box::new(
                    BooleanQueryBuilder::new()
                        .should(Box::new(TermQuery::new("body", "q1")))
                        .should(prefix())
                        .build(),
                ),
            ),
            (
                "in a conjunction",
                Box::new(
                    BooleanQueryBuilder::new()
                        .must(Box::new(TermQuery::new("body", "q2")))
                        .must(prefix())
                        .build(),
                ),
            ),
        ];
        let blended = |run: &dyn Fn()| {
            BLENDED.with(|count| count.set(0));
            run();
            BLENDED.with(|count| count.get())
        };
        let mut missed = Vec::new();
        for (label, query) in &queries {
            for (total, keeps) in [
                (TrackTotalHits::Disabled, true),
                (TrackTotalHits::UpTo(200), true),
                (TrackTotalHits::Exact, false),
            ] {
                let count = blended(&|| {
                    searcher
                        .search(
                            LexicalSearchRequest::new(query.clone_box())
                                .limit(10)
                                .track_total_hits(total),
                        )
                        .unwrap();
                });
                if (count > 0) != keeps {
                    missed.push(format!("{label}, {total:?}: {count}"));
                }
            }
            let count = blended(&|| {
                searcher
                    .search_with_collector(
                        query.clone_box(),
                        NonBmwTopDocs(TopDocsCollector::new(10)),
                    )
                    .unwrap();
            });
            if count > 0 {
                missed.push(format!("{label}, a collector that cannot prune: {count}"));
            }
        }
        assert!(missed.is_empty(), "{missed:?}");
    }

    /// Issue #2045: the matcher of a prefix's copy for top scores, which
    /// walks the lists it keeps unread beside the gathered documents, moves
    /// through the same documents as the gathered matcher, by `next` and by
    /// `skip_to` targets drawn from a fixed seed, over a segment with
    /// deleted documents.
    #[test]
    fn a_matcher_that_keeps_terms_unread_moves_as_the_gathered_one() {
        use crate::lexical::query::multi_term::BLENDED;
        use crate::lexical::query::prefix::PrefixQuery;

        let store = build_blended_store(1);
        let reader = store.reader_for_tests().unwrap();
        let gathered = PrefixQuery::new("body", "p");
        let copy = gathered.for_top_scores().unwrap();
        let walk = |query: &dyn Query| -> Vec<u64> {
            let mut matcher = query.matcher(reader.as_ref()).unwrap();
            let mut docs = Vec::new();
            while !matcher.is_exhausted() {
                docs.push(matcher.doc_id());
                if !matcher.next().unwrap() {
                    break;
                }
            }
            docs
        };
        BLENDED.with(|count| count.set(0));
        assert_eq!(walk(copy.as_ref()), walk(&gathered));
        assert!(BLENDED.with(|count| count.get()) > 0);

        let mut state = 2045u64;
        let mut draw = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..20 {
            let mut blended = copy.matcher(reader.as_ref()).unwrap();
            let mut plain = gathered.matcher(reader.as_ref()).unwrap();
            let mut target = 0u64;
            for _ in 0..50 {
                // Targets mostly ahead, now and then behind or at the
                // current document, and past the last one.
                target = match draw() % 10 {
                    0 => target.saturating_sub(draw() % 20),
                    9 => 9_000 + draw() % 10,
                    _ => target + draw() % 400,
                };
                let found = (
                    blended.skip_to(target).unwrap(),
                    plain.skip_to(target).unwrap(),
                );
                assert_eq!(found.0, found.1, "skip to {target}");
                assert_eq!(
                    (blended.doc_id(), blended.is_exhausted()),
                    (plain.doc_id(), plain.is_exhausted()),
                    "skip to {target}"
                );
                if plain.is_exhausted() {
                    break;
                }
            }
        }
    }

    // ---- A floor shared by the segments of the fanout, Issue #1866 -------

    /// A store with one segment per batch of `(id, body)` documents,
    /// committed in order, so that the segments' generations follow the
    /// batches.
    fn store_of_batches(batches: &[Vec<(u64, String)>]) -> crate::lexical::store::LexicalStore {
        use crate::Document;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        for batch in batches {
            for (id, body) in batch {
                let doc = Document::builder().add_text("body", body.as_str()).build();
                store.upsert_document(*id, doc).unwrap();
            }
            store.commit().unwrap();
        }
        store
    }

    /// Runs `f` in a rayon pool of one thread, where the fanout searches the
    /// segments one after the other, in the order of their generations.
    #[cfg(not(target_arch = "wasm32"))]
    fn on_one_thread<T: Send>(f: impl FnOnce() -> T + Send) -> T {
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(f)
    }

    /// Issue #1866: a segment prunes with the k-th best score an earlier
    /// segment has shared, before its own heap is full. The first segment
    /// holds three documents of `alpha` four times; the second, 400 of
    /// `alpha` once, which all score less. Searched on one thread, the second
    /// segment collects none of them, through the term loop and through
    /// block-max OR. The caller's collector counts it: without a total asked
    /// for, the hits the segments forward (3); with a total up to 1, the
    /// matches the segments counted (3), which the fanout reports unclipped.
    /// Without the shared floor the second segment filled its heap before it
    /// pruned, and both were 6.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_later_segment_prunes_with_the_floor_an_earlier_one_shared() {
        use crate::Document;
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::config::InvertedIndexConfig;
        use crate::lexical::index::inverted::InvertedIndex;

        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage, InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        let add = |writer: &mut Box<dyn crate::lexical::writer::LexicalIndexWriter>, body: &str| {
            let doc = Document::builder().add_text("body", body).build();
            writer.add_document(doc).unwrap();
        };
        for _ in 0..3 {
            add(&mut writer, "alpha alpha alpha alpha omega");
        }
        writer.commit().unwrap();
        let weak = format!("alpha omega {}", "filler ".repeat(40));
        for _ in 0..400 {
            add(&mut writer, &weak);
        }
        writer.commit().unwrap();
        drop(writer);
        let reader = index.reader().unwrap();
        let segments = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap()
            .segment_count();
        assert_eq!(segments, 2, "the search fans out over two segments");
        let searcher = InvertedIndexSearcher::from_arc(reader);

        let queries: [(&str, Box<dyn Query>); 2] = [
            ("term", Box::new(TermQuery::new("body", "alpha"))),
            ("should", should_terms(&["alpha", "omega"])),
        ];
        for (label, query) in queries {
            for threshold in [None, Some(1)] {
                let label = format!("{label}, threshold {threshold:?}");
                let collected = on_one_thread(|| {
                    searcher.search_with_collector(
                        query.clone_box(),
                        TopDocsCollector::new(3).with_total_hits_threshold(threshold),
                    )
                })
                .unwrap();
                let mut ids: Vec<u64> = collected.results().iter().map(|hit| hit.doc_id).collect();
                ids.sort_unstable();
                assert_eq!(ids, [0, 1, 2], "{label}: the first segment's documents");
                assert_eq!(
                    collected.total_hits(),
                    3,
                    "{label}: the second segment collected nothing"
                );
            }
        }
    }

    /// Issue #1866: a document that ties the k-th best score another segment
    /// shared still ranks first by a lower id, so it is not pruned. The first
    /// segment holds ids 10 to 14, the second ids 0 to 4, all of the same
    /// text, and a constant-score query scores them alike, with bounds equal
    /// to the score: searched on one thread, the top k are exactly ids `0..k`.
    /// A floor at the shared score itself made the second segment skip them,
    /// and returned ids from 10.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_tie_in_a_later_segment_with_a_lower_id_still_ranks_first() {
        use crate::lexical::query::constant_score::ConstantScoreQuery;

        let batch = |ids: std::ops::Range<u64>| {
            ids.map(|id| (id, "beta gamma".to_string()))
                .collect::<Vec<_>>()
        };
        let store = store_of_batches(&[batch(10..15), batch(0..5)]);
        assert_eq!(
            store.stats().unwrap().segment_count,
            2,
            "the search fans out over two segments"
        );
        let query: Box<dyn Query> = Box::new(
            ConstantScoreQuery::new(Box::new(TermQuery::new("body", "beta"))).with_boost(2.0),
        );
        for k in [1usize, 3] {
            let results = on_one_thread(|| {
                store.search(LexicalSearchRequest::new(query.clone_box()).limit(k))
            })
            .unwrap();
            let ids: Vec<u64> = results.hits.iter().map(|hit| hit.doc_id).collect();
            let expected: Vec<u64> = (0..k as u64).collect();
            assert_eq!(ids, expected, "k {k}");
        }
    }

    /// Issue #2043: the top k does not depend on which thread searched which
    /// segment. Twenty segments share out the ids in turn, so the documents
    /// that tie at any rank are spread over all of them. A constant score
    /// ties every match, and its top k are the lowest ids. A term scores a
    /// document by its length, one of three in every segment, and its top k
    /// are those of a search that keeps every match. Both hold whatever the
    /// number of threads, and when many searches share them.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn the_fanout_top_k_does_not_depend_on_the_threads() {
        use crate::lexical::query::constant_score::ConstantScoreQuery;

        const SEGMENTS: u64 = 20;
        let batches: Vec<Vec<(u64, String)>> = (0..SEGMENTS)
            .map(|segment| {
                (0..30)
                    // The higher ids first: a segment's age says nothing of
                    // its ids.
                    .map(|i| i * SEGMENTS + (SEGMENTS - 1 - segment))
                    .map(|id| {
                        let filler = "filler ".repeat((id / SEGMENTS % 3) as usize);
                        (id, format!("beta {filler}"))
                    })
                    .collect()
            })
            .collect();
        let store = store_of_batches(&batches);
        assert_eq!(store.stats().unwrap().segment_count, SEGMENTS as u32);
        let term = TermQuery::new("body", "beta");
        let constant = ConstantScoreQuery::new(Box::new(term.clone()));

        for threads in [1, 2, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            for k in [1usize, 7, 45] {
                let label = format!("{threads} threads");
                // Many at a time, from the pool's own threads.
                pool.install(|| {
                    (0..40).into_par_iter().for_each(|_| {
                        let hits = store
                            .search(
                                LexicalSearchRequest::new(constant.clone_box())
                                    .limit(k)
                                    .track_total_hits(TrackTotalHits::Exact),
                            )
                            .unwrap();
                        let ids: Vec<u64> = hits.hits.iter().map(|hit| hit.doc_id).collect();
                        assert_eq!(ids, (0..k as u64).collect::<Vec<_>>(), "{label}, k {k}");
                        assert_eq!(
                            hits.total_hits,
                            Some(TotalHits::exact(600)),
                            "{label}, k {k}"
                        );
                        assert_fanout_top_k_is_exact(&store, &term, k, &label);
                    })
                });
            }
        }
    }

    /// Issue #2051: neither a field-sorted search nor a count depends on
    /// which thread searched which segment. In twenty segments, `n` rises
    /// from segment to segment, so that a sort by it rules segments out, and
    /// `tie` holds one of three values in every segment, so that the
    /// documents that tie at any rank are spread over all of them. The hits
    /// are those of the sort itself, whatever the number of threads, and when
    /// many searches share them, and the totals and counts are exact.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_field_sort_and_a_count_do_not_depend_on_the_threads() {
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::inverted::{InvertedIndex, InvertedIndexConfig};
        use crate::lexical::query::prefix::PrefixQuery;

        const SEGMENTS: u64 = 20;
        const EACH: u64 = 30;
        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage, InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        for id in 0..SEGMENTS * EACH {
            // Two documents of three match.
            let body = if id % 3 == 0 { "gamma" } else { "beta" };
            writer
                .add_document(
                    crate::Document::builder()
                        .add_text("body", body)
                        .add_integer("n", id as i64)
                        .add_integer("tie", (id % 5 % 3) as i64)
                        .build(),
                )
                .unwrap();
            if (id + 1) % EACH == 0 {
                writer.commit().unwrap();
            }
        }
        let reader = index.reader().unwrap();
        let segments = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap()
            .segment_count();
        assert_eq!(segments, SEGMENTS as usize);
        let searcher = InvertedIndexSearcher::from_arc(reader);
        let query = || Box::new(TermQuery::new("body", "beta")) as Box<dyn Query>;
        let matching: Vec<u64> = (0..SEGMENTS * EACH).filter(|id| id % 3 != 0).collect();
        // The ids of a sort by `field`, ties by the lower id.
        let sorted = |field: &str, ascending: bool, limit: usize| {
            let key = |id: u64| if field == "n" { id } else { id % 5 % 3 };
            let mut ids = matching.clone();
            ids.sort_by(|&a, &b| {
                let by_key = key(a).cmp(&key(b));
                let by_key = if ascending { by_key } else { by_key.reverse() };
                by_key.then(a.cmp(&b))
            });
            ids.truncate(limit);
            ids
        };

        for threads in [1, 2, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            // Many at a time, from the pool's own threads.
            pool.install(|| {
                (0..60_usize).into_par_iter().for_each(|round| {
                    let field = ["n", "tie"][round % 2];
                    let ascending = round / 2 % 2 == 0;
                    let limit = [1, 7, 45][round / 4 % 3];
                    let label = format!("{threads} threads, {field} {ascending}, top {limit}");
                    let params = LexicalSearchRequest::new(query()).limit(limit).params;
                    let sort = SortSpec::of_field(field, ascending);
                    let (hits, counted) = searcher
                        .search_field_sorted(query(), &sort, &params, None)
                        .unwrap();
                    let ids: Vec<u64> = hits.iter().map(|hit| hit.doc_id).collect();
                    assert_eq!(ids, sorted(field, ascending, limit), "{label}");
                    assert_eq!(counted, matching.len() as u64, "{label}");
                    // The count of one term is its document frequency, which
                    // no segment is searched for; a prefix's is not.
                    let prefix = Box::new(PrefixQuery::new("body", "be")) as Box<dyn Query>;
                    let count = searcher.count(LexicalSearchRequest::new(prefix)).unwrap();
                    assert_eq!(count, matching.len() as u64, "{label}");
                })
            });
        }
    }

    /// Issue #2051: a field-sorted search only counts the matches of the
    /// segments whose own range of keys cannot reach the top k, and collects
    /// the others (#944). Sorted upwards, the first segment leads, with a
    /// floor of 30. The second's keys are all past it, and the third's are
    /// not: judged by its neighbour's range, it would be left out.
    #[test]
    fn a_field_sort_rules_a_segment_out_by_its_own_range() {
        use crate::engine::interrupt::{CancelFlag, test_hooks};
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::inverted::{InvertedIndex, InvertedIndexConfig};

        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage, InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        for segment in [[0, 10, 20, 30], [1000, 1010, 1020, 1030], [5, 15, 25, 35]] {
            for n in segment {
                writer
                    .add_document(
                        crate::Document::builder()
                            .add_text("body", "beta")
                            .add_integer("n", n)
                            // The same range in every segment.
                            .add_integer("even", n % 1000 / 10)
                            .build(),
                    )
                    .unwrap();
            }
            writer.commit().unwrap();
        }
        let searcher = InvertedIndexSearcher::from_arc(index.reader().unwrap());
        let query = || Box::new(TermQuery::new("body", "beta")) as Box<dyn Query>;
        let params = LexicalSearchRequest::new(query()).limit(4).params;
        let (hits, counted) = searcher
            .search_field_sorted(query(), &SortSpec::of_field("n", true), &params, None)
            .unwrap();
        let ids: Vec<u64> = hits.iter().map(|hit| hit.doc_id).collect();
        assert_eq!(ids, [0, 8, 1, 9], "the keys 0, 5, 10 and 15");
        assert_eq!(counted, 12);

        // Only a segment that is ruled out is counted without collecting it:
        // the first check of that count stops the search.
        for (field, ruled_out) in [("n", true), ("even", false)] {
            let flag = CancelFlag::new();
            let armed = test_hooks::arm(&flag, Some(Site::Count));
            let interrupt = Interrupt::never().cancelled_by(&flag);
            let found = searcher.search_field_sorted(
                query(),
                &SortSpec::of_field(field, true),
                &params,
                Some(&interrupt),
            );
            assert_eq!(found.is_err(), ruled_out, "{field}");
            assert_eq!(armed.stops().contains(&Site::Count), ruled_out, "{field}");
        }
    }

    /// Issue #2154: in a descending sort, the documents without a value of the
    /// segment that leads are last, so its values set the floor that rules the
    /// other segments out. Once the top k needs a document without a value,
    /// there is no floor, and every segment is collected.
    #[test]
    fn a_descending_field_sort_takes_its_floor_from_the_values() {
        use crate::engine::interrupt::{CancelFlag, test_hooks};
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::inverted::{InvertedIndex, InvertedIndexConfig};

        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage, InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        // The documents 0 to 2, 3 to 6, and 7 to 9.
        let segments: [&[Option<i64>]; 3] = [
            &[Some(0), Some(10), Some(20)],
            &[None, Some(100), Some(110), None],
            &[Some(5), Some(15), Some(25)],
        ];
        for segment in segments {
            for n in segment {
                let mut document = crate::Document::builder().add_text("body", "beta");
                if let Some(n) = n {
                    document = document.add_integer("n", *n);
                }
                writer.add_document(document.build()).unwrap();
            }
            writer.commit().unwrap();
        }
        let searcher = InvertedIndexSearcher::from_arc(index.reader().unwrap());
        let query = || Box::new(TermQuery::new("body", "beta")) as Box<dyn Query>;
        let sort = SortSpec::of_field("n", false);
        let want = [5, 4, 9, 2, 8, 1, 7, 0, 3, 6];
        for (limit, ruled_out) in [(1, true), (2, true), (3, false), (10, false)] {
            let params = LexicalSearchRequest::new(query()).limit(limit).params;
            let (hits, counted) = searcher
                .search_field_sorted(query(), &sort, &params, None)
                .unwrap();
            let ids: Vec<u64> = hits.iter().map(|hit| hit.doc_id).collect();
            assert_eq!(ids, want[..limit], "top {limit}");
            assert_eq!(counted, 10, "top {limit}");

            // Only a segment that is ruled out is counted without collecting
            // it: the first check of that count stops the search.
            let flag = CancelFlag::new();
            let armed = test_hooks::arm(&flag, Some(Site::Count));
            let interrupt = Interrupt::never().cancelled_by(&flag);
            let found = searcher.search_field_sorted(query(), &sort, &params, Some(&interrupt));
            assert_eq!(found.is_err(), ruled_out, "top {limit}");
            let stopped = armed.stops().contains(&Site::Count);
            assert_eq!(stopped, ruled_out, "top {limit}");
        }
    }

    /// Issues #1965 and #2051: a count's job reads the interrupt of its own
    /// count, not the one current on the thread that runs it, another
    /// request's cancelled one here.
    #[test]
    fn a_counts_job_reads_its_own_interrupt() {
        use super::fanout::SegmentJobs;
        use crate::engine::interrupt::CancelFlag;

        let searcher = populated_searcher(3);
        let segments = searcher
            .reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap()
            .segment_readers()
            .to_vec();
        let jobs = CountJobs {
            query: wildcard(),
            views: SegmentViews::for_query(&searcher.reader, wildcard().as_ref()).unwrap(),
            segments,
            interrupt: Some(Interrupt::never().cancelled_by(&CancelFlag::new())),
        };
        let expected = searcher
            .count(LexicalSearchRequest::new(wildcard()))
            .unwrap();
        assert!(expected > 0);

        let other = CancelFlag::new();
        other.raise();
        let _other = Interrupt::never().cancelled_by(&other).enter();
        let mut counted = jobs.new_part();
        for segment in 0..jobs.len() {
            jobs.search(segment, &mut counted).unwrap();
        }
        assert_eq!(counted, expected);
    }

    /// Issue #2043: the hits of the segments reach the caller's collector in
    /// the order of the segments, however the threads shared them, so that a
    /// collector that breaks ties by arrival, or stops early, is not at their
    /// mercy.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn the_fanout_forwards_the_segments_hits_in_order() {
        /// Keeps the ids in the order they came.
        #[derive(Debug, Default)]
        struct Arrivals(Vec<u64>);

        impl Collector for Arrivals {
            fn collect(&mut self, doc_id: u64, _score: f32) -> Result<()> {
                self.0.push(doc_id);
                Ok(())
            }
            fn results(&self) -> Vec<SearchHit> {
                Vec::new()
            }
            fn total_hits(&self) -> u64 {
                self.0.len() as u64
            }
            fn needs_more(&self) -> bool {
                self.0.len() < 35
            }
            fn min_score(&self) -> f32 {
                0.0
            }
            fn reset(&mut self) {
                self.0.clear();
            }
            fn bmw_capable(&self) -> bool {
                true
            }
        }

        // Twenty segments of two documents, fewer than a segment's top 10.
        let batches: Vec<Vec<(u64, String)>> = (0..20)
            .map(|i| vec![(2 * i, "beta".to_string()), (2 * i + 1, "beta".to_string())])
            .collect();
        let store = store_of_batches(&batches);
        let reader = store.reader_for_tests().unwrap();
        let searcher = InvertedIndexSearcher::from_arc(reader);
        for round in 0..200 {
            let arrived = searcher
                .search_with_collector(
                    Box::new(TermQuery::new("body", "beta")),
                    Arrivals::default(),
                )
                .unwrap();
            assert_eq!(arrived.0, (0..35).collect::<Vec<_>>(), "round {round}");
        }
    }

    /// Issue #1866: with the shared floor, the fanout's top k is still exact,
    /// with the segments searched one after the other and in parallel.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn the_fanout_top_k_stays_exact_with_a_shared_floor() {
        use crate::lexical::query::prefix::PrefixQuery;

        let interleaved = build_interleaved_store(4);
        let should = should_terms(&["alpha", "beta", "gamma"]);
        let alpha: Box<dyn Query> = Box::new(TermQuery::new("body", "alpha"));
        let ties = store_of_batches(&[
            (10..15).map(|id| (id, "beta gamma".to_string())).collect(),
            (0..5).map(|id| (id, "beta gamma".to_string())).collect(),
        ]);
        let beta: Box<dyn Query> = Box::new(TermQuery::new("body", "beta"));
        // Issue #2047: on block-max MaxScore, a constant-score prefix and a
        // term both bound every document's score, which ties the floor once
        // a segment's top k is full: the other segment's ties still rank
        // first by their lower ids.
        let prefix_or_term: Box<dyn Query> = Box::new(
            BooleanQueryBuilder::new()
                .should(Box::new(PrefixQuery::new("body", "be")))
                .should(Box::new(TermQuery::new("body", "gamma")))
                .build(),
        );
        assert!(is_maxscore_eligible(prefix_or_term.as_ref()).is_some());
        let cases: [(&str, &crate::lexical::store::LexicalStore, &dyn Query); 4] = [
            ("interleaved should", &interleaved, should.as_ref()),
            ("interleaved term", &interleaved, alpha.as_ref()),
            ("ties", &ties, beta.as_ref()),
            ("ties, prefix or term", &ties, prefix_or_term.as_ref()),
        ];
        for (label, store, query) in cases {
            for k in [1usize, 3, 10] {
                let label = format!("{label}, k {k}");
                on_one_thread(|| {
                    assert_fanout_top_k_is_exact(store, query, k, &format!("{label}, one thread"))
                });
                assert_fanout_top_k_is_exact(store, query, k, &label);
            }
        }
    }

    /// A store of one segment: "big dog" (doc 0), "large dog" (doc 1),
    /// "big cat" (doc 2), "large cat" (doc 3), and fillers.
    fn weighted_synonym_store() -> crate::lexical::store::LexicalStore {
        use crate::Document;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        let doc = |text: &str| Document::builder().add_text("body", text).build();
        for (id, text) in ["big dog", "large dog", "big cat", "large cat"]
            .iter()
            .enumerate()
        {
            store.upsert_document(id as u64, doc(text)).unwrap();
        }
        for id in 4..12u64 {
            store.upsert_document(id, doc("filler filler")).unwrap();
        }
        store.commit().unwrap();
        store
    }

    /// `large` at weight 0.5 next to `big` at 1.
    fn weighted_big_large() -> Box<dyn Query> {
        use crate::lexical::query::synonym::SynonymQuery;
        Box::new(SynonymQuery::weighted(
            "body",
            vec![("big", 1.0), ("large", 0.5)],
        ))
    }

    /// Issue #1704: a top-level weighted synonym scores a document holding
    /// its lighter alternative as BM25 scores half an occurrence, through
    /// the searcher's regular loop.
    #[test]
    fn a_top_level_weighted_synonym_scores_the_weighted_frequency() {
        let store = weighted_synonym_store();
        let hits = store
            .search(LexicalSearchRequest::new(weighted_big_large()).limit(20))
            .unwrap()
            .hits;
        let score_of = |doc_id: u64| {
            hits.iter()
                .find(|h| h.doc_id == doc_id)
                .unwrap_or_else(|| panic!("doc {doc_id} must match: {hits:?}"))
                .score
        };
        // The four documents are as long as the fillers, so they share a
        // length norm of 1, and BM25's tf is f (k1 + 1) / (f + k1).
        let (k1, f) = (1.2_f32, 0.5_f32);
        let expected_ratio = (f * (k1 + 1.0) / (f + k1)) / 1.0;
        let ratio = score_of(1) / score_of(0);
        assert!(
            (ratio - expected_ratio).abs() < 1e-4,
            "large / big = {ratio}, expected {expected_ratio}"
        );
    }

    /// Issue #1704: under a `BooleanQuery`, a weighted synonym scores the
    /// same through block-max MaxScore (`TopDocsCollector`) as through the
    /// regular loop (`NonBmwTopDocs`), and in both a document holding the
    /// lighter alternative scores below one holding the original.
    #[test]
    fn a_weighted_synonym_in_a_boolean_query_scores_the_same_with_and_without_maxscore() {
        let store = weighted_synonym_store();
        let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
        let query = || -> Box<dyn Query> {
            let mut query = BooleanQuery::new();
            query.add_should(weighted_big_large());
            query.add_should(Box::new(TermQuery::new("body", "dog")));
            Box::new(query)
        };
        let sorted = |mut hits: Vec<crate::lexical::query::SearchHit>| {
            hits.sort_by_key(|hit| hit.doc_id);
            hits.into_iter()
                .map(|hit| (hit.doc_id, hit.score))
                .collect::<Vec<_>>()
        };
        let maxscore = sorted(
            searcher
                .search_with_collector(query(), TopDocsCollector::new(100))
                .unwrap()
                .results(),
        );
        let regular = sorted(
            searcher
                .search_with_collector(query(), NonBmwTopDocs(TopDocsCollector::new(100)))
                .unwrap()
                .results(),
        );
        for (label, scores) in [("maxscore", &maxscore), ("regular", &regular)] {
            let score_of = |doc_id: u64| {
                scores
                    .iter()
                    .find(|&&(d, _)| d == doc_id)
                    .unwrap_or_else(|| panic!("{label}: doc {doc_id} must match: {scores:?}"))
                    .1
            };
            assert!(
                score_of(1) < score_of(0),
                "{label}: large dog < big dog: {scores:?}"
            );
            assert!(
                score_of(3) < score_of(2),
                "{label}: large cat < big cat: {scores:?}"
            );
        }
        // To the bit (Issue #2024).
        let bits = |scores: &[(u64, f32)]| -> Vec<(u64, u32)> {
            scores
                .iter()
                .map(|&(doc, score)| (doc, score.to_bits()))
                .collect()
        };
        assert_eq!(bits(&maxscore), bits(&regular));
    }

    /// Issue #1257: a `SynonymQuery`'s blended `doc_freq` must come from
    /// the whole index, not from whichever alternatives a segment happens
    /// to hold — otherwise identical content scores differently depending
    /// on which segment it landed in. Segment 1 holds "large" nowhere at
    /// all; segment 2 has "large" far more often than "big". A per-segment
    /// local blend of `max(df(big), df(large))` would therefore be small
    /// in segment 1 (only "big" is visible there) and large in segment 2
    /// (dominated by "large"), giving the two identical documents
    /// different idf — exactly what freezing the blend in `rewrite`
    /// (against the top-level reader, before the fanout) prevents.
    #[test]
    fn synonym_query_scores_identical_docs_the_same_across_segments() {
        use crate::Document;
        use crate::lexical::query::synonym::SynonymQuery;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();

        // Segment 1: one doc with "big" (doc 0, the comparison target),
        // nine with neither alternative. "large" never appears here.
        let doc = |text: &str| Document::builder().add_text("body", text).build();
        store.upsert_document(0, doc("big filler")).unwrap();
        for id in 1..10u64 {
            store.upsert_document(id, doc("filler filler")).unwrap();
        }
        store.commit().unwrap();

        // Segment 2: one doc with "big" (doc 10, identical content to doc
        // 0), nine with "large" -- df(large) = 9 far exceeds df(big) = 1
        // in this segment alone.
        store.upsert_document(10, doc("big filler")).unwrap();
        for id in 11..20u64 {
            store.upsert_document(id, doc("large filler")).unwrap();
        }
        store.commit().unwrap();

        let query: Box<dyn Query> = Box::new(SynonymQuery::new(
            "body",
            vec!["big".to_string(), "large".to_string()],
        ));
        // `TopDocsCollector` is bmw_capable and segment_count == 2, so
        // this dispatches through `search_per_segment_fanout`, which
        // re-enters `rewrite` per segment (searcher.rs:751) after the
        // top-level call already froze the blended stats.
        let hits = store
            .search(LexicalSearchRequest::new(query).limit(20))
            .unwrap()
            .hits;

        let score_of = |doc_id: u64| {
            hits.iter()
                .find(|h| h.doc_id == doc_id)
                .unwrap_or_else(|| panic!("doc {doc_id} must match"))
                .score
        };
        let (score0, score10) = (score_of(0), score_of(10));
        assert!(
            (score0 - score10).abs() < 1e-4,
            "identical content in different segments must score the same: \
             doc 0 = {score0}, doc 10 = {score10}"
        );
    }

    /// Issue #1314: the same guarantee as the test above, but through
    /// `search_field_sorted_fanout`, which skipped the top-level rewrite
    /// entirely (it called `search_with_collector_deadline` per segment
    /// against a `PerSegmentReaderView`, never against `self.reader`).
    /// Field sort does not rank by score, so the stats mismatch does not
    /// reorder hits -- it only shows up through `score`, and in
    /// production through `min_score` admitting one of two identical
    /// documents but not the other.
    #[test]
    fn synonym_query_scores_identical_docs_the_same_when_field_sorted() {
        use crate::Document;
        use crate::lexical::query::synonym::SynonymQuery;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();

        let doc = |text: &str, popularity: i64| {
            Document::builder()
                .add_text("body", text)
                .add_integer("popularity", popularity)
                .build()
        };

        // Same corpus shape as the score-sorted test above, plus a
        // `popularity` field so field sort has something to order by.
        store.upsert_document(0, doc("big filler", 100)).unwrap();
        for id in 1..10u64 {
            store.upsert_document(id, doc("filler filler", 0)).unwrap();
        }
        store.commit().unwrap();

        store.upsert_document(10, doc("big filler", 50)).unwrap();
        for id in 11..20u64 {
            store.upsert_document(id, doc("large filler", 0)).unwrap();
        }
        store.commit().unwrap();

        let query: Box<dyn Query> = Box::new(SynonymQuery::new(
            "body",
            vec!["big".to_string(), "large".to_string()],
        ));
        // `segment_count() == 2` and the request sorts by field, so this
        // routes through `search_field_sorted_fanout`, not
        // `search_per_segment_fanout`.
        let hits = store
            .search(
                LexicalSearchRequest::new(query.clone_box())
                    .limit(20)
                    .sort_by_field_desc("popularity"),
            )
            .unwrap()
            .hits;

        let score_of = |doc_id: u64| {
            hits.iter()
                .find(|h| h.doc_id == doc_id)
                .unwrap_or_else(|| panic!("doc {doc_id} must match"))
                .score
        };
        let (score0, score10) = (score_of(0), score_of(10));
        assert!(
            (score0 - score10).abs() < 1e-4,
            "identical content in different segments must score the same \
             under field sort too: doc 0 = {score0}, doc 10 = {score10}"
        );

        // A `min_score` just above that shared score must exclude both
        // identical documents together. Before the fix, doc 0's
        // locally-inflated score (segment 1 blends df(big)=1 alone,
        // since "large" is absent there) cleared this bar while doc
        // 10's correctly-blended score did not -- admitting one but not
        // its identical twin.
        let threshold = score0.max(score10) + 0.5;
        let admitted: Vec<u64> = store
            .search(
                LexicalSearchRequest::new(query)
                    .limit(20)
                    .min_score(threshold)
                    .sort_by_field_desc("popularity"),
            )
            .unwrap()
            .hits
            .iter()
            .map(|h| h.doc_id)
            .collect();
        assert!(
            !admitted.contains(&0) && !admitted.contains(&10),
            "doc 0 and doc 10 must be admitted or excluded together, got {admitted:?}"
        );
    }

    /// Issue #1314 (comment): `MultiFieldQuery::CombinedFields` freezes
    /// its blended document frequency in `rewrite` exactly like
    /// `SynonymQuery` freezes its stats (`advanced_query.rs:719-738`),
    /// so it is vulnerable to the same field-sorted-fanout bug. Segment
    /// 1 holds "apple" in `title` only (doc 0); segment 2 holds an
    /// identical doc 10 plus nine fillers with "apple" in `body` alone,
    /// so `body`'s locally-visible document frequency there (9) dwarfs
    /// `title`'s (1) -- the same asymmetry as the `SynonymQuery` test
    /// above, with `title`/`body` standing in for `big`/`large`. Every
    /// document holds both fields at the same length (two words each,
    /// following `combined_fields_scores_identical_documents_alike_across_segments`
    /// in `advanced_query.rs`), so average field length cannot differ
    /// per segment and confound the document-frequency effect under test.
    #[test]
    fn combined_fields_scores_identical_docs_the_same_when_field_sorted() {
        use crate::Document;
        use crate::lexical::query::advanced_query::{MultiFieldQuery, MultiFieldQueryType};
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();

        let title_apple = |popularity: i64| {
            Document::builder()
                .add_text("title", "apple fig")
                .add_text("body", "kiwi plum")
                .add_integer("popularity", popularity)
                .build()
        };
        let body_apple = |popularity: i64| {
            Document::builder()
                .add_text("title", "pear fig")
                .add_text("body", "apple plum")
                .add_integer("popularity", popularity)
                .build()
        };
        let neither = |popularity: i64| {
            Document::builder()
                .add_text("title", "pear fig")
                .add_text("body", "kiwi plum")
                .add_integer("popularity", popularity)
                .build()
        };

        // Segment 1: doc 0 matches via `title` alone; nine fillers match
        // neither field, so `body`'s document frequency is 0 here.
        store.upsert_document(0, title_apple(100)).unwrap();
        for id in 1..10u64 {
            store.upsert_document(id, neither(0)).unwrap();
        }
        store.commit().unwrap();

        // Segment 2: doc 10, identical content to doc 0, plus nine
        // fillers matching via `body` alone -- `body`'s local document
        // frequency (9) dwarfs `title`'s (1) here.
        store.upsert_document(10, title_apple(50)).unwrap();
        for id in 11..20u64 {
            store.upsert_document(id, body_apple(0)).unwrap();
        }
        store.commit().unwrap();

        let query: Box<dyn Query> = Box::new(
            MultiFieldQuery::new("apple".to_string())
                .query_type(MultiFieldQueryType::CombinedFields)
                .add_field("title".to_string(), 1.0)
                .add_field("body".to_string(), 1.0),
        );
        let hits = store
            .search(
                LexicalSearchRequest::new(query.clone_box())
                    .limit(20)
                    .sort_by_field_desc("popularity"),
            )
            .unwrap()
            .hits;

        let score_of = |doc_id: u64| {
            hits.iter()
                .find(|h| h.doc_id == doc_id)
                .unwrap_or_else(|| panic!("doc {doc_id} must match"))
                .score
        };
        let (score0, score10) = (score_of(0), score_of(10));
        assert!(
            (score0 - score10).abs() < 1e-4,
            "identical content in different segments must score the same \
             under field sort too: doc 0 = {score0}, doc 10 = {score10}"
        );

        let threshold = score0.max(score10) + 0.5;
        let admitted: Vec<u64> = store
            .search(
                LexicalSearchRequest::new(query)
                    .limit(20)
                    .min_score(threshold)
                    .sort_by_field_desc("popularity"),
            )
            .unwrap()
            .hits
            .iter()
            .map(|h| h.doc_id)
            .collect();
        assert!(
            !admitted.contains(&0) && !admitted.contains(&10),
            "doc 0 and doc 10 must be admitted or excluded together, got {admitted:?}"
        );
    }

    /// #1120 fixture: two segments with deliberately divergent local
    /// `avg_field_length` (2.0 vs 100.0), so the cross-segment weighted
    /// average (~83.67) exceeds segment A's own local average. Targets
    /// the corrected danger direction: a cross-segment aggregate *larger*
    /// than a matching segment's local average, not smaller.
    ///
    /// `term_in_segment_b` additionally plants a "rare" occurrence in
    /// segment B, producing `matched_count == 2` in
    /// `InvertedIndexReader::term_info` -- exercising the case where the
    /// `matched_count > 1` `block_max` fallback (`reader.rs:2027-2031`)
    /// alone would *not* have restored soundness, since `max_score_factor`
    /// still survives via `max()`.
    fn build_divergent_avg_store(term_in_segment_b: bool) -> crate::lexical::store::LexicalStore {
        use crate::Document;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();

        // Segment A: 12 docs, local avg_field_length = 2.0. "rare" occurs
        // in every doc (tf=1 in 11 of them, tf=2 in doc 11).
        for id in 0..=10u64 {
            let doc = Document::builder().add_text("body", "rare pad").build();
            store.upsert_document(id, doc).unwrap();
        }
        store
            .upsert_document(
                11,
                Document::builder().add_text("body", "rare rare").build(),
            )
            .unwrap();
        store.commit().unwrap();

        // Segment B: 60 docs, local avg_field_length = 100.0 (no "rare"
        // unless `term_in_segment_b`, kept at exactly length 100 either
        // way so the segment's own average is unaffected).
        for id in 12..=71u64 {
            let body = if term_in_segment_b && id == 12 {
                format!("rare {}", "filler ".repeat(99))
            } else {
                "filler ".repeat(100)
            };
            let doc = Document::builder().add_text("body", body).build();
            store.upsert_document(id, doc).unwrap();
        }
        store.commit().unwrap();

        store
    }

    /// #1120: the BM25 score bound (`TermInfo::max_score_factor`/
    /// `block_max`, precomputed per-segment against that segment's own
    /// `avg_field_length`) must remain a true upper bound against the
    /// cross-segment `BM25Scorer` `TermQuery::scorer` actually builds
    /// (`term.rs:71-104`), even when the cross-segment aggregate average
    /// diverges sharply from a matching segment's local average.
    ///
    /// Mirrors `reader.rs`'s
    /// `block_max_bound_is_never_violated_after_norms_quantisation`: build
    /// the scorer exactly as `TermQuery::scorer` does, then check every
    /// matched document's real score against both the term-level and
    /// per-block bounds.
    #[test]
    fn cross_segment_bm25_bound_holds_with_divergent_segment_avgs() {
        use crate::lexical::query::scorer::{BM25Scorer, Scorer};

        for term_in_segment_b in [false, true] {
            let store = build_divergent_avg_store(term_in_segment_b);
            let reader = store.reader_for_tests().unwrap();
            let inverted = reader
                .as_any()
                .downcast_ref::<InvertedIndexReader>()
                .unwrap();
            assert_eq!(
                inverted.segment_count(),
                2,
                "fixture must produce exactly two segments"
            );

            let term_info = reader.term_info("body", "rare").unwrap().unwrap();
            let field_stats = reader.field_stats("body").unwrap().unwrap();
            assert!(
                field_stats.avg_length > 80.0 && field_stats.avg_length < 84.0,
                "fixture's global avg_length should be ~83.67, got {}",
                field_stats.avg_length
            );

            let scorer = BM25Scorer::with_block_max(
                term_info.doc_freq,
                term_info.total_freq,
                field_stats.doc_count,
                field_stats.avg_length,
                reader.doc_count(),
                1.0,
                term_info.max_score_factor,
                Arc::from(term_info.block_max.into_boxed_slice()),
            );

            // Every document containing "rare": docs 0..=10 (tf=1, len 2),
            // doc 11 (tf=2, len 2), and doc 12 (tf=1, len 100) when planted.
            let mut docs: Vec<(u64, f32, f32)> = (0..=10u64).map(|id| (id, 1.0, 2.0)).collect();
            docs.push((11, 2.0, 2.0));
            if term_in_segment_b {
                docs.push((12, 1.0, 100.0));
            }

            for (doc_id, tf, field_length) in docs {
                let score = scorer.score(doc_id, tf, Some(field_length)).unwrap();
                assert!(
                    score <= scorer.max_score() + 1e-4,
                    "term_in_segment_b={term_in_segment_b}, doc {doc_id}: score {score} \
                     exceeds the term-level bound {}",
                    scorer.max_score()
                );
                assert!(
                    score <= scorer.block_max_score_at(doc_id) + 1e-4,
                    "term_in_segment_b={term_in_segment_b}, doc {doc_id}: score {score} \
                     exceeds the block-max bound {}",
                    scorer.block_max_score_at(doc_id)
                );
            }
        }
    }

    /// #1120 end-to-end: a collector that reaches the cross-segment
    /// matcher-driven path (bypassing the per-segment fanout, e.g. via
    /// `NonBmwTopDocs`) must not lose a real top-1 document to the score
    /// bound this issue fixes. Before the fix, doc 11 (the true top scorer
    /// -- tf=2 among length-2 docs) was pruned because the stale bound
    /// (anchored to segment A's local avg=2.0) fell below doc 11's real
    /// score once the scorer used the larger cross-segment average.
    #[test]
    fn cross_segment_topk_is_not_pruned_by_stale_score_bound() {
        use crate::lexical::query::SearchHit;

        let store = build_divergent_avg_store(false);
        let reader = store.reader_for_tests().unwrap();

        // Ground truth: a heap large enough that it never fills, so
        // `min_competitive` stays `NEG_INFINITY` and no pruning occurs
        // (same technique as `a_should_only_or_returns_the_regular_paths_top_k`).
        let ground_truth: Vec<SearchHit> = {
            let searcher = InvertedIndexSearcher::from_arc(reader.clone());
            let collector = NonBmwTopDocs(TopDocsCollector::new(usize::MAX));
            searcher
                .search_with_collector(Box::new(TermQuery::new("body", "rare")), collector)
                .unwrap()
                .0
                .results()
        };

        // The path under test: a real top-1 request through the same
        // non-fanout collector.
        let top1: Vec<SearchHit> = {
            let searcher = InvertedIndexSearcher::from_arc(reader);
            let collector = NonBmwTopDocs(TopDocsCollector::new(1));
            searcher
                .search_with_collector(Box::new(TermQuery::new("body", "rare")), collector)
                .unwrap()
                .0
                .results()
        };

        let mut sorted_truth = ground_truth.clone();
        sorted_truth.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.doc_id.cmp(&b.doc_id)));

        assert_eq!(top1.len(), 1, "top-1 request must return exactly one hit");
        assert_eq!(
            top1[0].doc_id,
            sorted_truth[0].doc_id,
            "top-1 must match the unpruned ground truth's top document \
             (ground truth top-5: {:?})",
            sorted_truth[..5.min(sorted_truth.len())]
                .iter()
                .map(|h| (h.doc_id, h.score))
                .collect::<Vec<_>>()
        );
    }

    /// PR-F follow-up #476 Phase 1: the per-segment fanout must
    /// fall through to the legacy path when the store has only one
    /// segment (block-max MaxScore on the whole reader is already optimal).
    #[test]
    fn per_segment_fanout_falls_back_when_single_segment() {
        use crate::lexical::query::boolean::BooleanQueryBuilder;

        let store = build_skewed_store_with_segments(1);
        let query: Box<dyn Query> = Box::new(
            BooleanQueryBuilder::new()
                .should(Box::new(TermQuery::new("body", "alpha")))
                .should(Box::new(TermQuery::new("body", "beta")))
                .build(),
        );
        // The fact that this returns at all (without panicking on the
        // `expect("requires InvertedIndexReader")` in fanout) is the
        // proof: the dispatch saw `segment_count() == 1` and skipped
        // the fanout branch.
        let hits = store
            .search(LexicalSearchRequest::new(query).limit(10))
            .unwrap()
            .hits;
        assert!(!hits.is_empty(), "single-seg query should return hits");
    }

    /// Issue #2025: the views made for a query answer every term's
    /// statistics, listed by the query or not, held by the segment or not,
    /// as the views that look each term up in the reader do, so the scores
    /// do not change.
    #[test]
    fn views_for_a_query_answer_term_statistics_as_the_reader_does() {
        use crate::lexical::query::boolean::BooleanQueryBuilder;

        let store = build_interleaved_store(4);
        let reader = store.reader_for_tests().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        assert_eq!(inverted.segment_count(), 4);
        let query = BooleanQueryBuilder::new()
            .should(Box::new(TermQuery::new("body", "alpha")))
            .should(Box::new(TermQuery::new("body", "beta")))
            .must_not(Box::new(TermQuery::new("body", "absent")))
            .build();
        let looked_up = SegmentViews::new(&reader);
        let listed = SegmentViews::for_query(&reader, &query).unwrap();
        let mut compared = 0;
        for (position, segment) in inverted.segment_readers().iter().enumerate() {
            for term in ["alpha", "beta", "absent", "gamma", "filler"] {
                let expected = looked_up
                    .view(position, segment)
                    .term_info("body", term)
                    .unwrap();
                let actual = listed
                    .view(position, segment)
                    .term_info("body", term)
                    .unwrap();
                assert_eq!(
                    format!("{actual:?}"),
                    format!("{expected:?}"),
                    "body:{term}"
                );
                compared += usize::from(expected.is_some());
            }
        }
        // Every segment holds alpha, beta, gamma and filler.
        assert_eq!(compared, 16);
    }

    /// Issue #2025: a fanned-out search, in score order or field order, or
    /// count, looks each of its query's terms up in the whole index's term
    /// cache once, whatever the number of segments, instead of every
    /// segment looking them up against the cache's one lock.
    #[test]
    fn a_fanned_out_search_looks_each_term_up_in_the_index_once() {
        use crate::lexical::query::boolean::BooleanQueryBuilder;

        let queries: Vec<(&str, usize, Box<dyn Query>)> = vec![
            (
                "and",
                2,
                Box::new(
                    BooleanQueryBuilder::new()
                        .must(Box::new(TermQuery::new("body", "alpha")))
                        .must(Box::new(TermQuery::new("body", "beta")))
                        .build(),
                ),
            ),
            (
                "or",
                3,
                Box::new(
                    BooleanQueryBuilder::new()
                        .should(Box::new(TermQuery::new("body", "alpha")))
                        .should(Box::new(TermQuery::new("body", "beta")))
                        .should(Box::new(TermQuery::new("body", "gamma")))
                        .build(),
                ),
            ),
            (
                "nested, a term twice",
                3,
                Box::new(
                    BooleanQueryBuilder::new()
                        .must(Box::new(TermQuery::new("body", "alpha")))
                        .should(Box::new(
                            BooleanQueryBuilder::new()
                                .should(Box::new(TermQuery::new("body", "beta")))
                                .should(Box::new(TermQuery::new("body", "alpha")))
                                .build(),
                        ))
                        .must_not(Box::new(TermQuery::new("body", "gamma")))
                        .build(),
                ),
            ),
        ];
        let mut wrong = Vec::new();
        for segments in [2, 8] {
            let store = build_interleaved_store(segments);
            let reader = store.reader_for_tests().unwrap();
            let inverted = reader
                .as_any()
                .downcast_ref::<InvertedIndexReader>()
                .unwrap();
            assert_eq!(inverted.segment_count(), segments as usize);
            let searcher = InvertedIndexSearcher::from_arc(Arc::clone(&reader));
            let lookups = || {
                let stats = inverted.cache_stats();
                stats.hits + stats.misses
            };
            for (name, distinct_terms, query) in &queries {
                for entry in ["score order", "field order", "count"] {
                    let before = lookups();
                    let request = LexicalSearchRequest::new(query.clone_box()).limit(10);
                    let found = match entry {
                        "score order" => searcher.search(request).unwrap().hits.len() as u64,
                        "field order" => searcher
                            .search(request.sort_by_field_asc("body"))
                            .unwrap()
                            .hits
                            .len() as u64,
                        _ => searcher.count(request).unwrap(),
                    };
                    assert!(found > 0, "{name}, {entry}: nothing found");
                    // The search's own `is_empty` check, on the whole reader
                    // before the fanout, looks the first clause's term up
                    // once more.
                    let looked_up = lookups() - before;
                    if looked_up != distinct_terms + 1 {
                        wrong.push(format!(
                            "{name}, {entry}, {segments} segments: {looked_up} lookups \
                             for {distinct_terms} terms"
                        ));
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// #944 Phase B: the pruning predicate must keep a segment whenever
    /// pruning is not provably safe, and only drop one that cannot beat
    /// the current K-th best.
    #[test]
    fn segment_can_contribute_prunes_only_provably_worse_segments() {
        let full = |min: f64, max: f64| {
            Some(SegmentSortRange {
                min,
                max,
                covers_every_doc: true,
            })
        };
        let partial = |min: f64, max: f64| {
            Some(SegmentSortRange {
                min,
                max,
                covers_every_doc: false,
            })
        };

        // No floor yet (fewer than K collected) — never prune.
        assert!(segment_can_contribute(full(0.0, 1.0), None, false));
        assert!(segment_can_contribute(full(0.0, 1.0), None, true));
        // Unknown range (no BKD, unsupported type) — never prune.
        assert!(segment_can_contribute(None, Some(10.0), false));
        assert!(segment_can_contribute(None, Some(10.0), true));

        // Descending: keep when the maximum can still reach the floor.
        assert!(segment_can_contribute(full(0.0, 20.0), Some(10.0), false));
        assert!(
            segment_can_contribute(full(0.0, 10.0), Some(10.0), false),
            "a tie must be kept — the doc-id tie-break can still win"
        );
        assert!(
            !segment_can_contribute(full(0.0, 9.0), Some(10.0), false),
            "a maximum strictly below the floor cannot contribute"
        );

        // Ascending: keep when the minimum can still reach the floor.
        assert!(segment_can_contribute(full(5.0, 20.0), Some(10.0), true));
        assert!(
            segment_can_contribute(full(10.0, 20.0), Some(10.0), true),
            "a tie must be kept"
        );
        assert!(
            !segment_can_contribute(full(11.0, 20.0), Some(10.0), true),
            "a minimum strictly above the floor cannot contribute"
        );

        // A document that the range does not cover may hold an array, which
        // sorts after every number: first descending, last ascending.
        assert!(
            segment_can_contribute(partial(0.0, 9.0), Some(10.0), false),
            "a segment that may hold an array can outrank every number descending"
        );
        assert!(
            !segment_can_contribute(partial(11.0, 20.0), Some(10.0), true),
            "an array is worse than every number ascending, so it does not save the segment"
        );
    }

    /// #944 Phase B: the two-wave split serializes the lead segment, so
    /// it must only be taken when the ranges could actually prune
    /// something. Uniformly-ranged segments — the shape of any sort
    /// field uncorrelated with commit boundaries — must report "no
    /// pruning possible" so the caller keeps the fully parallel fan-out.
    #[test]
    fn pruning_is_possible_only_when_ranges_permit_it() {
        let full = |min: f64, max: f64| {
            Some(SegmentSortRange {
                min,
                max,
                covers_every_doc: true,
            })
        };
        let partial = |min: f64, max: f64| {
            Some(SegmentSortRange {
                min,
                max,
                covers_every_doc: false,
            })
        };

        // Every segment spans the same range: whatever floor the lead
        // produces, no other segment is provably worse.
        let uniform = vec![full(0.0, 100.0), full(0.0, 100.0), full(0.0, 100.0)];
        assert!(
            !pruning_is_possible(&uniform, 0, true),
            "uniform ranges can never prune ascending"
        );
        assert!(
            !pruning_is_possible(&uniform, 0, false),
            "uniform ranges can never prune descending"
        );

        // Disjoint ranges: the lead's extreme already excludes the rest.
        let disjoint = vec![full(0.0, 9.0), full(10.0, 19.0), full(20.0, 29.0)];
        assert!(
            pruning_is_possible(&disjoint, 2, false),
            "descending, the newest segment's minimum excludes the older ones"
        );
        assert!(
            pruning_is_possible(&disjoint, 0, true),
            "ascending, the oldest segment's maximum excludes the newer ones"
        );

        // Partial overlap still permits pruning: should the lead fill
        // its top-K entirely at its own extreme, the floor reaches that
        // extreme and excludes the lower-ranged segment.
        let overlapping = vec![full(0.0, 30.0), full(10.0, 40.0)];
        assert!(pruning_is_possible(&overlapping, 1, false));
        assert!(pruning_is_possible(&overlapping, 0, true));

        // Sharing the lead's extreme, however, is decisive: no floor the
        // lead can produce ever excludes such a segment.
        assert!(!pruning_is_possible(
            &[full(0.0, 40.0), full(10.0, 40.0)],
            1,
            false
        ));
        assert!(!pruning_is_possible(
            &[full(0.0, 30.0), full(0.0, 40.0)],
            0,
            true
        ));

        // An unknown lead range yields no floor at all.
        let unknown_lead = vec![None, full(10.0, 19.0)];
        assert!(!pruning_is_possible(&unknown_lead, 0, false));
        // An unknown range elsewhere is simply never prunable.
        let unknown_other = vec![full(20.0, 29.0), None];
        assert!(!pruning_is_possible(&unknown_other, 0, false));

        // Descending, a segment that may hold an array is kept even though
        // its range lies entirely below the lead's.
        let uncovered = vec![full(20.0, 29.0), partial(0.0, 9.0)];
        assert!(!pruning_is_possible(&uncovered, 0, false));
        assert!(
            pruning_is_possible(&uncovered, 1, true),
            "ascending, an array is worst, so the range still bounds the segment"
        );
        // A lead that does not cover its documents gives a floor all the same.
        let uncovered_lead = vec![partial(20.0, 29.0), full(0.0, 9.0)];
        assert!(pruning_is_possible(&uncovered_lead, 0, false));

        // A lone segment has nothing to prune.
        assert!(!pruning_is_possible(&[full(0.0, 9.0)], 0, false));
    }

    /// #944 Phase B: on a real multi-segment index whose commits carry
    /// disjoint value ranges, the ranges read from the BKD headers must
    /// actually be disjoint and the predicate must prune the older
    /// segments against the newest one's floor. The end-to-end tests
    /// only prove results are unchanged — which they would be with
    /// pruning disabled too — so this pins that pruning really fires.
    #[test]
    fn disjoint_segments_are_pruned_against_the_lead_floor() {
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::inverted::{InvertedIndex, InvertedIndexConfig};

        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage, InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        // Three commits, values strictly increasing: [0..4), [10..14), [20..24).
        for group in 0..3u64 {
            for offset in 0..4u64 {
                writer
                    .add_document(
                        crate::Document::builder()
                            .add_integer("popularity", (group * 10 + offset) as i64)
                            .build(),
                    )
                    .unwrap();
            }
            writer.commit().unwrap();
        }
        let reader = index.reader().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        let segments = inverted.segment_readers().to_vec();
        assert_eq!(segments.len(), 3);

        let ranges: Vec<Option<SegmentSortRange>> = segments
            .iter()
            .map(|seg| segment_sort_range(seg, "popularity"))
            .collect();
        for (i, r) in ranges.iter().enumerate() {
            let r = r.unwrap_or_else(|| panic!("segment {i} must expose a range"));
            assert_eq!(r.min, (i as f64) * 10.0);
            assert_eq!(r.max, (i as f64) * 10.0 + 3.0);
            assert!(r.covers_every_doc, "every doc carries the field");
        }

        // Descending: the newest segment leads and its lowest value (20)
        // becomes the floor once it fills a top-4.
        let lead = best_segment_index(&ranges, false).unwrap();
        assert_eq!(lead, 2, "the highest-valued segment must lead");
        assert!(
            pruning_is_possible(&ranges, lead, false),
            "disjoint commits must opt into the two-wave split"
        );
        let floor = Some(20.0);
        assert!(
            !segment_can_contribute(ranges[0], floor, false)
                && !segment_can_contribute(ranges[1], floor, false),
            "older segments must be pruned against the lead floor"
        );

        // Ascending mirrors it: the oldest leads, its highest value (3)
        // is the floor, and the newer segments are pruned.
        let lead_asc = best_segment_index(&ranges, true).unwrap();
        assert_eq!(lead_asc, 0);
        let floor_asc = Some(3.0);
        assert!(
            !segment_can_contribute(ranges[1], floor_asc, true)
                && !segment_can_contribute(ranges[2], floor_asc, true),
            "newer segments must be pruned ascending"
        );
    }

    /// #944 Phase B: the mirror case — commits whose sort values all
    /// span the same range. Reading the real BKD headers must show the
    /// ranges overlapping, so the search keeps the fully parallel
    /// fan-out instead of paying for a serialized lead wave that could
    /// never prune anything.
    #[test]
    fn uniform_segments_keep_the_parallel_fanout() {
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::inverted::{InvertedIndex, InvertedIndexConfig};

        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage, InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        // Three commits, each spanning the identical range [0, 30].
        for _ in 0..3 {
            for offset in 0..4u64 {
                writer
                    .add_document(
                        crate::Document::builder()
                            .add_integer("popularity", (offset * 10) as i64)
                            .build(),
                    )
                    .unwrap();
            }
            writer.commit().unwrap();
        }
        let reader = index.reader().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        let segments = inverted.segment_readers().to_vec();
        assert_eq!(segments.len(), 3);

        let ranges: Vec<Option<SegmentSortRange>> = segments
            .iter()
            .map(|seg| segment_sort_range(seg, "popularity"))
            .collect();
        for (i, r) in ranges.iter().enumerate() {
            let r = r.unwrap_or_else(|| panic!("segment {i} must expose a range"));
            assert_eq!((r.min, r.max), (0.0, 30.0));
        }

        for ascending in [true, false] {
            let lead = best_segment_index(&ranges, ascending).unwrap();
            assert!(
                !pruning_is_possible(&ranges, lead, ascending),
                "overlapping ranges must not opt into the two-wave split"
            );
        }
    }

    /// #944 Phase B: sort keys convert to point space exactly as the
    /// writer indexed them; types that index no point are unprunable.
    #[test]
    fn sort_key_as_point_mirrors_the_writer() {
        use crate::lexical::core::field::FieldValue;

        assert_eq!(sort_key_as_point(&FieldValue::Int64(42)), Some(42.0));
        assert_eq!(sort_key_as_point(&FieldValue::Float64(1.5)), Some(1.5));
        let dt = chrono::DateTime::from_timestamp(1_600_000_000, 0).unwrap();
        assert_eq!(
            sort_key_as_point(&FieldValue::DateTime(dt)),
            Some(1_600_000_000.0)
        );

        assert_eq!(sort_key_as_point(&FieldValue::Text("x".into())), None);
        assert_eq!(sort_key_as_point(&FieldValue::Bool(true)), None);
        assert_eq!(sort_key_as_point(&FieldValue::Null), None);
    }

    /// #1127: the lead floor is read off the value the per-segment
    /// collector ranked its K-th hit by. Below a full top-K there is no
    /// floor; a K-th key with no point-space image (Null, Text) cannot
    /// bound anything either.
    #[test]
    fn lead_floor_needs_a_full_top_k_and_a_point_typed_worst() {
        use crate::lexical::core::field::FieldValue;
        use crate::lexical::query::collector::FieldHit;

        let hit = |doc_id: u64, value: FieldValue| FieldHit {
            doc_id,
            score: 0.0,
            value,
        };
        let full = vec![
            hit(1, FieldValue::Int64(23)),
            hit(2, FieldValue::Int64(22)),
            hit(3, FieldValue::Int64(20)),
        ];

        assert_eq!(
            lead_floor(&full, 3),
            Some(20.0),
            "the K-th (last, worst) hit is the floor"
        );
        assert_eq!(lead_floor(&full, 4), None, "fewer than K hits: no floor");
        assert_eq!(lead_floor(&full[..2], 3), None);
        assert_eq!(
            lead_floor(&[], 0),
            None,
            "limit 0 collects nothing to bound"
        );

        let null_worst = vec![hit(1, FieldValue::Int64(23)), hit(2, FieldValue::Null)];
        assert_eq!(
            lead_floor(&null_worst, 2),
            None,
            "Null has no point-space image"
        );
        let text_worst = vec![
            hit(1, FieldValue::Text("b".into())),
            hit(2, FieldValue::Text("a".into())),
        ];
        assert_eq!(lead_floor(&text_worst, 2), None);

        let dt = chrono::DateTime::from_timestamp(1_600_000_000, 0).unwrap();
        assert_eq!(
            lead_floor(&[hit(1, FieldValue::DateTime(dt))], 1),
            Some(1_600_000_000.0)
        );
    }

    /// #944 Phase A prerequisite: the per-segment view must forward
    /// DocValues access to its segment — with the trait defaults a
    /// per-segment `TopFieldCollector` would see every doc as `Null`.
    #[test]
    fn per_segment_view_forwards_doc_values() {
        use crate::lexical::core::field::FieldValue;
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::inverted::per_segment_view::PerSegmentReaderView;
        use crate::lexical::index::inverted::{InvertedIndex, InvertedIndexConfig};

        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage, InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        writer
            .add_document(
                crate::Document::builder()
                    .add_integer("popularity", 42)
                    .build(),
            )
            .unwrap();
        writer.commit().unwrap();
        let reader = index.reader().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        let seg = inverted.segment_readers()[0].clone();

        let view = PerSegmentReaderView::new(
            seg,
            0,
            inverted.doc_count(),
            inverted.max_doc(),
            std::sync::Arc::new(|_: &str, _: &str| Ok(None)),
            std::sync::Arc::new(|_: &dyn crate::lexical::query::Query, _| Ok(None)),
        );

        assert!(
            view.has_doc_values("popularity").unwrap(),
            "view must forward has_doc_values to its segment"
        );
        let value = view.get_doc_value("popularity", 0).unwrap();
        assert!(
            matches!(value, Some(FieldValue::Int64(42))),
            "view must forward get_doc_value to its segment; got {value:?}"
        );
    }

    /// PR-F follow-up #476 Phase 1: a non-`bmw_capable` collector
    /// (here: `CountCollector`) must skip both block-max MaxScore and
    /// the per-segment fanout, so a multi-segment search with it still
    /// hits the legacy aggregation path. (`count` itself no longer uses a
    /// collector without a threshold, Issue #1856.)
    #[test]
    fn per_segment_fanout_falls_back_for_count_collector() {
        use crate::lexical::query::boolean::BooleanQueryBuilder;

        let store = build_skewed_store_with_segments(4);
        let query: Box<dyn Query> = Box::new(
            BooleanQueryBuilder::new()
                .should(Box::new(TermQuery::new("body", "alpha")))
                .should(Box::new(TermQuery::new("body", "beta")))
                .build(),
        );
        let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
        let count = searcher
            .search_with_collector(query, CountCollector::new())
            .unwrap()
            .total_hits();
        assert!(count > 0, "count query on multi-seg corpus must hit");
    }

    // ----- Issue #578: query / filter result cache -----

    /// `matching_doc_ids` must return exactly the doc-id set that an unbounded
    /// `search` produces, for both a term filter and a boolean filter. The
    /// cache is score-independent, so only the *set* (not scores) is compared.
    #[test]
    fn matching_doc_ids_matches_search_hit_set() {
        use crate::lexical::query::boolean::BooleanQueryBuilder;
        use std::collections::BTreeSet;

        let store = build_skewed_store_with_segments(1);

        let cases: Vec<Box<dyn Query>> = vec![
            Box::new(TermQuery::new("body", "alpha")),
            Box::new(
                BooleanQueryBuilder::new()
                    .must(Box::new(TermQuery::new("body", "alpha")))
                    .should(Box::new(TermQuery::new("body", "beta")))
                    .build(),
            ),
        ];

        for query in cases {
            let bitmap = store.matching_doc_ids(query.clone_box()).unwrap();
            let cached_set: BTreeSet<u64> = bitmap.iter().collect();

            let search_set: BTreeSet<u64> = store
                .search(
                    LexicalSearchRequest::new(query.clone_box())
                        .limit(usize::MAX)
                        .load_documents(false),
                )
                .unwrap()
                .hits
                .into_iter()
                .map(|h| h.doc_id)
                .collect();

            assert_eq!(
                cached_set,
                search_set,
                "matching_doc_ids must equal the search hit set for {}",
                query.description()
            );
            assert!(!cached_set.is_empty(), "corpus should match the query");
        }
    }

    /// A repeated cacheable lookup against the same reader snapshot is served
    /// from the cache: it returns the very same `Arc` and bumps the hit
    /// counter.
    #[test]
    fn matching_doc_ids_cache_hit_returns_shared_arc() {
        let store = build_skewed_store_with_segments(1);
        let reader = store.reader_for_tests().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .expect("memory store yields an InvertedIndexReader");

        let query: Box<dyn Query> = Box::new(TermQuery::new("body", "alpha"));

        let first = inverted.matching_doc_ids(query.as_ref()).unwrap();
        let second = inverted.matching_doc_ids(query.as_ref()).unwrap();

        assert_eq!(first, second, "cache hit must return the same set");
        assert!(
            Arc::ptr_eq(&first, &second),
            "second lookup should be served from the cache (same Arc)"
        );

        let stats = inverted.query_cache_stats();
        assert_eq!(stats.misses, 1, "first lookup is a miss");
        assert_eq!(stats.hits, 1, "second lookup is a hit");
    }

    /// Deleted documents must not appear in a cached filter set (deletions are
    /// filtered at the posting-iterator level, before the matcher).
    #[test]
    fn matching_doc_ids_excludes_deleted_docs() {
        use crate::Document;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        for id in 0..10u64 {
            let doc = Document::builder().add_text("body", "shared term").build();
            store.upsert_document(id, doc).unwrap();
        }
        store.commit().unwrap();

        let query = || -> Box<dyn Query> { Box::new(TermQuery::new("body", "shared")) };
        let before = store.matching_doc_ids(query()).unwrap();
        assert_eq!(before.len(), 10);

        store.delete_document_by_internal_id(3).unwrap();
        store.commit().unwrap();

        let after = store.matching_doc_ids(query()).unwrap();
        assert_eq!(after.len(), 9, "deleted doc must be excluded");
        assert!(!after.contains(3), "doc 3 was deleted");
    }

    /// `commit` drops the cached searcher (and its reader's cache), so the next
    /// lookup recomputes against the new snapshot and sees freshly added docs.
    #[test]
    fn commit_invalidates_query_filter_cache() {
        use crate::Document;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        for id in 0..5u64 {
            let doc = Document::builder().add_text("body", "rust").build();
            store.upsert_document(id, doc).unwrap();
        }
        store.commit().unwrap();

        let query = || -> Box<dyn Query> { Box::new(TermQuery::new("body", "rust")) };
        let before = store.matching_doc_ids(query()).unwrap();
        assert_eq!(before.len(), 5);

        // Add a matching doc and commit; the cached searcher is invalidated.
        store
            .upsert_document(99, Document::builder().add_text("body", "rust").build())
            .unwrap();
        store.commit().unwrap();

        let after = store.matching_doc_ids(query()).unwrap();
        assert_eq!(
            after.len(),
            6,
            "post-commit lookup must see the new doc (cache invalidated)"
        );
        assert!(after.contains(99));
    }

    /// A query whose `cache_key` is `None` (here a MustNot-only boolean, R1)
    /// must never touch the cache: it recomputes each call (distinct `Arc`) and
    /// leaves the hit/miss counters untouched, while still returning a stable,
    /// correct set.
    #[test]
    fn uncacheable_query_bypasses_cache() {
        use crate::lexical::query::boolean::BooleanQueryBuilder;

        let store = build_skewed_store_with_segments(1);
        let reader = store.reader_for_tests().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();

        let make = || -> Box<dyn Query> {
            Box::new(
                BooleanQueryBuilder::new()
                    .must_not(Box::new(TermQuery::new("body", "alpha")))
                    .build(),
            )
        };
        assert!(
            make().cache_key().is_none(),
            "MustNot-only boolean must be uncacheable"
        );

        let first = inverted.matching_doc_ids(make().as_ref()).unwrap();
        let second = inverted.matching_doc_ids(make().as_ref()).unwrap();

        assert_eq!(
            first, second,
            "uncacheable query still returns a stable set"
        );
        assert!(
            !Arc::ptr_eq(&first, &second),
            "uncacheable query must recompute (a distinct Arc each call)"
        );
        let stats = inverted.query_cache_stats();
        assert_eq!(stats.hits, 0, "uncacheable query never hits the cache");
        assert_eq!(stats.misses, 0, "uncacheable query never probes the cache");
    }

    /// Many threads hammering the same cached filter must not deadlock or race
    /// on the cache `Mutex`, and every thread must observe the same set.
    #[test]
    fn concurrent_matching_doc_ids_is_consistent() {
        use std::collections::BTreeSet;
        use std::thread;

        let store = Arc::new(build_skewed_store_with_segments(1));
        // Prime the cached searcher so all threads share one reader + cache.
        let expected: BTreeSet<u64> = store
            .matching_doc_ids(Box::new(TermQuery::new("body", "alpha")))
            .unwrap()
            .iter()
            .collect();
        assert!(!expected.is_empty());

        let mut handles = Vec::new();
        for _ in 0..8 {
            let store = Arc::clone(&store);
            let expected = expected.clone();
            handles.push(thread::spawn(move || {
                for _ in 0..50 {
                    let set: BTreeSet<u64> = store
                        .matching_doc_ids(Box::new(TermQuery::new("body", "alpha")))
                        .unwrap()
                        .iter()
                        .collect();
                    assert_eq!(set, expected, "every thread sees the same cached set");
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
    }

    // ----- Issue #764: Occur::Filter clause reuses the filter cache -----

    /// A repeated `must(...).filter(...)` search must serve the `Occur::Filter`
    /// clause from `QueryFilterCache` (single-segment / non-fanout path).
    #[test]
    fn filter_clause_reuses_cache_single_segment() {
        use crate::lexical::query::boolean::BooleanQueryBuilder;

        let store = build_skewed_store_with_segments(1);
        let reader = store.reader_for_tests().unwrap();
        let searcher = InvertedIndexSearcher::from_arc(reader.clone());

        let make = || -> Box<dyn Query> {
            Box::new(
                BooleanQueryBuilder::new()
                    .must(Box::new(TermQuery::new("body", "alpha")))
                    .filter(Box::new(TermQuery::new("body", "beta")))
                    .build(),
            )
        };

        // First search populates the filter-clause set; second reuses it.
        let _ = searcher
            .search_with_collector(make(), TopDocsCollector::new(10))
            .unwrap();
        let _ = searcher
            .search_with_collector(make(), TopDocsCollector::new(10))
            .unwrap();

        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        let stats = inverted.query_cache_stats();
        assert!(
            stats.hits >= 1,
            "the Occur::Filter clause must hit the cache on the repeat search (stats: {stats:?})"
        );
    }

    /// Issue #580: a `ConstantScoreQuery` in a `Filter` clause, or in a
    /// `Must` clause with a constant of 0 (rewritten into a filter), is read
    /// from the filter cache by the key of the query it wraps; at the top of
    /// a search it is matched by the query it wraps, without the cache, so
    /// that a top-`k` search can stop early.
    #[test]
    fn a_constant_score_query_reads_the_cache_where_a_filter_does() {
        use crate::lexical::query::boolean::BooleanQueryBuilder;
        use crate::lexical::query::constant_score::ConstantScoreQuery;

        let constant = |score: f32| -> Box<dyn Query> {
            Box::new(
                ConstantScoreQuery::new(Box::new(TermQuery::new("body", "beta"))).with_boost(score),
            )
        };
        type Make = fn(&dyn Fn(f32) -> Box<dyn Query>) -> Box<dyn Query>;
        let cases: [(&str, Make, bool); 3] = [
            (
                "in a Filter clause",
                |constant| {
                    Box::new(
                        BooleanQueryBuilder::new()
                            .must(Box::new(TermQuery::new("body", "alpha")))
                            .filter(constant(2.0))
                            .build(),
                    )
                },
                true,
            ),
            (
                "in a Must clause of 0",
                |constant| {
                    Box::new(
                        BooleanQueryBuilder::new()
                            .must(Box::new(TermQuery::new("body", "alpha")))
                            .must(constant(0.0))
                            .build(),
                    )
                },
                true,
            ),
            ("at the top", |constant| constant(2.0), false),
        ];
        for (what, make, cached) in cases {
            let store = build_skewed_store_with_segments(1);
            let reader = store.reader_for_tests().unwrap();
            let searcher = InvertedIndexSearcher::from_arc(reader.clone());
            for _ in 0..2 {
                let _ = searcher
                    .search_with_collector(make(&constant), TopDocsCollector::new(10))
                    .unwrap();
            }
            let stats = reader
                .as_any()
                .downcast_ref::<InvertedIndexReader>()
                .unwrap()
                .query_cache_stats();
            if cached {
                assert!(
                    stats.hits >= 1,
                    "{what}: the repeat search hits the cache (stats: {stats:?})"
                );
            } else {
                assert_eq!(
                    (stats.hits, stats.misses),
                    (0, 0),
                    "{what}: no set is looked up"
                );
            }
        }
    }

    /// Each segment's view takes a filter clause's share from the set, which
    /// is drained once (Issue #1743), and which a search looks up in the cache
    /// once for all of its segments (Issue #2131); without a cache no set is
    /// looked up, on one segment or several, and the clause is matched by its
    /// own matcher.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_filter_clause_uses_the_cache_once_per_search_or_never() {
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let query = || -> Box<dyn Query> {
            Box::new(
                BooleanQueryBuilder::new()
                    .must(Box::new(TermQuery::new("body", "alpha")))
                    .filter(Box::new(TermQuery::new("body", "beta")))
                    .build(),
            )
        };
        for (segments, budget) in [(4u64, FILTER_CACHE), (4, 0), (1, 0)] {
            let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
            let config = LexicalIndexConfig::builder()
                .max_filter_cache_memory(budget)
                .build();
            let store = LexicalStore::new(storage, config).unwrap();
            for id in 0..40u64 {
                let doc = crate::Document::builder()
                    .add_text("body", "alpha beta")
                    .build();
                store.upsert_document(id, doc).unwrap();
                if (id + 1) % (40 / segments) == 0 {
                    store.commit().unwrap();
                }
            }
            let reader = store.reader_for_tests().unwrap();
            let inverted = reader
                .as_any()
                .downcast_ref::<InvertedIndexReader>()
                .unwrap();
            assert_eq!(inverted.segment_count() as u64, segments);
            let searcher = InvertedIndexSearcher::from_arc(Arc::clone(&reader));
            let search = || {
                let hits = on_one_thread(|| {
                    searcher.search_with_collector(query(), TopDocsCollector::new(100))
                });
                assert_eq!(hits.unwrap().results().len(), 40);
            };
            let what = format!("{segments} segments, budget {budget}");
            search();
            let first = inverted.query_cache_stats();
            search();
            let second = inverted.query_cache_stats();
            let expected = if budget == 0 {
                [(0, 0), (0, 0)]
            } else {
                [(0, 1), (1, 1)]
            };
            let lookups = [first, second].map(|stats| (stats.hits, stats.misses));
            assert_eq!(lookups, expected, "{what}: hits and misses");
        }
    }

    /// Issue #2131: a search over several segments with one to six filters,
    /// one of them twice, looks each set up once, but those that find no room
    /// among the sets it keeps in every segment. No filter reads the set of
    /// another: the hits are those of the same search without the cache, for a
    /// top k, a count and a sorted search, on one thread and on several.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_search_looks_each_of_its_filters_up_once() {
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        const SEGMENTS: u64 = 4;
        // Document `id` has `m<n>` when `n` does not divide it, so that every
        // filter leaves other documents, and some in every segment.
        const FILTERS: [u64; 6] = [2, 3, 5, 7, 11, 13];
        let build = |budget: usize| {
            let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
            let config = LexicalIndexConfig::builder()
                .max_filter_cache_memory(budget)
                .build();
            let store = LexicalStore::new(storage, config).unwrap();
            for id in 0..400u64 {
                let words = FILTERS.iter().filter(|&&n| !id.is_multiple_of(n));
                let words: Vec<String> = words.map(|n| format!("m{n}")).collect();
                let body = format!("alpha {}", words.join(" "));
                let doc = crate::Document::builder()
                    .add_text("body", &body)
                    .add_integer("rank", ((id * 37) % 400) as i64)
                    .build();
                store.upsert_document(id, doc).unwrap();
                if (id + 1) % (400 / SEGMENTS) == 0 {
                    store.commit().unwrap();
                }
            }
            store
        };
        let query = |filters: &[u64]| -> Box<dyn Query> {
            let builder =
                BooleanQueryBuilder::new().must(Box::new(TermQuery::new("body", "alpha")));
            let filtered = filters.iter().fold(builder, |builder, n| {
                builder.filter(Box::new(TermQuery::new("body", format!("m{n}"))))
            });
            Box::new(filtered.build())
        };
        let ids = |searcher: &InvertedIndexSearcher, request: LexicalSearchRequest| -> Vec<u64> {
            let hits = searcher.search(request.limit(400)).unwrap().hits;
            hits.iter().map(|hit| hit.doc_id).collect()
        };

        // Searchers of one reader, whose cache the test reads.
        let uncached = InvertedIndexSearcher::from_arc(build(0).reader_for_tests().unwrap());
        for (filters, sets, kept) in [
            (&FILTERS[..1], 1, 1),
            (&[2, 3, 2][..], 2, 2),
            (&FILTERS[..4], 4, 4),
            (&FILTERS[..], 6, 4),
        ] {
            let reader = build(FILTER_CACHE).reader_for_tests().unwrap();
            let searcher = InvertedIndexSearcher::from_arc(Arc::clone(&reader));
            let inverted = reader.as_any().downcast_ref::<InvertedIndexReader>();
            let inverted = inverted.unwrap();
            assert_eq!(inverted.segment_count() as u64, SEGMENTS);
            let request = || LexicalSearchRequest::new(query(filters));
            let sorted = || request().sort_by_field_asc("rank");
            let expected = ids(&uncached, request());
            let mut matches = expected.clone();
            matches.sort_unstable();
            let left = (0..400).filter(|id: &u64| filters.iter().all(|&n| !id.is_multiple_of(n)));
            assert_eq!(matches, left.collect::<Vec<_>>(), "{filters:?}: no cache");

            let first = on_one_thread(|| ids(&searcher, request()));
            assert_eq!(first, expected, "{filters:?}: the first search");
            let before = inverted.query_cache_stats();
            let second = on_one_thread(|| ids(&searcher, request()));
            assert_eq!(second, expected, "{filters:?}: the second search");
            let after = inverted.query_cache_stats();
            assert_eq!(after.misses, before.misses, "{filters:?}");
            assert_eq!(
                after.hits - before.hits,
                kept + (sets - kept) * SEGMENTS,
                "{filters:?}: the lookups of the second search"
            );

            assert_eq!(
                ids(&searcher, request()),
                expected,
                "{filters:?}: in parallel"
            );
            let count = searcher.count(request()).unwrap();
            assert_eq!(count, expected.len() as u64, "{filters:?}: the count");
            let by_rank = ids(&searcher, sorted());
            assert_eq!(by_rank, ids(&uncached, sorted()), "{filters:?}: sorted");
            assert_eq!(by_rank.len(), expected.len(), "{filters:?}: sorted");
        }
    }

    /// Cache-on must produce exactly the same result set as cache-off for a
    /// filtered boolean across a multi-segment index (exercises the fanout
    /// path through `PerSegmentReaderView::matching_doc_ids`), and so must a
    /// cache that the filter's set does not fit in (Issue #2101).
    #[test]
    fn filter_clause_cache_matches_uncached_multi_segment() {
        use crate::Document;
        use crate::lexical::query::boolean::BooleanQueryBuilder;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;
        use std::collections::BTreeSet;

        // Build a 4-segment store with the given cache budget. alpha = even
        // ids, beta = multiples of 3, so must(alpha) ∩ filter(beta) = ids % 6.
        let build = |budget: usize| -> LexicalStore {
            let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
            let config = LexicalIndexConfig::builder()
                .max_filter_cache_memory(budget)
                .build();
            let store = LexicalStore::new(storage, config).unwrap();
            for id in 0..400u64 {
                let mut body = String::new();
                if id % 2 == 0 {
                    body.push_str("alpha ");
                }
                if id % 3 == 0 {
                    body.push_str("beta ");
                }
                body.push_str("filler");
                let doc = Document::builder().add_text("body", &body).build();
                store.upsert_document(id, doc).unwrap();
                if id % 100 == 99 {
                    store.commit().unwrap();
                }
            }
            store.commit().unwrap();
            store
        };

        let make = || -> Box<dyn Query> {
            Box::new(
                BooleanQueryBuilder::new()
                    .must(Box::new(TermQuery::new("body", "alpha")))
                    .filter(Box::new(TermQuery::new("body", "beta")))
                    .build(),
            )
        };
        // Without a Must clause, a set of the whole index on each segment
        // returned every document once per segment (Issue #1743).
        let alone = || -> Box<dyn Query> {
            Box::new(
                BooleanQueryBuilder::new()
                    .filter(Box::new(TermQuery::new("body", "beta")))
                    .build(),
            )
        };
        let list = |store: &LexicalStore| -> Vec<u64> {
            let mut ids: Vec<u64> = store
                .search(
                    LexicalSearchRequest::new(alone())
                        .limit(usize::MAX)
                        .load_documents(false),
                )
                .unwrap()
                .hits
                .into_iter()
                .map(|h| h.doc_id)
                .collect();
            ids.sort_unstable();
            ids
        };
        let run = |store: &LexicalStore| -> BTreeSet<u64> {
            store
                .search(
                    LexicalSearchRequest::new(make())
                        .limit(usize::MAX)
                        .load_documents(false),
                )
                .unwrap()
                .hits
                .into_iter()
                .map(|h| h.doc_id)
                .collect()
        };

        let cached_set = run(&build(FILTER_CACHE));
        let uncached_set = run(&build(0));

        assert_eq!(
            cached_set, uncached_set,
            "cache-on must equal cache-off for a filtered boolean (fanout path)"
        );
        assert!(!cached_set.is_empty(), "filter should match some docs");
        assert!(
            cached_set.iter().all(|&d| d % 6 == 0),
            "must(alpha=even) ∩ filter(beta=%3) == ids divisible by 6"
        );

        let thirds: Vec<u64> = (0..400).filter(|id| id % 3 == 0).collect();
        assert_eq!(list(&build(FILTER_CACHE)), thirds, "filters alone, cached");
        assert_eq!(list(&build(0)), thirds, "filters alone, not cached");

        // Twice: the first search finds that the set does not fit.
        let small = build(TOO_SMALL);
        for time in ["first", "second"] {
            assert_eq!(run(&small), uncached_set, "too small, {time} search");
            assert_eq!(list(&small), thirds, "too small, {time} search");
        }
    }

    /// Issue #2128: a filter read from its cached set gives the documents,
    /// scores and counts that matching it on each segment gives. The segments'
    /// ids are spread among one another, some put again and some deleted, and
    /// some segments are merged.
    #[test]
    fn a_cached_filter_changes_no_result_over_segments_with_gaps() {
        use crate::Document;
        use crate::lexical::query::boolean::{BooleanClause, Occur};
        use crate::lexical::query::prefix::PrefixQuery;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;
        use rand::rngs::StdRng;
        use rand::{RngExt, SeedableRng};

        const WORDS: [(&str, u32); 5] = [
            ("red", 60),
            ("green", 25),
            ("grey", 25),
            ("blue", 5),
            ("black", 1),
        ];
        let build = |budget: usize, merged: bool| -> InvertedIndexSearcher {
            let mut rng = StdRng::seed_from_u64(2128);
            let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
            let config = LexicalIndexConfig::builder()
                .max_filter_cache_memory(budget)
                .build();
            let store = LexicalStore::new(storage, config).unwrap();
            for commit in 0..6 {
                // From a part of the ids that the others' overlap.
                let from = 400 * (commit % 4);
                for _ in 0..600 {
                    let id = rng.random_range(from..from + 1_500);
                    let mut body = format!("w{}", rng.random_range(0..5));
                    for (word, percent) in WORDS {
                        if rng.random_range(0..100) < percent {
                            body.push(' ');
                            body.push_str(word);
                        }
                    }
                    let doc = Document::builder().add_text("body", &body).build();
                    store.delete_document_by_internal_id(id).unwrap();
                    store.upsert_document(id, doc).unwrap();
                }
                for _ in 0..40 {
                    let id = rng.random_range(0..2_700);
                    store.delete_document_by_internal_id(id).unwrap();
                }
                store.commit().unwrap();
                if merged && commit == 2 {
                    store.optimize().unwrap();
                }
            }
            InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap())
        };
        let search = |searcher: &InvertedIndexSearcher,
                      query: &BooleanQuery,
                      limit: usize,
                      parallel: bool| {
            let mut request = LexicalSearchRequest::new(query.clone_box())
                .limit(limit)
                .load_documents(false)
                .parallel(parallel);
            if limit == 10 {
                request = request.track_total_hits(TrackTotalHits::Exact);
            }
            let found = searcher.search(request).unwrap();
            let hits = found.hits.iter().map(|hit| (hit.doc_id, hit.score));
            (format!("{:?}", found.total_hits), hits.collect::<Vec<_>>())
        };

        let mut rng = StdRng::seed_from_u64(1);
        for merged in [false, true] {
            let (cached, uncached) = (build(FILTER_CACHE, merged), build(0, merged));
            let mut found = 0;
            for _ in 0..150 {
                let word = |rng: &mut StdRng| -> Box<dyn Query> {
                    match rng.random_range(0..=WORDS.len()) {
                        5 => Box::new(PrefixQuery::new("body", "gre")),
                        word => Box::new(TermQuery::new("body", WORDS[word].0)),
                    }
                };
                let mut query = BooleanQuery::new();
                query.add_filter(word(&mut rng));
                for (occur, percent) in [
                    (Occur::Must, 50),
                    (Occur::Should, 35),
                    (Occur::MustNot, 25),
                    (Occur::Filter, 30),
                ] {
                    if rng.random_range(0..100) < percent {
                        query.add_clause(BooleanClause::new(word(&mut rng), occur));
                    }
                }
                for (limit, parallel) in [(10, false), (usize::MAX, false), (10, true)] {
                    let what = format!("merged {merged}, limit {limit}, {parallel}: {query:?}");
                    let expected = search(&uncached, &query, limit, parallel);
                    // The first search may match the filter itself, while one
                    // of its segments gathers the set.
                    for time in ["first", "second"] {
                        let actual = search(&cached, &query, limit, parallel);
                        assert_eq!(actual, expected, "{time}, {what}");
                    }
                    found += expected.1.len();
                }
            }
            assert!(found > 20_000, "merged {merged}: {found} hits");
            let reader = cached.reader().as_any();
            let reader: &InvertedIndexReader = reader.downcast_ref().unwrap();
            let segments = reader.segment_readers().len();
            let stats = reader.query_cache_stats();
            println!("merged {merged}: {segments} segments, {found} hits, {stats:?}");
            assert!(segments > 1, "merged {merged}: {segments} segments");
            assert!(stats.hits > 500, "merged {merged}: {stats:?}");
        }
    }

    // ----- Issue #587: Roaring-backed parallel boolean executor -----

    /// Single-segment store with a tiny, hand-checkable corpus for the parallel
    /// boolean set-logic tests:
    /// doc0=alpha, doc1=alpha+beta, doc2=beta, doc3=alpha+beta+gamma, doc4=gamma.
    fn build_boolean_corpus() -> crate::lexical::store::LexicalStore {
        use crate::Document;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        for (id, body) in [
            (0u64, "alpha"),
            (1, "alpha beta"),
            (2, "beta"),
            (3, "alpha beta gamma"),
            (4, "gamma"),
        ] {
            store
                .upsert_document(id, Document::builder().add_text("body", body).build())
                .unwrap();
        }
        store.commit().unwrap();
        store
    }

    /// Drive `query` through the parallel boolean executor and return the
    /// sorted result doc-id set.
    fn parallel_doc_ids(
        store: &crate::lexical::store::LexicalStore,
        query: Box<dyn Query>,
    ) -> Vec<u64> {
        let reader = store.reader_for_tests().unwrap();
        let searcher = InvertedIndexSearcher::from_arc(reader);
        let mut ids: Vec<u64> = searcher
            .search_with_collector_parallel(query, TopDocsCollector::new(100), true)
            .unwrap()
            .results()
            .into_iter()
            .map(|h| h.doc_id)
            .collect();
        ids.sort_unstable();
        ids
    }

    #[test]
    fn parallel_boolean_must_should_membership() {
        use crate::lexical::query::boolean::BooleanQueryBuilder;
        // Must(alpha) + Should(gamma): membership = docs with alpha (gamma only boosts).
        let q: Box<dyn Query> = Box::new(
            BooleanQueryBuilder::new()
                .must(Box::new(TermQuery::new("body", "alpha")))
                .should(Box::new(TermQuery::new("body", "gamma")))
                .build(),
        );
        assert_eq!(parallel_doc_ids(&build_boolean_corpus(), q), vec![0, 1, 3]);
    }

    #[test]
    fn parallel_boolean_must_not_excludes() {
        use crate::lexical::query::boolean::BooleanQueryBuilder;
        // Must(alpha) AND NOT beta -> only doc 0.
        let q: Box<dyn Query> = Box::new(
            BooleanQueryBuilder::new()
                .must(Box::new(TermQuery::new("body", "alpha")))
                .must_not(Box::new(TermQuery::new("body", "beta")))
                .build(),
        );
        assert_eq!(parallel_doc_ids(&build_boolean_corpus(), q), vec![0]);
    }

    #[test]
    fn parallel_boolean_filter_narrows() {
        use crate::lexical::query::boolean::BooleanQueryBuilder;
        // Must(alpha) AND Filter(beta) -> alpha ∩ beta = {1, 3}.
        let q: Box<dyn Query> = Box::new(
            BooleanQueryBuilder::new()
                .must(Box::new(TermQuery::new("body", "alpha")))
                .filter(Box::new(TermQuery::new("body", "beta")))
                .build(),
        );
        assert_eq!(parallel_doc_ids(&build_boolean_corpus(), q), vec![1, 3]);
    }

    #[test]
    fn parallel_boolean_should_only_union() {
        use crate::lexical::query::boolean::BooleanQueryBuilder;
        // Should(alpha) OR Should(beta) -> {0, 1, 2, 3}.
        let q: Box<dyn Query> = Box::new(
            BooleanQueryBuilder::new()
                .should(Box::new(TermQuery::new("body", "alpha")))
                .should(Box::new(TermQuery::new("body", "beta")))
                .build(),
        );
        assert_eq!(
            parallel_doc_ids(&build_boolean_corpus(), q),
            vec![0, 1, 2, 3]
        );
    }

    #[test]
    fn parallel_boolean_minimum_should_match() {
        use crate::lexical::query::boolean::BooleanQueryBuilder;
        // Must(alpha) + Should(beta) with msm=1 -> alpha ∩ beta = {1, 3}.
        let q: Box<dyn Query> = Box::new(
            BooleanQueryBuilder::new()
                .must(Box::new(TermQuery::new("body", "alpha")))
                .should(Box::new(TermQuery::new("body", "beta")))
                .minimum_should_match(1)
                .build(),
        );
        assert_eq!(parallel_doc_ids(&build_boolean_corpus(), q), vec![1, 3]);
    }

    /// The three documents of Issue #2035, ids 0 to 2, in one segment, or
    /// with `segments` set, one segment each.
    fn min_should_match_corpus(segments: bool) -> crate::lexical::store::LexicalStore {
        use crate::Document;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        for (id, body) in [(0u64, "xray"), (1, "xray yak"), (2, "xray yak zebra")] {
            store
                .upsert_document(id, Document::builder().add_text("body", body).build())
                .unwrap();
            if segments {
                store.commit().unwrap();
            }
        }
        store.commit().unwrap();
        store
    }

    /// Issue #2035: Boolean queries under `minimum_should_match`, with the
    /// documents counted by hand, and those main matched before the fix.
    fn min_should_match_cases() -> Vec<(&'static str, Box<dyn Query>, Vec<u64>)> {
        use crate::lexical::query::boolean::BooleanQueryBuilder;
        use crate::lexical::query::phrase::PhraseQuery;

        let term = |t: &str| -> Box<dyn Query> { Box::new(TermQuery::new("body", t)) };
        let shoulds = |minimum: usize| {
            BooleanQueryBuilder::new()
                .should(term("xray"))
                .should(term("yak"))
                .should(term("zebra"))
                .minimum_should_match(minimum)
        };
        vec![
            // The three queries of the issue: main matched 0, 1, 2; 0, 1,
            // 2; and 1, 2.
            ("should_2_of_3", Box::new(shoulds(2).build()), vec![1, 2]),
            ("should_3_of_3", Box::new(shoulds(3).build()), vec![2]),
            (
                "must_should_2_of_2",
                Box::new(
                    BooleanQueryBuilder::new()
                        .must(term("xray"))
                        .should(term("yak"))
                        .should(term("zebra"))
                        .minimum_should_match(2)
                        .build(),
                ),
                vec![2],
            ),
            // Above the `Should` clauses: main matched 0, 1, 2.
            ("should_4_of_3", Box::new(shoulds(4).build()), vec![]),
            // 0 and 1 are as on main.
            ("should_0_of_3", Box::new(shoulds(0).build()), vec![0, 1, 2]),
            ("should_1_of_3", Box::new(shoulds(1).build()), vec![0, 1, 2]),
            // A required clause, with the clauses counted: main matched 0,
            // 1, 2.
            (
                "must_should_2_of_3",
                Box::new(
                    BooleanQueryBuilder::new()
                        .must(term("xray"))
                        .should(term("xray"))
                        .should(term("yak"))
                        .should(term("zebra"))
                        .minimum_should_match(2)
                        .build(),
                ),
                vec![1, 2],
            ),
            (
                "filter_should_2_of_3",
                Box::new(
                    BooleanQueryBuilder::new()
                        .filter(term("yak"))
                        .should(term("xray"))
                        .should(term("yak"))
                        .should(term("zebra"))
                        .minimum_should_match(2)
                        .build(),
                ),
                vec![1, 2],
            ),
            // No `Should` clause under a value of 1, as in Lucene: main
            // matched 0, 1, 2; and 0, 1.
            (
                "must_no_should_1",
                Box::new(
                    BooleanQueryBuilder::new()
                        .must(term("xray"))
                        .minimum_should_match(1)
                        .build(),
                ),
                vec![],
            ),
            (
                "must_not_no_should_1",
                Box::new(
                    BooleanQueryBuilder::new()
                        .must_not(term("zebra"))
                        .minimum_should_match(1)
                        .build(),
                ),
                vec![],
            ),
            // Excluded documents: main matched 0, 1.
            (
                "should_2_of_3_must_not",
                Box::new(
                    BooleanQueryBuilder::new()
                        .should(term("xray"))
                        .should(term("yak"))
                        .should(term("zebra"))
                        .must_not(term("zebra"))
                        .minimum_should_match(2)
                        .build(),
                ),
                vec![1],
            ),
            // A clause no document holds counts for nothing: 2 of the 2
            // left, main matched 1, 2; 2 of the 1 left, main matched 0, 1, 2.
            (
                "should_2_of_absent",
                Box::new(
                    BooleanQueryBuilder::new()
                        .should(term("yak"))
                        .should(term("zebra"))
                        .should(term("absent"))
                        .minimum_should_match(2)
                        .build(),
                ),
                vec![2],
            ),
            (
                "should_2_of_one_left",
                Box::new(
                    BooleanQueryBuilder::new()
                        .should(term("xray"))
                        .should(term("absent"))
                        .minimum_should_match(2)
                        .build(),
                ),
                vec![],
            ),
            // A nested Boolean of 2 of 2 counts once: main matched 0, 1, 2.
            (
                "should_nested_2",
                Box::new(
                    BooleanQueryBuilder::new()
                        .should(term("xray"))
                        .should(Box::new(
                            BooleanQueryBuilder::new()
                                .should(term("yak"))
                                .should(term("zebra"))
                                .minimum_should_match(2)
                                .build(),
                        ))
                        .minimum_should_match(2)
                        .build(),
                ),
                vec![2],
            ),
            // A phrase whose terms are on document 1 but not in its order
            // is a candidate there that does not match: main matched 1, 2.
            (
                "should_2_of_3_phrase",
                Box::new(
                    BooleanQueryBuilder::new()
                        .should(Box::new(PhraseQuery::new(
                            "body",
                            vec!["yak".to_string(), "xray".to_string()],
                        )))
                        .should(term("yak"))
                        .should(term("zebra"))
                        .minimum_should_match(2)
                        .build(),
                ),
                vec![2],
            ),
        ]
    }

    /// Issue #2035: a Boolean query matches the documents that match
    /// `minimum_should_match` of its `Should` clauses, counted by hand, on
    /// one segment and on three: searched on the sequential path, on the
    /// parallel path, through the store (each way) and counted.
    #[test]
    fn boolean_minimum_should_match_counts_the_should_clauses() {
        let mut wrong = Vec::new();
        for segments in [false, true] {
            let store = min_should_match_corpus(segments);
            let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
            for (name, query, want) in min_should_match_cases() {
                let sorted = |mut ids: Vec<u64>| {
                    ids.sort_unstable();
                    ids
                };
                let ids = |hits: Vec<SearchHit>| sorted(hits.iter().map(|h| h.doc_id).collect());
                let sequential = ids(searcher
                    .search_with_collector(query.clone_box(), TopDocsCollector::new(100))
                    .unwrap()
                    .results());
                let parallel = ids(searcher
                    .search_with_collector_parallel(
                        query.clone_box(),
                        TopDocsCollector::new(100),
                        true,
                    )
                    .unwrap()
                    .results());
                let stored = ids(store
                    .search(LexicalSearchRequest::new(query.clone_box()).limit(100))
                    .unwrap()
                    .hits);
                let stored_parallel = ids(store
                    .search(
                        LexicalSearchRequest::new(query.clone_box())
                            .limit(100)
                            .parallel(true),
                    )
                    .unwrap()
                    .hits);
                let counted = searcher
                    .count(LexicalSearchRequest::new(query.clone_box()))
                    .unwrap();
                for (path, found) in [
                    ("sequential", &sequential),
                    ("parallel", &parallel),
                    ("store", &stored),
                    ("store parallel", &stored_parallel),
                ] {
                    if *found != want {
                        wrong.push(format!(
                            "{name}, {path}, segments {segments}: {found:?} != {want:?}"
                        ));
                    }
                }
                if counted != want.len() as u64 {
                    wrong.push(format!(
                        "{name}, count, segments {segments}: {counted} != {}",
                        want.len()
                    ));
                }
            }
        }
        assert!(wrong.is_empty(), "{} wrong: {wrong:#?}", wrong.len());
    }

    /// Issue #2035: a Boolean query that requires more `Should` clauses
    /// than it has is empty, though its clauses match documents; one that
    /// requires no more is not.
    #[test]
    fn boolean_minimum_should_match_above_the_should_clauses_is_empty() {
        let store = min_should_match_corpus(false);
        let reader = store.reader_for_tests().unwrap();
        let mut seen = 0;
        for (name, query, want) in min_should_match_cases() {
            let above = matches!(
                name,
                "should_4_of_3" | "must_no_should_1" | "must_not_no_should_1"
            );
            if above || name == "should_2_of_3" || name == "should_3_of_3" {
                seen += 1;
                assert_eq!(query.is_empty(reader.as_ref()).unwrap(), above, "{name}");
                assert_eq!(want.is_empty(), above, "{name}");
            }
        }
        assert_eq!(seen, 5);
    }

    /// Issue #2035: a document `minimum_should_match` 2 matches scores, to
    /// the bit, as it does under a value of 0, on the sequential and the
    /// parallel paths: counting changes which documents match, not how
    /// they score.
    #[test]
    fn boolean_minimum_should_match_keeps_the_scores() {
        use crate::lexical::query::boolean::BooleanQueryBuilder;

        let store = min_should_match_corpus(false);
        let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
        let query = |minimum: usize| -> Box<dyn Query> {
            Box::new(
                BooleanQueryBuilder::new()
                    .should(Box::new(TermQuery::new("body", "xray")))
                    .should(Box::new(TermQuery::new("body", "yak")))
                    .should(Box::new(TermQuery::new("body", "zebra")))
                    .minimum_should_match(minimum)
                    .build(),
            )
        };
        for parallel in [false, true] {
            let search = |minimum: usize| -> Vec<(u64, u32)> {
                let collector = TopDocsCollector::new(100);
                let hits = if parallel {
                    searcher.search_with_collector_parallel(query(minimum), collector, true)
                } else {
                    searcher.search_with_collector(query(minimum), collector)
                };
                let mut bits: Vec<(u64, u32)> = hits
                    .unwrap()
                    .results()
                    .iter()
                    .map(|hit| (hit.doc_id, hit.score.to_bits()))
                    .collect();
                bits.sort_unstable();
                bits
            };
            let counted = search(2);
            let all = search(0);
            assert_eq!(
                counted.iter().map(|hit| hit.0).collect::<Vec<_>>(),
                vec![1, 2],
                "parallel {parallel}"
            );
            for hit in &counted {
                assert!(
                    all.contains(hit),
                    "parallel {parallel}: {hit:?} not in {all:?}"
                );
            }
        }
    }

    /// Should scores accumulate onto Must candidates: a Must doc that also
    /// matches a Should clause must outrank one that does not.
    #[test]
    fn parallel_boolean_should_boosts_score() {
        use crate::lexical::query::boolean::BooleanQueryBuilder;
        let store = build_boolean_corpus();
        let q: Box<dyn Query> = Box::new(
            BooleanQueryBuilder::new()
                .must(Box::new(TermQuery::new("body", "alpha")))
                .should(Box::new(TermQuery::new("body", "gamma")))
                .build(),
        );
        let reader = store.reader_for_tests().unwrap();
        let searcher = InvertedIndexSearcher::from_arc(reader);
        let hits = searcher
            .search_with_collector_parallel(q, TopDocsCollector::new(100), true)
            .unwrap()
            .results();
        let s3 = hits.iter().find(|h| h.doc_id == 3).unwrap().score;
        let s0 = hits.iter().find(|h| h.doc_id == 0).unwrap().score;
        assert!(
            s3 > s0,
            "doc 3 (alpha+gamma) must outscore doc 0 (alpha only): s3={s3} s0={s0}"
        );
        assert_eq!(hits[0].doc_id, 3, "the should-boosted doc must rank first");
    }

    /// #1290: the multi-clause main path must fold in the outer
    /// `BooleanQuery`'s own boost, not just each clause's raw score.
    #[test]
    fn parallel_boolean_query_boost_matches_serial() {
        use crate::lexical::query::boolean::BooleanQueryBuilder;
        let store = build_boolean_corpus();
        let make = |boost: f32| -> Box<dyn Query> {
            Box::new(
                BooleanQueryBuilder::new()
                    .must(Box::new(TermQuery::new("body", "alpha")))
                    .should(Box::new(TermQuery::new("body", "gamma")))
                    .boost(boost)
                    .build(),
            )
        };
        let reader = store.reader_for_tests().unwrap();
        let searcher = InvertedIndexSearcher::from_arc(reader);

        let sort_hits = |hits: Vec<SearchHit>| -> Vec<(u64, f32)> {
            let mut v: Vec<_> = hits.into_iter().map(|h| (h.doc_id, h.score)).collect();
            v.sort_unstable_by_key(|h| h.0);
            v
        };

        // Boost=2 must double boost=1 under the parallel path.
        let parallel_unboosted = sort_hits(
            searcher
                .search_with_collector_parallel(make(1.0), TopDocsCollector::new(100), true)
                .unwrap()
                .results(),
        );
        let parallel_boosted = sort_hits(
            searcher
                .search_with_collector_parallel(make(2.0), TopDocsCollector::new(100), true)
                .unwrap()
                .results(),
        );
        assert!(!parallel_unboosted.is_empty(), "expected matches");
        assert_eq!(parallel_unboosted.len(), parallel_boosted.len());
        for ((doc, unboosted), (doc2, boosted)) in
            parallel_unboosted.iter().zip(parallel_boosted.iter())
        {
            assert_eq!(
                doc, doc2,
                "doc_id mismatch between boost=1 and boost=2 runs"
            );
            assert!(
                (boosted - unboosted * 2.0).abs() < 1e-4,
                "doc {doc}: boosted score {boosted} is not double the unboosted score {unboosted}"
            );
        }

        // Parallel and serial paths must agree on the boosted score exactly.
        let serial_boosted = sort_hits(
            searcher
                .search_with_collector_parallel(make(2.0), TopDocsCollector::new(100), false)
                .unwrap()
                .results(),
        );
        assert_eq!(parallel_boosted, serial_boosted);
    }

    /// #1290: the single-clause shortcut must also fold in the outer
    /// `BooleanQuery`'s own boost.
    #[test]
    fn parallel_single_clause_boolean_query_boost() {
        use crate::lexical::query::boolean::BooleanQueryBuilder;
        let store = build_boolean_corpus();
        let make = |boost: f32| -> Box<dyn Query> {
            Box::new(
                BooleanQueryBuilder::new()
                    .should(Box::new(TermQuery::new("body", "alpha")))
                    .boost(boost)
                    .build(),
            )
        };
        let reader = store.reader_for_tests().unwrap();
        let searcher = InvertedIndexSearcher::from_arc(reader);

        let sort_hits = |hits: Vec<SearchHit>| -> Vec<(u64, f32)> {
            let mut v: Vec<_> = hits.into_iter().map(|h| (h.doc_id, h.score)).collect();
            v.sort_unstable_by_key(|h| h.0);
            v
        };

        let parallel_unboosted = sort_hits(
            searcher
                .search_with_collector_parallel(make(1.0), TopDocsCollector::new(100), true)
                .unwrap()
                .results(),
        );
        let parallel_boosted = sort_hits(
            searcher
                .search_with_collector_parallel(make(2.0), TopDocsCollector::new(100), true)
                .unwrap()
                .results(),
        );
        assert!(!parallel_unboosted.is_empty(), "expected matches");
        assert_eq!(parallel_unboosted.len(), parallel_boosted.len());
        for ((doc, unboosted), (doc2, boosted)) in
            parallel_unboosted.iter().zip(parallel_boosted.iter())
        {
            assert_eq!(
                doc, doc2,
                "doc_id mismatch between boost=1 and boost=2 runs"
            );
            assert!(
                (boosted - unboosted * 2.0).abs() < 1e-4,
                "doc {doc}: boosted score {boosted} is not double the unboosted score {unboosted}"
            );
        }

        let serial_boosted = sort_hits(
            searcher
                .search_with_collector_parallel(make(2.0), TopDocsCollector::new(100), false)
                .unwrap()
                .results(),
        );
        assert_eq!(parallel_boosted, serial_boosted);
    }

    /// Run `query` and return its `(doc_id, score)` hits sorted by doc id.
    fn scored_hits(
        searcher: &InvertedIndexSearcher,
        query: Box<dyn Query>,
        parallel: bool,
    ) -> Vec<(u64, f32)> {
        let mut hits: Vec<_> = searcher
            .search_with_collector_parallel(query, TopDocsCollector::new(100), parallel)
            .unwrap()
            .results()
            .into_iter()
            .map(|h| (h.doc_id, h.score))
            .collect();
        hits.sort_unstable_by_key(|h| h.0);
        hits
    }

    /// Assert that `boosted` holds the same docs as `unboosted`, each at
    /// twice the score.
    fn assert_doubled(unboosted: &[(u64, f32)], boosted: &[(u64, f32)]) {
        assert!(!unboosted.is_empty(), "expected matches");
        assert_eq!(unboosted.len(), boosted.len());
        for ((doc, unboosted), (doc2, boosted)) in unboosted.iter().zip(boosted) {
            assert_eq!(doc, doc2, "doc_id mismatch between the two runs");
            assert!(
                (boosted - unboosted * 2.0).abs() < 1e-4,
                "doc {doc}: boosted score {boosted} is not double the unboosted score {unboosted}"
            );
        }
    }

    fn alpha_multi_field_query() -> crate::lexical::query::advanced_query::MultiFieldQuery {
        crate::lexical::query::advanced_query::MultiFieldQuery::new("alpha".to_string())
            .add_field("body".to_string(), 1.0)
    }

    /// #1315: `MultiFieldQuery` keeps the boost `set_boost` gives it and
    /// scales its scores by it.
    #[test]
    fn multi_field_query_boost_scales_scores() {
        let store = build_boolean_corpus();
        let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());

        let mut boosted = alpha_multi_field_query();
        boosted.set_boost(2.0);
        assert_eq!(boosted.boost(), 2.0);

        let unboosted = scored_hits(&searcher, Box::new(alpha_multi_field_query()), false);
        let boosted = scored_hits(&searcher, Box::new(boosted), false);
        assert_doubled(&unboosted, &boosted);
    }

    /// #1315: the parallel path runs a single clause on its own and folds
    /// the outer boost into it through `set_boost`, so a boosted
    /// single-clause `BooleanQuery` over a `MultiFieldQuery` must score as
    /// it does on the serial path.
    #[test]
    fn parallel_single_clause_boolean_over_multi_field_query_boost() {
        let store = build_boolean_corpus();
        let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
        let boosted = || -> Box<dyn Query> {
            Box::new(
                BooleanQueryBuilder::new()
                    .must(Box::new(alpha_multi_field_query()))
                    .boost(2.0)
                    .build(),
            )
        };

        let bare = scored_hits(&searcher, Box::new(alpha_multi_field_query()), false);
        let parallel = scored_hits(&searcher, boosted(), true);
        let serial = scored_hits(&searcher, boosted(), false);
        assert_doubled(&bare, &parallel);
        assert_eq!(parallel, serial);
    }

    /// Parallel and serial paths must agree on membership for a Must-present
    /// shape (both implement the same boolean membership there).
    #[test]
    fn parallel_matches_serial_membership() {
        use crate::lexical::query::boolean::BooleanQueryBuilder;
        use std::collections::BTreeSet;

        let store = build_boolean_corpus();
        let make = || -> Box<dyn Query> {
            Box::new(
                BooleanQueryBuilder::new()
                    .must(Box::new(TermQuery::new("body", "alpha")))
                    .should(Box::new(TermQuery::new("body", "gamma")))
                    .must_not(Box::new(TermQuery::new("body", "beta")))
                    .build(),
            )
        };
        let reader = store.reader_for_tests().unwrap();
        let searcher = InvertedIndexSearcher::from_arc(reader);
        let collect_ids = |parallel: bool| -> BTreeSet<u64> {
            searcher
                .search_with_collector_parallel(make(), TopDocsCollector::new(100), parallel)
                .unwrap()
                .results()
                .into_iter()
                .map(|h| h.doc_id)
                .collect()
        };
        let par = collect_ids(true);
        assert_eq!(
            par,
            collect_ids(false),
            "parallel/serial membership must agree"
        );
        // alpha ∩ not beta = {0} (doc 3 has beta → excluded; gamma only boosts).
        assert_eq!(par.into_iter().collect::<Vec<_>>(), vec![0]);
    }

    // ----- Issue #590: parsed-DSL query cache -----

    /// A repeated DSL search is parsed once: the second call is a cache hit and
    /// returns the identical result set (Issue #590).
    #[test]
    fn dsl_parse_cache_hit_on_repeat() {
        let store = build_skewed_store_with_segments(1);
        let reader = store.reader_for_tests().unwrap();
        let searcher = InvertedIndexSearcher::from_arc(reader);

        let req = || {
            LexicalSearchRequest::from_dsl("body:alpha")
                .limit(10)
                .load_documents(false)
        };
        let ids1: Vec<u64> = searcher
            .search(req())
            .unwrap()
            .hits
            .iter()
            .map(|h| h.doc_id)
            .collect();
        let ids2: Vec<u64> = searcher
            .search(req())
            .unwrap()
            .hits
            .iter()
            .map(|h| h.doc_id)
            .collect();

        assert_eq!(ids1, ids2, "repeat DSL search must return the same results");
        assert!(!ids1.is_empty(), "corpus should match body:alpha");

        let stats = searcher.parsed_query_cache_stats();
        assert_eq!(
            stats.misses, 1,
            "the DSL is parsed once (first call misses)"
        );
        assert!(stats.hits >= 1, "the repeat DSL search hits the cache");
    }

    /// With the cache disabled (capacity 0) the DSL is parsed every time, yet
    /// results are unchanged.
    #[test]
    fn dsl_parse_cache_disabled_still_correct() {
        let store = build_skewed_store_with_segments(1);
        let reader = store.reader_for_tests().unwrap();
        let searcher = InvertedIndexSearcher::from_arc(reader).with_parsed_query_cache_capacity(0);

        let req = || {
            LexicalSearchRequest::from_dsl("body:alpha")
                .limit(10)
                .load_documents(false)
        };
        let ids1: Vec<u64> = searcher
            .search(req())
            .unwrap()
            .hits
            .iter()
            .map(|h| h.doc_id)
            .collect();
        let ids2: Vec<u64> = searcher
            .search(req())
            .unwrap()
            .hits
            .iter()
            .map(|h| h.doc_id)
            .collect();

        assert_eq!(ids1, ids2);
        let stats = searcher.parsed_query_cache_stats();
        assert_eq!(stats.hits, 0, "a disabled cache never hits");
    }

    /// A query over a fixed list of doc ids whose scorer is a
    /// [`BoundProbe`], for the tests that the single-term loop looks no
    /// bound up while the collector has no floor (Issue #1855).
    #[derive(Debug, Clone)]
    struct ProbeQuery {
        docs: Vec<u64>,
        probe: crate::lexical::query::scorer::BoundProbe,
    }

    impl ProbeQuery {
        fn new(docs: Vec<u64>) -> Self {
            ProbeQuery {
                docs,
                probe: Default::default(),
            }
        }
    }

    impl Query for ProbeQuery {
        fn matcher(
            &self,
            _reader: &dyn LexicalIndexReader,
        ) -> Result<Box<dyn crate::lexical::query::matcher::Matcher>> {
            Ok(Box::new(
                crate::lexical::query::matcher::PreComputedMatcher::new(self.docs.clone()),
            ))
        }
        fn scorer(
            &self,
            _reader: &dyn LexicalIndexReader,
        ) -> Result<Box<dyn crate::lexical::query::scorer::Scorer>> {
            Ok(Box::new(self.probe.clone()))
        }
        fn boost(&self) -> f32 {
            1.0
        }
        fn set_boost(&mut self, _boost: f32) {}
        fn description(&self) -> String {
            "ProbeQuery".to_string()
        }
        fn clone_box(&self) -> Box<dyn Query> {
            Box::new(self.clone())
        }
        fn is_empty(&self, _reader: &dyn LexicalIndexReader) -> Result<bool> {
            Ok(self.docs.is_empty())
        }
        fn cost(&self, _reader: &dyn LexicalIndexReader) -> Result<u64> {
            Ok(self.docs.len() as u64)
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// #1855: while the collector has no floor (it only counts, or counts
    /// an exact total), the single-term loop scores every match without
    /// looking a bound up, per document or per batch.
    #[test]
    fn the_regular_loop_reads_no_bound_while_the_collector_has_no_floor() {
        let searcher = create_test_searcher();
        let docs: Vec<u64> = (0..200).collect();

        let query = ProbeQuery::new(docs.clone());
        let probe = query.probe.clone();
        let count = searcher
            .search_with_collector(Box::new(query), CountCollector::new())
            .unwrap();
        assert_eq!(count.total_hits(), 200);
        assert_eq!(probe.reads(), Vec::<u64>::new(), "counting only");

        let query = ProbeQuery::new(docs);
        let probe = query.probe.clone();
        let top = searcher
            .search_with_collector(
                Box::new(query),
                TopDocsCollector::new(10).with_total_hits_threshold(Some(u64::MAX)),
            )
            .unwrap();
        assert_eq!(top.total_hits(), 200);
        assert_eq!(probe.reads(), Vec::<u64>::new(), "an exact total");
    }

    /// #1855: once the top 10 is full the single-term loop looks the bounds
    /// up again, and cuts the search short; it looks none up before.
    #[test]
    fn the_regular_loop_reads_bounds_once_the_collector_has_a_floor() {
        let searcher = create_test_searcher();
        let query = ProbeQuery::new((0..200).collect());
        let probe = query.probe.clone();
        let top = searcher
            .search_with_collector(Box::new(query), TopDocsCollector::new(10))
            .unwrap();

        let reads = probe.reads();
        assert!(!reads.is_empty(), "no bound was looked up");
        assert!(
            reads.iter().all(|&doc_id| doc_id >= 9),
            "a bound was looked up before the top 10 was full: {reads:?}"
        );
        assert!(top.total_hits() < 200, "the search was not cut short");
    }

    /// The words of [`count_fixture`]'s `body` field: `word` and six terms
    /// one edit from it, so that a fuzzy query's top terms are fewer than
    /// the terms it matches.
    const COUNT_WORDS: [&str; 7] = ["word", "ward", "wore", "cord", "lord", "wood", "worm"];

    /// A `LexicalStore` of 120 documents for the count tests of Issue
    /// #1856, committed as one segment or as three, with a filter cache of
    /// `budget` bytes (0 for none).
    ///
    /// Document `i` holds `body` (`COUNT_WORDS[i % 7] alpha{i % 3} beta`),
    /// `title` (`t{i % 5}`), the integer `n` (`i`), the geo point `loc` and
    /// the geo3d point `pos`. Documents 5, 17 (first segment) and 50
    /// (second) are deleted, and document 3 is written again, as
    /// `word alpha2 beta`, in the last segment.
    fn count_fixture(segments: u64, budget: usize) -> crate::lexical::store::LexicalStore {
        use crate::Document;
        use crate::lexical::core::field::{
            FieldOption, Geo3dOption, GeoOption, IntegerOption, TextOption,
        };
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;
        use crate::util::ecef::wgs84_to_ecef;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = LexicalIndexConfig::builder()
            .add_field("body", FieldOption::Text(TextOption::default()))
            .add_field("title", FieldOption::Text(TextOption::default()))
            .add_field("n", FieldOption::Integer(IntegerOption::default()))
            .add_field("loc", FieldOption::Geo(GeoOption::default()))
            .add_field("pos", FieldOption::Geo3d(Geo3dOption::default()))
            .max_filter_cache_memory(budget)
            .build();
        let store = LexicalStore::new(storage, config).unwrap();
        let doc = |i: u64, body: String| {
            let (lat, lon) = (35.0 + (i % 10) as f64 * 0.01, 139.0 + (i % 7) as f64 * 0.01);
            let ecef = wgs84_to_ecef(lat, lon, 0.0);
            Document::builder()
                .add_text("body", body)
                .add_text("title", format!("t{}", i % 5))
                .add_integer("n", i as i64)
                .add_geo("loc", lat, lon)
                .add_geo_ecef("pos", ecef.x, ecef.y, ecef.z)
                .build()
        };
        let per_segment = 120 / segments;
        for i in 0..120u64 {
            let body = format!("{} alpha{} beta", COUNT_WORDS[(i % 7) as usize], i % 3);
            store.upsert_document(i, doc(i, body)).unwrap();
            if i + 1 == 120 {
                store
                    .upsert_document(3, doc(3, "word alpha2 beta".to_string()))
                    .unwrap();
            }
            if (i + 1) % per_segment == 0 {
                store.commit().unwrap();
            }
        }
        for id in [5u64, 17, 50] {
            store.delete_document_by_internal_id(id).unwrap();
        }
        store.commit().unwrap();
        store
    }

    /// The queries of the count tests of Issue #1856, one of each kind
    /// `count` serves, over [`count_fixture`]'s fields.
    fn count_queries() -> Vec<(&'static str, Box<dyn Query>)> {
        use crate::data::GeoPoint;
        use crate::lexical::core::field::NumericType;
        use crate::lexical::query::advanced_query::{
            AdvancedQuery, MultiFieldQuery, MultiFieldQueryType,
        };
        use crate::lexical::query::constant_score::ConstantScoreQuery;
        use crate::lexical::query::fuzzy::FuzzyQuery;
        use crate::lexical::query::geo::GeoDistanceQuery;
        use crate::lexical::query::geo3d::Geo3dNearestQuery;
        use crate::lexical::query::multi_term::RewriteMethod;
        use crate::lexical::query::phrase::PhraseQuery;
        use crate::lexical::query::prefix::PrefixQuery;
        use crate::lexical::query::range::NumericRangeQuery;
        use crate::lexical::query::span::{SpanNearQuery, SpanQueryWrapper, SpanTermQuery};
        use crate::lexical::query::synonym::SynonymQuery;
        use crate::lexical::query::wildcard::WildcardQuery;
        use crate::util::ecef::wgs84_to_ecef;

        let term = |t: &str| -> Box<dyn Query> { Box::new(TermQuery::new("body", t)) };
        let range = || -> Box<dyn Query> {
            Box::new(NumericRangeQuery::new(
                "n",
                NumericType::Integer,
                Some(10.0),
                Some(90.0),
                true,
                false,
            ))
        };
        let top_one = RewriteMethod::TopTermsScoring { max_expansions: 1 };
        vec![
            ("term", term("word")),
            (
                "or",
                Box::new(
                    BooleanQueryBuilder::new()
                        .should(term("word"))
                        .should(term("ward"))
                        .build(),
                ),
            ),
            (
                "and",
                Box::new(
                    BooleanQueryBuilder::new()
                        .must(term("word"))
                        .must(term("alpha0"))
                        .build(),
                ),
            ),
            (
                "must_not",
                Box::new(
                    BooleanQueryBuilder::new()
                        .must(term("beta"))
                        .must_not(term("word"))
                        .build(),
                ),
            ),
            (
                "must_not_only",
                Box::new(BooleanQueryBuilder::new().must_not(term("word")).build()),
            ),
            (
                "filter",
                Box::new(
                    BooleanQueryBuilder::new()
                        .must(term("beta"))
                        .filter(term("alpha1"))
                        .build(),
                ),
            ),
            (
                "minimum_should_match",
                Box::new(
                    BooleanQueryBuilder::new()
                        .should(term("word"))
                        .should(term("ward"))
                        .should(term("alpha0"))
                        .minimum_should_match(2)
                        .build(),
                ),
            ),
            (
                "phrase",
                Box::new(PhraseQuery::new(
                    "body",
                    vec!["word".to_string(), "alpha0".to_string()],
                )),
            ),
            (
                "fuzzy",
                Box::new(FuzzyQuery::new("body", "word").max_expansions(2)),
            ),
            (
                "prefix",
                Box::new(PrefixQuery::new("body", "wo").with_rewrite_method(top_one)),
            ),
            (
                "wildcard",
                Box::new(
                    WildcardQuery::new("body", "w?r?")
                        .unwrap()
                        .with_rewrite_method(top_one),
                ),
            ),
            (
                "synonym",
                Box::new(SynonymQuery::new("body", vec!["word", "ward"])),
            ),
            ("numeric_range", range()),
            (
                "geo_distance",
                Box::new(GeoDistanceQuery::new(
                    "loc",
                    GeoPoint::new(35.0, 139.0),
                    3_000.0,
                )),
            ),
            (
                "span",
                Box::new(SpanQueryWrapper::new(Box::new(SpanNearQuery::new(
                    "body",
                    vec![
                        Box::new(SpanTermQuery::new("body", "word")),
                        Box::new(SpanTermQuery::new("body", "beta")),
                    ],
                    2,
                    true,
                )))),
            ),
            (
                "constant_score",
                Box::new(ConstantScoreQuery::new(term("alpha2"))),
            ),
            (
                "constant_score_boost_0_must",
                Box::new(
                    BooleanQueryBuilder::new()
                        .must(Box::new(
                            ConstantScoreQuery::new(term("alpha2")).with_boost(0.0),
                        ))
                        .should(term("word"))
                        .build(),
                ),
            ),
            (
                "advanced",
                Box::new(
                    AdvancedQuery::new(term("beta"))
                        .with_filter(term("alpha0"))
                        .with_negative_filter(term("word"))
                        .with_post_filter(range()),
                ),
            ),
            (
                "multi_field",
                Box::new(
                    MultiFieldQuery::new("word".to_string())
                        .add_field("body".to_string(), 1.0)
                        .add_field("title".to_string(), 1.0),
                ),
            ),
            (
                "multi_field_combined",
                Box::new(
                    MultiFieldQuery::new("word".to_string())
                        .add_field("body".to_string(), 1.0)
                        .add_field("title".to_string(), 2.0)
                        .query_type(MultiFieldQueryType::CombinedFields),
                ),
            ),
            (
                "geo3d_nearest",
                Box::new(Geo3dNearestQuery::new(
                    "pos",
                    wgs84_to_ecef(35.0, 139.0, 0.0),
                    5,
                )),
            ),
        ]
    }

    /// #1856: `count` counts what the scoring `CountCollector` path counts,
    /// for every kind of query it serves, on one segment and on three,
    /// with deletions, a document written again in a later segment, and
    /// the filter cache on and off.
    #[test]
    fn count_matches_the_scored_count_of_every_kind_of_query() {
        let mut wrong = Vec::new();
        for (segments, budget) in [(1u64, FILTER_CACHE), (3, FILTER_CACHE), (3, 0)] {
            let store = count_fixture(segments, budget);
            let reader = store.reader_for_tests().unwrap();
            let held = reader
                .as_any()
                .downcast_ref::<InvertedIndexReader>()
                .unwrap()
                .segment_count() as u64;
            assert_eq!(held, segments, "the fixture's segments");
            let searcher = InvertedIndexSearcher::from_arc(reader);
            for ((name, query), (_, again)) in count_queries().into_iter().zip(count_queries()) {
                let counted = searcher.count(LexicalSearchRequest::new(query)).unwrap();
                let scored = searcher
                    .search_with_collector(again, CountCollector::new())
                    .unwrap()
                    .total_hits();
                if counted != scored || counted == 0 {
                    wrong.push(format!(
                        "{name} on {segments} segments, cache {budget}: \
                         count {counted}, scored {scored}"
                    ));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// A query that matches every live document of the reader it runs on,
    /// whose scorer is an error unless it was made with [`Self::scored`], and
    /// that records, for each matcher it builds, whether the reader was a
    /// segment's view: for the count tests of Issue #1856 and the search
    /// tests of Issue #1869. Its clones share the record. It has no cache
    /// key, so a filter clause holding it builds its matcher too.
    #[derive(Debug, Clone)]
    struct RecordingQuery {
        by_segment: bool,
        score: Option<f32>,
        views: Arc<std::sync::Mutex<Vec<bool>>>,
    }

    impl RecordingQuery {
        fn new(by_segment: bool) -> Self {
            RecordingQuery {
                by_segment,
                score: None,
                views: Arc::default(),
            }
        }

        /// One that scores every match 1.0, so that a search can run it.
        fn scored(by_segment: bool) -> Self {
            RecordingQuery {
                score: Some(1.0),
                ..Self::new(by_segment)
            }
        }

        /// For each matcher built so far, whether its reader was a view.
        fn views(&self) -> Vec<bool> {
            self.views.lock().unwrap().clone()
        }
    }

    impl Query for RecordingQuery {
        fn matcher(
            &self,
            reader: &dyn LexicalIndexReader,
        ) -> Result<Box<dyn crate::lexical::query::matcher::Matcher>> {
            self.views
                .lock()
                .unwrap()
                .push(reader.as_any().is::<PerSegmentReaderView>());
            Ok(Box::new(
                crate::lexical::query::matcher::PreComputedMatcher::new(reader.live_doc_ids()?),
            ))
        }
        fn scorer(
            &self,
            _reader: &dyn LexicalIndexReader,
        ) -> Result<Box<dyn crate::lexical::query::scorer::Scorer>> {
            match self.score {
                Some(score) => Ok(Box::new(
                    crate::lexical::query::scorer::ConstantScorer::new(score),
                )),
                None => Err(LaurusError::invalid_argument(
                    "RecordingQuery is never scored",
                )),
            }
        }
        fn boost(&self) -> f32 {
            1.0
        }
        fn set_boost(&mut self, _boost: f32) {}
        fn description(&self) -> String {
            "RecordingQuery".to_string()
        }
        fn clone_box(&self) -> Box<dyn Query> {
            Box::new(self.clone())
        }
        fn is_empty(&self, _reader: &dyn LexicalIndexReader) -> Result<bool> {
            Ok(false)
        }
        fn cost(&self, _reader: &dyn LexicalIndexReader) -> Result<u64> {
            Ok(0)
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn matches_by_segment(&self) -> bool {
            self.by_segment
        }
    }

    /// #1856: without a threshold, `count` builds no scorer. A query whose
    /// scorer is an error counts every live document on one segment and on
    /// three, with a `min_score` of 0 or NaN; with a positive one, which
    /// scores every match, the error is returned.
    #[test]
    fn count_without_a_threshold_builds_no_scorer() {
        let mut wrong = Vec::new();
        for segments in [1usize, 3] {
            let searcher = populated_searcher(segments);
            let total = 200 * segments as u64;
            for min_score in [0.0f32, f32::NAN] {
                let request = LexicalSearchRequest::new(Box::new(RecordingQuery::new(true)))
                    .min_score(min_score);
                match searcher.count(request) {
                    Ok(counted) if counted == total => {}
                    other => wrong.push(format!(
                        "{segments} segments, min_score {min_score}: {other:?}, \
                         expected Ok({total})"
                    )),
                }
            }
            let request =
                LexicalSearchRequest::new(Box::new(RecordingQuery::new(true))).min_score(0.5);
            if let Ok(counted) = searcher.count(request) {
                wrong.push(format!(
                    "{segments} segments, min_score 0.5: Ok({counted}), expected the scorer's error"
                ));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// #1856: `count` counts a query that matches by segment on each
    /// segment's view, and on the whole reader a query that does not, one
    /// that holds such a query in any clause, wrapper or filter, and any
    /// query on one segment. `Geo3dNearestQuery`, which does not match by
    /// segment, counts its `k` over three segments, alone and excluded, with
    /// the filter cache on and off.
    #[test]
    fn count_runs_per_segment_only_when_the_query_matches_by_segment() {
        use crate::lexical::query::geo3d::Geo3dNearestQuery;
        use crate::util::ecef::wgs84_to_ecef;

        let mut wrong = Vec::new();
        let three = populated_searcher(3);
        let one = populated_searcher(1);
        let views = |searcher: &InvertedIndexSearcher, by_segment: bool| {
            let recording = RecordingQuery::new(by_segment);
            searcher
                .count(LexicalSearchRequest::new(Box::new(recording.clone())))
                .unwrap();
            recording.views()
        };
        for (what, got, expected) in [
            (
                "matching by segment, 3 segments",
                views(&three, true),
                vec![true; 3],
            ),
            (
                "not matching by segment, 3 segments",
                views(&three, false),
                vec![false],
            ),
            (
                "matching by segment, 1 segment",
                views(&one, true),
                vec![false],
            ),
        ] {
            if got != expected {
                wrong.push(format!("{what}: views {got:?}, expected {expected:?}"));
            }
        }

        let holders = query_holders();
        for (name, wrap) in &holders {
            let recording = RecordingQuery::new(false);
            three
                .count(LexicalSearchRequest::new(wrap(Box::new(recording.clone()))))
                .unwrap();
            let got = recording.views();
            if got.is_empty() || got.contains(&true) {
                wrong.push(format!(
                    "{name} holding a query that does not: views {got:?}"
                ));
            }
        }

        for budget in [FILTER_CACHE, 0] {
            let store = count_fixture(3, budget);
            let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());
            let nearest = || -> Box<dyn Query> {
                Box::new(Geo3dNearestQuery::new(
                    "pos",
                    wgs84_to_ecef(35.0, 139.0, 0.0),
                    5,
                ))
            };
            let count =
                |query: Box<dyn Query>| searcher.count(LexicalSearchRequest::new(query)).unwrap();
            let all = count(Box::new(TermQuery::new("body", "beta")));
            let near = count(nearest());
            let rest = count(Box::new(
                BooleanQueryBuilder::new()
                    .should(Box::new(TermQuery::new("body", "beta")))
                    .must_not(nearest())
                    .build(),
            ));
            if near != 5 || rest + 5 != all {
                wrong.push(format!(
                    "Geo3dNearestQuery k = 5, cache {budget}: alone {near}, excluded from \
                     {all}: {rest}"
                ));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// A query that holds another, as `QueryHolder` builds it.
    type QueryHolder = Box<dyn Fn(Box<dyn Query>) -> Box<dyn Query>>;

    /// Each kind of query that holds others, by name: a `BooleanQuery` with
    /// the held query as a clause of each occur beside a term on `content`, a
    /// `ConstantScoreQuery`, and an `AdvancedQuery` with it as the core and
    /// as each kind of filter. For the tests of Issues #1856 and #1869.
    fn query_holders() -> Vec<(&'static str, QueryHolder)> {
        use crate::lexical::query::AdvancedQuery;
        use crate::lexical::query::constant_score::ConstantScoreQuery;

        let term = || -> Box<dyn Query> { Box::new(TermQuery::new("content", "hello")) };
        vec![
            (
                "Boolean Should",
                Box::new(move |q| {
                    Box::new(BooleanQueryBuilder::new().should(term()).should(q).build())
                }),
            ),
            (
                "Boolean Must",
                Box::new(move |q| {
                    Box::new(BooleanQueryBuilder::new().should(term()).must(q).build())
                }),
            ),
            (
                "Boolean Filter",
                Box::new(move |q| {
                    Box::new(BooleanQueryBuilder::new().should(term()).filter(q).build())
                }),
            ),
            (
                "Boolean MustNot",
                Box::new(move |q| {
                    Box::new(
                        BooleanQueryBuilder::new()
                            .should(term())
                            .must_not(q)
                            .build(),
                    )
                }),
            ),
            (
                "ConstantScoreQuery",
                Box::new(|q| Box::new(ConstantScoreQuery::new(q))),
            ),
            (
                "AdvancedQuery core",
                Box::new(|q| Box::new(AdvancedQuery::new(q))),
            ),
            (
                "AdvancedQuery filter",
                Box::new(move |q| Box::new(AdvancedQuery::new(term()).with_filter(q))),
            ),
            (
                "AdvancedQuery negative filter",
                Box::new(move |q| Box::new(AdvancedQuery::new(term()).with_negative_filter(q))),
            ),
            (
                "AdvancedQuery post filter",
                Box::new(move |q| Box::new(AdvancedQuery::new(term()).with_post_filter(q))),
            ),
        ]
    }

    /// #1856: a match whose score is NaN is counted without a threshold, as
    /// a search's exact total counts it. The query is a `BooleanQuery` of
    /// boost 0 over two constant-score clauses of boost `f32::MAX`: their
    /// sum overflows to infinity, and infinity times 0 is NaN.
    #[test]
    fn count_counts_a_match_whose_score_is_nan() {
        use crate::lexical::query::constant_score::ConstantScoreQuery;

        let query = || -> Box<dyn Query> {
            let huge = || -> Box<dyn Query> {
                Box::new(
                    ConstantScoreQuery::new(Box::new(TermQuery::new("content", "hello")))
                        .with_boost(f32::MAX),
                )
            };
            Box::new(
                BooleanQueryBuilder::new()
                    .should(huge())
                    .should(huge())
                    .build()
                    .with_boost(0.0),
            )
        };
        let mut wrong = Vec::new();
        for segments in [1usize, 3] {
            let searcher = populated_searcher(segments);
            let total = 200 * segments as u64;
            let searched = searcher
                .search_with_collector(
                    query(),
                    TopDocsCollector::new(3).with_total_hits_threshold(Some(u64::MAX)),
                )
                .unwrap();
            if !searched.results().iter().all(|hit| hit.score.is_nan()) {
                wrong.push(format!("{segments} segments: the scores are not NaN"));
            }
            if searched.total_hits() != total {
                wrong.push(format!(
                    "{segments} segments: the search's exact total is {}, expected {total}",
                    searched.total_hits()
                ));
            }
            for min_score in [0.0f32, f32::NAN] {
                let counted = searcher
                    .count(LexicalSearchRequest::new(query()).min_score(min_score))
                    .unwrap();
                if counted != total {
                    wrong.push(format!(
                        "{segments} segments, min_score {min_score}: counted {counted}, \
                         expected {total}"
                    ));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    // ---- Geo3dNearestQuery over several segments, Issue #1869 -----------

    /// The store of the tests of Issue #1869: 18 documents whose points lie
    /// on the meridian of the center, document `i` at `i` thousandths of a
    /// degree north of it, so that no two are equally far, each with a
    /// number `n` that orders them otherwise and the text `alpha` followed
    /// by 0, 4 or 8 words `pad`, as `i % 3` is 0, 1 or 2.
    ///
    /// Spread, document `i` goes to segment `i % 3`, so that the index's
    /// nearest points are spread over the three segments, each segment
    /// holds six, and each segment's average length of `body` differs from
    /// the index's. Document 1 is then deleted, and document 7 written again,
    /// half a thousandth north of the center, in a fourth segment: the
    /// index's five nearest live points are documents 0, 7, 2, 3 and 4. Not
    /// spread, the same live documents are in one segment.
    fn nearest_fixture(spread: bool, budget: usize) -> crate::lexical::store::LexicalStore {
        use crate::Document;
        use crate::lexical::core::field::{
            FieldOption, Geo3dOption, GeoOption, IntegerOption, TextOption,
        };
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;
        use crate::util::ecef::wgs84_to_ecef;

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = LexicalIndexConfig::builder()
            .add_field("body", FieldOption::Text(TextOption::default()))
            .add_field("n", FieldOption::Integer(IntegerOption::default()))
            .add_field("loc", FieldOption::Geo(GeoOption::default()))
            .add_field("pos", FieldOption::Geo3d(Geo3dOption::default()))
            .max_filter_cache_memory(budget)
            .build();
        let store = LexicalStore::new(storage, config).unwrap();
        let doc = |i: u64, north: f64| {
            let ecef = wgs84_to_ecef(35.0 + north, 139.0, 0.0);
            Document::builder()
                .add_text(
                    "body",
                    format!("alpha{}", " pad".repeat(4 * (i % 3) as usize)),
                )
                .add_integer("n", ((i * 7) % 18) as i64)
                .add_geo("loc", 35.0 + north, 139.0)
                .add_geo_ecef("pos", ecef.x, ecef.y, ecef.z)
                .build()
        };
        let first = |i: u64| doc(i, i as f64 * 0.001);
        let moved = || doc(7, 0.0005);
        if spread {
            for segment in 0..3u64 {
                for i in (segment..18).step_by(3) {
                    store.upsert_document(i, first(i)).unwrap();
                }
                store.commit().unwrap();
            }
            store.delete_document_by_internal_id(1).unwrap();
            store.upsert_document(7, moved()).unwrap();
            store.commit().unwrap();
        } else {
            for i in (0..18u64).filter(|&i| i != 1) {
                let document = if i == 7 { moved() } else { first(i) };
                store.upsert_document(i, document).unwrap();
            }
            store.commit().unwrap();
        }
        store
    }

    /// Issue #1869: over four segments, a `Geo3dNearestQuery` finds what it
    /// finds on one segment, the index's `k` nearest with the scores of their
    /// distances, alone and as each kind of clause: the same hits in
    /// the same order, the same scores where they are the nearest query's
    /// own, and the same exact total and count. In score order and in field
    /// order both ways, with `parallel` off and on, with and without a
    /// timeout (two ways into a field-ordered search), with the filter cache
    /// on and off, and with 20 hits and an exact total or 3 hits and no
    /// total, which lets the search prune. Each segment used to keep and
    /// score its own `k`. Over four segments, `parallel` changes nothing,
    /// though each segment's average length of `body` differs from the
    /// index's: such a query runs on the whole reader either way. Beside a
    /// clause that not every document matches, the `k` are of those that do,
    /// in every one of these ways (Issue #2142), which the `Geo` field's
    /// query shares.
    #[test]
    fn a_nearest_query_finds_the_index_k_nearest_over_several_segments() {
        use crate::data::GeoPoint;
        use crate::lexical::query::geo::GeoNearestQuery;
        use crate::lexical::query::geo3d::Geo3dNearestQuery;
        use crate::util::ecef::wgs84_to_ecef;

        fn nearest() -> Box<dyn Query> {
            Box::new(Geo3dNearestQuery::new(
                "pos",
                wgs84_to_ecef(35.0, 139.0, 0.0),
                5,
            ))
        }
        fn nearest_2d() -> Box<dyn Query> {
            let center = GeoPoint::new(35.0, 139.0);
            Box::new(GeoNearestQuery::new("loc", center, 5))
        }
        fn alpha() -> Box<dyn Query> {
            Box::new(TermQuery::new("body", "alpha"))
        }
        fn pad() -> Box<dyn Query> {
            Box::new(TermQuery::new("body", "pad"))
        }
        fn must() -> Box<dyn Query> {
            Box::new(
                BooleanQueryBuilder::new()
                    .must(alpha())
                    .must(nearest())
                    .build(),
            )
        }
        fn should() -> Box<dyn Query> {
            Box::new(
                BooleanQueryBuilder::new()
                    .should(alpha())
                    .should(nearest())
                    .build(),
            )
        }
        fn filter() -> Box<dyn Query> {
            Box::new(
                BooleanQueryBuilder::new()
                    .must(alpha())
                    .filter(nearest())
                    .build(),
            )
        }
        fn must_not() -> Box<dyn Query> {
            Box::new(
                BooleanQueryBuilder::new()
                    .must(alpha())
                    .must_not(nearest())
                    .build(),
            )
        }
        fn either_not() -> Box<dyn Query> {
            Box::new(
                BooleanQueryBuilder::new()
                    .should(alpha())
                    .should(pad())
                    .must_not(nearest())
                    .build(),
            )
        }
        fn of_pad() -> Box<dyn Query> {
            Box::new(
                BooleanQueryBuilder::new()
                    .filter(pad())
                    .must(nearest())
                    .build(),
            )
        }
        fn of_no_pad() -> Box<dyn Query> {
            Box::new(
                BooleanQueryBuilder::new()
                    .must(nearest_2d())
                    .must_not(pad())
                    .build(),
            )
        }
        // Each query, and whether its scores are the nearest query's alone,
        // which the two stores give alike. A term's score is not compared:
        // the stores hold different deleted documents. Where they are, its
        // hits in score order.
        type MakeQuery = fn() -> Box<dyn Query>;
        let queries: [(&str, MakeQuery, Option<[u64; 5]>); 9] = [
            ("alone", nearest, Some([0, 7, 2, 3, 4])),
            ("2d alone", nearest_2d, Some([0, 7, 2, 3, 4])),
            ("of_pad", of_pad, Some([7, 2, 4, 5, 8])),
            ("of_no_pad", of_no_pad, Some([0, 3, 6, 9, 12])),
            ("must", must, None),
            ("should", should, None),
            ("filter", filter, None),
            ("must_not", must_not, None),
            ("either_not", either_not, None),
        ];
        let ids = |r: &LexicalSearchResults| r.hits.iter().map(|h| h.doc_id).collect::<Vec<_>>();
        let scores =
            |r: &LexicalSearchResults| r.hits.iter().map(|h| h.score.to_bits()).collect::<Vec<_>>();
        let total = |r: &LexicalSearchResults| r.total_hits.as_ref().map(|t| t.value);

        let mut wrong = Vec::new();
        for budget in [FILTER_CACHE, 0] {
            let searchers = [true, false].map(|spread| {
                let reader = nearest_fixture(spread, budget).reader_for_tests().unwrap();
                InvertedIndexSearcher::from_arc(reader)
            });
            let segments = searchers.each_ref().map(|s| {
                s.reader
                    .as_any()
                    .downcast_ref::<InvertedIndexReader>()
                    .unwrap()
                    .segment_count()
            });
            assert_eq!(segments, [4, 1], "the segments of the two stores");
            let shapes = [(20, TrackTotalHits::Exact), (3, TrackTotalHits::Disabled)];
            for (name, query, own_hits) in queries {
                for timeout in [false, true] {
                    for order in ["score", "n asc", "n desc"] {
                        for (limit, track) in shapes {
                            let request = |parallel: bool| {
                                let mut request = LexicalSearchRequest::new(query())
                                    .limit(limit)
                                    .parallel(parallel)
                                    .track_total_hits(track);
                                if timeout {
                                    request = request.timeout_ms(60_000);
                                }
                                match order {
                                    "n asc" => request.sort_by_field_asc("n"),
                                    "n desc" => request.sort_by_field_desc("n"),
                                    _ => request,
                                }
                            };
                            // By `parallel` off and on: the four segments' and
                            // the one segment's results.
                            let results = [false, true].map(|parallel| {
                                searchers
                                    .each_ref()
                                    .map(|s| s.search(request(parallel)).unwrap())
                            });
                            let label = format!(
                                "{name}, {order}, {limit} hits, timeout {timeout}, \
                                 cache {budget}"
                            );
                            for (parallel, [got, want]) in [false, true].into_iter().zip(&results) {
                                let label = format!("{label}, parallel {parallel}");
                                if let Some(expected) = own_hits
                                    && order == "score"
                                    && ids(want) != expected[..limit.min(5)]
                                {
                                    wrong.push(format!(
                                        "{label}: one segment gives {:?}, expected \
                                         {expected:?}",
                                        ids(want)
                                    ));
                                }
                                if ids(got) != ids(want) {
                                    wrong.push(format!(
                                        "{label}: hits {:?}, on one segment {:?}",
                                        ids(got),
                                        ids(want)
                                    ));
                                } else if own_hits.is_some() && scores(got) != scores(want) {
                                    wrong.push(format!(
                                        "{label}: scores {:?}, on one segment {:?}",
                                        got.hits.iter().map(|h| h.score).collect::<Vec<_>>(),
                                        want.hits.iter().map(|h| h.score).collect::<Vec<_>>()
                                    ));
                                }
                                if total(got) != total(want) {
                                    wrong.push(format!(
                                        "{label}: total {:?}, on one segment {:?}",
                                        total(got),
                                        total(want)
                                    ));
                                }
                            }
                            let [off, on] = [&results[0][0], &results[1][0]];
                            if ids(off) != ids(on) || scores(off) != scores(on) {
                                wrong.push(format!(
                                    "{label}: over four segments, parallel gives {:?}, \
                                     serial {:?}",
                                    on.hits
                                        .iter()
                                        .map(|h| (h.doc_id, h.score))
                                        .collect::<Vec<_>>(),
                                    off.hits
                                        .iter()
                                        .map(|h| (h.doc_id, h.score))
                                        .collect::<Vec<_>>()
                                ));
                            }
                        }
                    }
                }
                let [got, want] = searchers
                    .each_ref()
                    .map(|s| s.count(LexicalSearchRequest::new(query())).unwrap());
                let searched = searchers[0]
                    .search(
                        LexicalSearchRequest::new(query())
                            .limit(20)
                            .track_total_hits(TrackTotalHits::Exact),
                    )
                    .unwrap();
                if got != want || Some(got) != total(&searched) {
                    wrong.push(format!(
                        "{name}, cache {budget}: count {got}, on one segment {want}, \
                         searched {:?}",
                        total(&searched)
                    ));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1869: a score-ordered or field-ordered search over three
    /// segments runs a query that does not match by segment on the whole
    /// reader, never on a segment's view, alone and held by each kind of
    /// query, searched in parallel or not, as `count` runs it (Issue #1856).
    /// The same query that matches by segment, alone, runs on the views.
    #[test]
    fn a_search_runs_a_query_on_the_views_only_when_it_matches_by_segment() {
        let three = populated_searcher(3);
        let mut holders = query_holders();
        holders.push(("alone", Box::new(|q| q)));
        let mut wrong = Vec::new();
        for by_segment in [true, false] {
            for (name, wrap) in &holders {
                if by_segment && *name != "alone" {
                    continue;
                }
                for parallel in [false, true] {
                    for order in ["score", "field"] {
                        let recording = RecordingQuery::scored(by_segment);
                        let mut request =
                            LexicalSearchRequest::new(wrap(Box::new(recording.clone())))
                                .limit(10)
                                .parallel(parallel);
                        if order == "field" {
                            request = request.sort_by_field_asc("content");
                        }
                        three.search(request).unwrap();
                        let views = recording.views();
                        if views.is_empty() || views.iter().any(|&view| view != by_segment) {
                            wrong.push(format!(
                                "{name}, matches by segment {by_segment}, {order} order, \
                                 parallel {parallel}: views {views:?}"
                            ));
                        }
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// The segments of the drain tests of Issue #1884, and the threads of
    /// the pool they search in: one for each segment, so that the segments
    /// of a fanned-out search reach the filter cache at once.
    const DRAIN_SEGMENTS: u64 = 8;

    /// How long a drain of [`DrainCountingQuery`] waits, at most, for a
    /// segment to match the filter itself.
    const DRAIN_WAIT: Duration = Duration::from_secs(10);

    /// A filter for the drain tests of Issue #1884: `body:alpha2` under a key
    /// of its own. It counts the matchers it builds on the whole reader,
    /// which are the filter cache's drains, and on a segment's view, which
    /// match the filter on that segment alone. Each matcher on the whole
    /// reader first waits, up to `wait`, until a view has built one, so that
    /// on a fanned-out search the drain is still running when the other
    /// segments reach the cache. Those must match the filter themselves: if
    /// they waited for the set instead, the drain would wait out `wait` with
    /// no view built. With `fail_first`, the first matcher on the whole
    /// reader fails after its wait. Its clones share the counts.
    #[derive(Debug, Clone)]
    struct DrainCountingQuery {
        inner: Arc<dyn Query>,
        wait: Duration,
        fail_first: Arc<std::sync::atomic::AtomicBool>,
        whole: Arc<std::sync::atomic::AtomicUsize>,
        views: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl DrainCountingQuery {
        fn new(wait: Duration, fail_first: bool) -> Self {
            DrainCountingQuery {
                inner: Arc::new(TermQuery::new("body", "alpha2")),
                wait,
                fail_first: Arc::new(fail_first.into()),
                whole: Arc::default(),
                views: Arc::default(),
            }
        }

        /// The matchers built so far on the whole reader and on a view.
        fn built(&self) -> (u64, u64) {
            use std::sync::atomic::Ordering::SeqCst;
            (
                self.whole.load(SeqCst) as u64,
                self.views.load(SeqCst) as u64,
            )
        }
    }

    impl Query for DrainCountingQuery {
        fn matcher(
            &self,
            reader: &dyn LexicalIndexReader,
        ) -> Result<Box<dyn crate::lexical::query::matcher::Matcher>> {
            use std::sync::atomic::Ordering::SeqCst;
            if reader.as_any().is::<PerSegmentReaderView>() {
                self.views.fetch_add(1, SeqCst);
            } else {
                self.whole.fetch_add(1, SeqCst);
                let started = std::time::Instant::now();
                while self.views.load(SeqCst) == 0 && started.elapsed() < self.wait {
                    std::thread::sleep(Duration::from_millis(1));
                }
                if self.fail_first.swap(false, SeqCst) {
                    return Err(LaurusError::internal("DrainCountingQuery fails this drain"));
                }
            }
            self.inner.matcher(reader)
        }
        fn scorer(
            &self,
            reader: &dyn LexicalIndexReader,
        ) -> Result<Box<dyn crate::lexical::query::scorer::Scorer>> {
            self.inner.scorer(reader)
        }
        fn boost(&self) -> f32 {
            1.0
        }
        fn set_boost(&mut self, _boost: f32) {}
        fn description(&self) -> String {
            "DrainCountingQuery".to_string()
        }
        fn clone_box(&self) -> Box<dyn Query> {
            Box::new(self.clone())
        }
        fn is_empty(&self, reader: &dyn LexicalIndexReader) -> Result<bool> {
            self.inner.is_empty(reader)
        }
        fn cost(&self, reader: &dyn LexicalIndexReader) -> Result<u64> {
            self.inner.cost(reader)
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn cache_key(&self) -> Option<String> {
            Some("DrainCountingQuery".to_string())
        }
    }

    /// `beta` filtered by `filter` over `store`, asking for every document,
    /// run on a pool of [`DRAIN_SEGMENTS`] threads that no other search has a
    /// share of; the ids of its hits, in order.
    fn drain_search(
        store: &crate::lexical::store::LexicalStore,
        filter: &DrainCountingQuery,
    ) -> Result<Vec<u64>> {
        let request = LexicalSearchRequest::new(Box::new(
            BooleanQueryBuilder::new()
                .must(Box::new(TermQuery::new("body", "beta")))
                .filter(Box::new(filter.clone()))
                .build(),
        ))
        .limit(200);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(DRAIN_SEGMENTS as usize)
            .build()
            .unwrap();
        let results = pool.install(|| with_own_count(|| store.search(request)))?;
        let mut ids: Vec<u64> = results.hits.iter().map(|hit| hit.doc_id).collect();
        ids.sort_unstable();
        Ok(ids)
    }

    /// The hits [`drain_search`] gives over [`count_fixture`] of
    /// [`DRAIN_SEGMENTS`] segments: the documents with `alpha2`, which are
    /// those with an `i % 3` of 2 but the deleted 5, 17 and 50, and document
    /// 3, written again with `alpha2` in the last segment. Checked with the
    /// filter cache off, where every segment matches the filter itself.
    fn expected_drain_hits() -> Vec<u64> {
        let mut expected: Vec<u64> = (0..120u64)
            .filter(|i| i % 3 == 2 && ![5, 17, 50].contains(i))
            .chain([3])
            .collect();
        expected.sort_unstable();
        let uncached = count_fixture(DRAIN_SEGMENTS, 0);
        let filter = DrainCountingQuery::new(DRAIN_WAIT, false);
        assert_eq!(drain_search(&uncached, &filter).unwrap(), expected);
        assert_eq!(
            filter.built(),
            (0, DRAIN_SEGMENTS),
            "without the cache, every segment matches the filter itself"
        );
        expected
    }

    /// #1884: on the first run of a fanned-out search, the filter cache has
    /// one segment drain a missing filter on the whole reader. The others,
    /// which reach the cache while the set is being computed, match the
    /// filter on their own segment without waiting for the set, so that the
    /// search mixes segments that take their share of the set with segments
    /// that match the filter themselves, over deleted documents and one
    /// written again. The hits are those of the same search without the
    /// cache, and the second run reads the cached set without building a
    /// matcher.
    #[test]
    fn a_fanned_out_search_drains_a_missing_filter_once() {
        let expected = expected_drain_hits();
        let store = count_fixture(DRAIN_SEGMENTS, FILTER_CACHE);
        let filter = DrainCountingQuery::new(DRAIN_WAIT, false);

        assert_eq!(drain_search(&store, &filter).unwrap(), expected);
        let (whole, views) = filter.built();
        assert_eq!(
            whole, 1,
            "the first search drained the filter {whole} times on the whole reader"
        );
        assert!(
            (1..DRAIN_SEGMENTS).contains(&views),
            "{views} segments matched the filter themselves; none means that \
             they waited for the set"
        );

        assert_eq!(drain_search(&store, &filter).unwrap(), expected);
        assert_eq!(
            filter.built(),
            (whole, views),
            "the second search built a matcher instead of reading the cached set"
        );
    }

    /// #1884: a drain that fails releases the filter's key. The fanned-out
    /// search whose drain failed returns the error. The key is then free, so
    /// a later lookup claims it again and caches the set, by the end of the
    /// second search at the latest; the third search reads the set without
    /// building a matcher.
    #[test]
    fn a_failed_drain_leaves_the_filter_to_the_next_search() {
        let expected = expected_drain_hits();
        let store = count_fixture(DRAIN_SEGMENTS, FILTER_CACHE);
        let filter = DrainCountingQuery::new(DRAIN_WAIT, true);

        let failed = drain_search(&store, &filter);
        assert!(failed.is_err(), "the drain failed, yet: {failed:?}");
        assert_eq!(drain_search(&store, &filter).unwrap(), expected);
        let built = filter.built();
        assert_eq!(drain_search(&store, &filter).unwrap(), expected);
        assert_eq!(
            filter.built(),
            built,
            "the third search built a matcher instead of reading the cached set"
        );
    }

    /// #2101: a filter whose set does not fit in the filter cache's budget is
    /// drained on the whole reader once, to find that out. From then on, every
    /// segment matches it on its own documents, as without the cache. The
    /// caller that asks for the set itself still gets it.
    #[test]
    fn a_filter_that_does_not_fit_is_not_drained_again() {
        let expected = expected_drain_hits();
        let store = count_fixture(DRAIN_SEGMENTS, TOO_SMALL);
        let filter = DrainCountingQuery::new(DRAIN_WAIT, false);

        assert_eq!(drain_search(&store, &filter).unwrap(), expected);
        let (whole, views) = filter.built();
        assert_eq!(whole, 1, "drains of the first search");
        for search in 1..=2 {
            assert_eq!(drain_search(&store, &filter).unwrap(), expected);
            assert_eq!(
                filter.built(),
                (whole, views + search * DRAIN_SEGMENTS),
                "later search {search}: every segment matches the filter itself"
            );
        }

        let reader = store.reader_for_tests().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        for _ in 0..2 {
            let set = inverted.matching_doc_ids(&filter).unwrap();
            assert_eq!(set.iter().collect::<Vec<u64>>(), expected);
        }
        let stats = inverted.query_cache_stats();
        assert_eq!((stats.hits, stats.misses), (0, 2), "{stats:?}");
        assert!(
            (1..=TOO_SMALL).contains(&stats.memory_usage),
            "only the key is held: {stats:?}"
        );
    }

    /// #2101: with a budget that not even the filter's key fits in, no segment
    /// drains the filter on the whole reader, as without the cache.
    #[test]
    fn a_filter_whose_key_does_not_fit_is_not_drained() {
        let expected = expected_drain_hits();
        let store = count_fixture(DRAIN_SEGMENTS, 100);
        let filter = DrainCountingQuery::new(DRAIN_WAIT, false);
        for search in 1..=2 {
            assert_eq!(drain_search(&store, &filter).unwrap(), expected);
            assert_eq!(filter.built(), (0, search * DRAIN_SEGMENTS), "{search}");
        }
    }

    /// The clause of a [`ClauseErrorQuery`]: its documents, through a
    /// `FailingMoves` whose move to `fail_at` fails, scored 1 by a
    /// `FailingScorer` whose bounds are 2 but at `drop_at` (Issue #1918), and
    /// which fails from `score_fail_at` on.
    #[derive(Debug, Clone)]
    struct FailingClause {
        docs: Vec<u64>,
        fail_at: u64,
        score_fail_at: u64,
        drop_at: Option<u64>,
    }

    impl Query for FailingClause {
        fn matcher(
            &self,
            _reader: &dyn LexicalIndexReader,
        ) -> Result<Box<dyn crate::lexical::query::matcher::Matcher>> {
            Ok(Box::new(crate::lexical::query::matcher::FailingMoves::new(
                self.docs.clone(),
                self.fail_at,
            )))
        }
        fn scorer(
            &self,
            _reader: &dyn LexicalIndexReader,
        ) -> Result<Box<dyn crate::lexical::query::scorer::Scorer>> {
            Ok(Box::new(crate::lexical::query::scorer::FailingScorer {
                fail_at: self.score_fail_at,
                bound: 2.0,
                drop_at: self.drop_at,
            }))
        }
        fn boost(&self) -> f32 {
            1.0
        }
        fn set_boost(&mut self, _boost: f32) {}
        fn description(&self) -> String {
            "FailingClause".to_string()
        }
        fn clone_box(&self) -> Box<dyn Query> {
            Box::new(self.clone())
        }
        fn is_empty(&self, _reader: &dyn LexicalIndexReader) -> Result<bool> {
            Ok(self.docs.is_empty())
        }
        fn cost(&self, _reader: &dyn LexicalIndexReader) -> Result<u64> {
            Ok(self.docs.len() as u64)
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// A query whose matcher holds its clause's documents and whose scorer
    /// is a `BooleanScorer` over the clause, so that the clause moves only
    /// as documents are scored (Issue #1918).
    #[derive(Debug, Clone)]
    struct ClauseErrorQuery {
        clause: FailingClause,
    }

    impl Query for ClauseErrorQuery {
        fn matcher(
            &self,
            _reader: &dyn LexicalIndexReader,
        ) -> Result<Box<dyn crate::lexical::query::matcher::Matcher>> {
            Ok(Box::new(
                crate::lexical::query::matcher::PreComputedMatcher::new(self.clause.docs.clone()),
            ))
        }
        fn scorer(
            &self,
            reader: &dyn LexicalIndexReader,
        ) -> Result<Box<dyn crate::lexical::query::scorer::Scorer>> {
            Ok(Box::new(crate::lexical::query::scorer::BooleanScorer::new(
                reader,
                vec![Box::new(self.clause.clone())],
            )?))
        }
        fn boost(&self) -> f32 {
            1.0
        }
        fn set_boost(&mut self, _boost: f32) {}
        fn description(&self) -> String {
            "ClauseErrorQuery".to_string()
        }
        fn clone_box(&self) -> Box<dyn Query> {
            Box::new(self.clone())
        }
        fn is_empty(&self, _reader: &dyn LexicalIndexReader) -> Result<bool> {
            Ok(self.clause.docs.is_empty())
        }
        fn cost(&self, _reader: &dyn LexicalIndexReader) -> Result<u64> {
            Ok(self.clause.docs.len() as u64)
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// Issue #2121: the error of a clause that a Boolean query's matcher
    /// moves or scores, at any depth, before and after a floor, reaches the
    /// search.
    #[test]
    fn a_boolean_search_returns_a_clauses_error() {
        let searcher = create_test_searcher();
        let docs: Vec<u64> = (0..38).collect();
        let clause = |fail_at: u64, score_fail_at: u64| -> Box<dyn Query> {
            Box::new(FailingClause {
                docs: docs.clone(),
                fail_at,
                score_fail_at,
                drop_at: None,
            })
        };
        let sound = || clause(u64::MAX, u64::MAX);
        let boolean = |clauses: Vec<(Occur, Box<dyn Query>)>| -> Box<dyn Query> {
            let mut query = BooleanQuery::new();
            for (occur, clause) in clauses {
                query.add_clause(BooleanClause::new(clause, occur));
            }
            Box::new(query)
        };
        use Occur::{Must, Should};
        type Shape<'a> = &'a dyn Fn(Box<dyn Query>) -> Box<dyn Query>;
        let shapes: [(&str, Shape); 5] = [
            ("+sound +clause", &|clause| {
                boolean(vec![(Must, sound()), (Must, clause)])
            }),
            ("+sound clause", &|clause| {
                boolean(vec![(Must, sound()), (Should, clause)])
            }),
            ("sound clause", &|clause| {
                boolean(vec![(Should, sound()), (Should, clause)])
            }),
            ("+(+sound clause) +sound", &|clause| {
                let nested = boolean(vec![(Must, sound()), (Should, clause)]);
                boolean(vec![(Must, nested), (Must, sound())])
            }),
            ("(sound clause) sound", &|clause| {
                let nested = boolean(vec![(Should, sound()), (Should, clause)]);
                boolean(vec![(Should, nested), (Should, sound())])
            }),
        ];
        let mut missed = Vec::new();
        for (name, shape) in shapes {
            let search = |fail_at: u64, score_fail_at: u64| {
                let query = shape(clause(fail_at, score_fail_at));
                searcher.search_with_collector(query, TopDocsCollector::new(4))
            };
            let top = search(u64::MAX, u64::MAX).unwrap();
            assert_eq!(top.results().len(), 4, "{name}");
            // Doc 3 is in the first batch, before a floor.
            for doc in [3, 11, 37] {
                for (fails, search) in [
                    (format!("a move to doc {doc} fails"), search(doc, u64::MAX)),
                    (format!("scoring doc {doc} fails"), search(u64::MAX, doc)),
                ] {
                    match search {
                        Ok(top) => missed.push(format!("{name}: {fails}: {:?}", top.results())),
                        Err(error) => {
                            assert!(error.to_string().contains(&fails), "{name}: {error}")
                        }
                    }
                }
            }
        }
        assert!(
            missed.is_empty(),
            "the error did not reach the search: {missed:#?}"
        );
    }

    /// A clause's move error reaches the search, rather than a hit that
    /// leaves the clause out of its score (Issue #1918). The top 4 is full
    /// after the first batch, so the clause fails while the search reads
    /// batches without a floor, in a full batch of the regular loop, in the
    /// batch it flushes before a skip (the clause's bound drops at doc 13),
    /// and in its last part batch.
    #[test]
    fn a_search_returns_a_clauses_error() {
        let searcher = create_test_searcher();
        let docs: Vec<u64> = (0..38).collect();
        assert_eq!(
            BATCH_SIZE, 8,
            "the cases below are laid out for batches of 8"
        );
        let search = |fail_at: u64, drop_at: Option<u64>| {
            searcher.search_with_collector(
                Box::new(ClauseErrorQuery {
                    clause: FailingClause {
                        docs: docs.clone(),
                        fail_at,
                        score_fail_at: u64::MAX,
                        drop_at,
                    },
                }),
                TopDocsCollector::new(4),
            )
        };

        for drop_at in [None, Some(13)] {
            let top = search(u64::MAX, drop_at).unwrap();
            assert_eq!(top.results().len(), 4, "drop at {drop_at:?}");
            assert!(
                top.results().iter().all(|hit| hit.score == 1.0),
                "drop at {drop_at:?}"
            );
        }

        let mut missed = Vec::new();
        for (label, fail_at, drop_at) in [
            ("in the first batch, before a floor", 3, None),
            ("in a full batch", 11, None),
            ("in the batch flushed before a skip", 11, Some(13)),
            ("in the last part batch", 37, None),
        ] {
            match search(fail_at, drop_at) {
                Ok(top) => missed.push(format!("{label}: {} hits", top.results().len())),
                Err(error) => assert!(
                    error
                        .to_string()
                        .contains(&format!("a move to doc {fail_at} fails")),
                    "{label}: {error}"
                ),
            }
        }
        assert!(
            missed.is_empty(),
            "the error did not reach the search: {missed:?}"
        );
    }
}
