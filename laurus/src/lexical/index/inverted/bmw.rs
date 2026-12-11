//! Block-Max-WAND fast path for Should-only `BooleanQuery` (#475 PR-F).
//!
//! [`BlockMaxOrExecutor`] implements the per-clause Block-Max-WAND
//! pivot loop on top of the per-block bound metadata that landed in
//! [`crate::lexical::query::scorer`] (PR-C / PR-E). The executor
//! drives each clause's matcher independently and picks a *pivot*
//! clause whose prefix-sum of suffix bounds exceeds the collector's
//! current K-th score. It then checks the bounds of the blocks that
//! hold the pivot doc: it scores the pivot doc (if all prefix clauses
//! align there), skips lagging clauses to it, or, when those blocks
//! cannot compete, skips past the first of them to end (#1286).
//!
//! The standard whole-query searcher in
//! [`super::searcher::InvertedIndexSearcher::search_with_collector_parallel`]
//! checks BMW eligibility at the entrypoint and dispatches here for
//! Should-only Boolean queries against a [`TopDocsCollector`]; every
//! other query / collector keeps the existing matcher-driven path.

use crate::engine::interrupt::{Interrupt, Site};
use crate::error::Result;
use crate::lexical::query::Query;
use crate::lexical::query::boolean::{BooleanQuery, Occur};
use crate::lexical::query::collector::Collector;
use crate::lexical::query::graph_phrase::GraphPhraseQuery;
use crate::lexical::query::phrase::PhraseQuery;
use crate::lexical::query::synonym::SynonymQuery;
use crate::lexical::query::term::TermQuery;
use crate::lexical::reader::LexicalIndexReader;

/// One clause of a Should-only Boolean OR, paired with its scorer
/// and matcher. The scorer is constructed once at executor-start
/// time so the pivot loop can pull per-block bounds without
/// re-resolving the term.
///
/// The `scorer` / `matcher` fields are concrete-type enums (#466)
/// so the per-doc inner loop dispatches to BM25 / PostingMatcher
/// arms via `match` instead of paying a vtable lookup.
struct BmwClause {
    /// The per-clause scorer (specialised for BM25 / Constant in the
    /// production hot path). One without a block-max table bounds every
    /// block with its `max_score()` (#1283).
    scorer: crate::lexical::query::scorer::LeafScorer,
    /// The per-clause matcher (specialised for PostingMatcher in the
    /// production hot path). Walks its posting list independently of
    /// the other clauses' matchers.
    matcher: crate::lexical::query::matcher::LeafMatcher,
}

/// A clause of the pivot loop that has not run out, with the document its
/// matcher is on (Issue #603).
#[derive(Clone, Copy)]
struct ActiveClause {
    /// The document the clause's matcher is on.
    doc: u64,
    /// The clause's index in [`BlockMaxOrExecutor::clauses`].
    index: usize,
}

/// Block-Max-WAND executor for a Should-only `BooleanQuery`.
pub(crate) struct BlockMaxOrExecutor {
    clauses: Vec<BmwClause>,
}

impl BlockMaxOrExecutor {
    /// Build an executor from a Should-only [`BooleanQuery`].
    ///
    /// A clause whose scorer has no block-max table joins the pivot loop
    /// anyway, with its `max_score()` as the bound of every block (#1283):
    /// its `block_max_score_at` and `current_block_max_score` return
    /// `max_score()`, and its `next_block_boundary` returns `None`, which
    /// `run` treats as a block without end. That covers a `SynonymQuery`
    /// (whose combined term frequency no single alternative's table
    /// bounds), a `PhraseQuery` or a `GraphPhraseQuery` (whose phrase
    /// frequency no term's table bounds; Issue #1936), and a `TermQuery`
    /// whose table is absent: a term missing from the index (`max_score()`
    /// 0, and its clause starts exhausted), a legacy v1/v2 dictionary, or
    /// an aggregated reader whose table the #1120 guard dropped. Each such
    /// `max_score()` is a sound bound
    /// (`k1 + 1` for BM25's TF component when no tighter factor applies).
    /// Such a query used to leave BMW for the regular path entirely.
    pub fn new(boolean_query: &BooleanQuery, reader: &dyn LexicalIndexReader) -> Result<Self> {
        // The regular path sums the clause scores and then multiplies
        // by the outer BooleanQuery's boost (`BooleanScorer::score`).
        // Since the pivot loop sums per-clause scores/bounds directly
        // (see `run`), folding the outer boost into each clause's own
        // scorer boost here gives the same result:
        // `outer * sum(c_i) == sum(outer * c_i)`.
        let outer_boost = boolean_query.boost();
        let mut clauses = Vec::with_capacity(boolean_query.clauses().len());
        for clause in boolean_query.clauses() {
            let mut scorer = clause.query.scorer(reader)?;
            if outer_boost != 1.0 {
                scorer.set_boost(scorer.boost() * outer_boost);
            }
            let matcher = clause.query.matcher(reader)?;
            clauses.push(BmwClause {
                scorer: crate::lexical::query::scorer::LeafScorer::from_box(scorer),
                matcher: crate::lexical::query::matcher::LeafMatcher::from_box(matcher),
            });
        }
        Ok(BlockMaxOrExecutor { clauses })
    }

    /// Drive the pivot loop and feed competitive documents into
    /// `collector`. Returns the same collector once exhausted or
    /// short-circuited via `needs_more()`.
    ///
    /// Every skip stays within the documents its bounds cover (#1286):
    ///
    /// 1. The pivot is the first clause, in document order, at which the
    ///    clauses' suffix bounds (`block_max_score_at`, valid for every
    ///    document from a clause's current one on) sum past the threshold.
    ///    A document before the pivot's can only match the clauses in front
    ///    of it, whose suffix bounds do not pass the threshold, so every
    ///    clause may skip to the pivot document.
    /// 2. The bounds of the blocks holding the pivot document
    ///    (`current_block_max_score`) refine that. When they do not pass the
    ///    threshold either, no document can until the first of those blocks
    ///    ends or the next clause starts, so the clauses skip there.
    ///
    /// While the collector has no threshold yet (its `min_competitive` is
    /// `NEG_INFINITY`: its top K is not full, or it counts an exact total),
    /// every bound passes it. The first clause is then the pivot, its blocks
    /// compete, and no bound is looked up (Issue #1855). For bounds that
    /// are numbers above `-inf` this is what the steps above give; a NaN
    /// bound, which they cannot compare, no longer ends the search.
    ///
    /// Each active clause carries the document its matcher is on, as
    /// Lucene's `DisiWrapper` does, and the loop compares those (Issue
    /// #603). Only the pivot side moves in an iteration, so only its
    /// matchers are asked again. A stable sort by the carried documents then
    /// keeps the clauses on one document in the order of the previous
    /// iteration, which is the order their bounds and scores are added in.
    ///
    /// `deadline` (Issue #600) is consulted once per
    /// [`crate::lexical::index::inverted::searcher::DEADLINE_CHECK_INTERVAL`]
    /// pivot iterations so a timed search aborts this loop mid-flight rather
    /// than running it to completion.
    pub fn run<C: Collector>(
        mut self,
        mut collector: C,
        deadline: Option<&Interrupt>,
    ) -> Result<C> {
        // The clauses still iterating, with their documents, ascending by
        // document. The pivot prefix-sum scan below depends on this order.
        // The sort is stable, so the clauses on one document start in the
        // query's order.
        let mut active: Vec<ActiveClause> = Vec::with_capacity(self.clauses.len());
        for (index, c) in self.clauses.iter().enumerate() {
            if !c.matcher.is_exhausted() {
                let doc = c.matcher.doc_id();
                if doc != u64::MAX {
                    active.push(ActiveClause { doc, index });
                }
            }
        }
        active.sort_by_key(|a| a.doc);

        let mut scanned: u64 = 0;
        loop {
            if let Some(d) = deadline
                && let Err(err) = d.check_every(Site::Scan, scanned)
            {
                // Issue #1980: a search that allows partial results keeps
                // what it collected.
                d.keep_at_cut(err)?;
                break;
            }
            scanned = scanned.wrapping_add(1);

            if active.is_empty() {
                break;
            }
            // A matcher's document changes only when the loop moves it, and
            // the loop reads the moved ones again below.
            debug_assert!(
                active
                    .iter()
                    .all(|a| a.doc == self.clauses[a.index].matcher.doc_id()),
                "a clause's carried document is not its matcher's"
            );

            let min_comp = collector.min_competitive();
            // Without a floor every bound passes the threshold (Issue #1855).
            let no_floor = min_comp == f32::NEG_INFINITY;

            // 1. The pivot: the first clause at which the suffix bounds sum
            //    past the threshold. Without one, no document from here on
            //    can make the top-K. Without a floor it is the first clause.
            let pivot = if no_floor {
                Some(0)
            } else {
                let mut sum = 0.0_f32;
                active.iter().position(|a| {
                    sum += self.clauses[a.index].scorer.block_max_score_at(a.doc);
                    sum > min_comp
                })
            };
            let Some(mut last) = pivot else {
                break;
            };
            // The pivot side takes every clause sitting on the pivot document.
            let pivot_doc = active[last].doc;
            while last + 1 < active.len() && active[last + 1].doc == pivot_doc {
                last += 1;
            }
            let pivot_side = &active[..=last];

            // 2. Refine with the blocks holding the pivot document, which
            //    without a floor compete whatever their bounds.
            let competitive = no_floor || {
                let block_sum: f32 = pivot_side
                    .iter()
                    .map(|a| {
                        self.clauses[a.index]
                            .scorer
                            .current_block_max_score(pivot_doc)
                    })
                    .sum();
                block_sum > min_comp
            };
            if competitive {
                if active[0].doc == pivot_doc {
                    // Every pivot-side clause sits on the pivot document.
                    let mut total_score = 0.0_f32;
                    for a in pivot_side {
                        let clause = &self.clauses[a.index];
                        let tf = clause.matcher.weighted_term_freq();
                        // Each leaf looks up its own document's field
                        // length (#1287).
                        total_score += clause.scorer.score(pivot_doc, tf, None)?;
                    }
                    collector.collect(pivot_doc, total_score)?;
                    if !collector.needs_more() {
                        break;
                    }
                    for a in pivot_side {
                        self.clauses[a.index].matcher.next()?;
                    }
                } else {
                    // Bring the clauses lagging behind to the pivot document;
                    // they land on it or past it.
                    for a in pivot_side {
                        if a.doc < pivot_doc {
                            self.clauses[a.index].matcher.skip_to(pivot_doc)?;
                        }
                    }
                }
            } else {
                // No document can pass the threshold before the first of the
                // pivot-side blocks ends, or before the next clause starts. A
                // clause without per-block bounds (`None`) bounds every
                // document alike, so it does not end the range.
                let mut next = active.get(last + 1).map_or(u64::MAX, |a| a.doc);
                for a in pivot_side {
                    if let Some(boundary) =
                        self.clauses[a.index].scorer.next_block_boundary(pivot_doc)
                    {
                        next = next.min(boundary);
                    }
                }
                debug_assert!(next > pivot_doc, "a skip must move past the pivot");
                for a in pivot_side {
                    self.clauses[a.index].matcher.skip_to(next)?;
                }
            }

            // Only the pivot side moved: ask its matchers for their documents
            // again (`u64::MAX` once one ran out) and drop the clauses that
            // ran out. The others still sit on their documents. The sort is
            // stable, so the clauses on one document keep the order they had
            // in this iteration, the order their scores are added in.
            for a in &mut active[..=last] {
                let matcher = &self.clauses[a.index].matcher;
                a.doc = if matcher.is_exhausted() {
                    u64::MAX
                } else {
                    matcher.doc_id()
                };
            }
            active.retain(|a| a.doc != u64::MAX);
            active.sort_by_key(|a| a.doc);
        }

        Ok(collector)
    }
}

/// Whether `query` is a leaf the executor supports: a [`TermQuery`], a
/// [`SynonymQuery`], a [`PhraseQuery`] or a [`GraphPhraseQuery`] (Issue
/// #1936). Each one's BM25 scorer bounds its own scores, and on a confirmed
/// match its matcher reports the frequency the scorer scores: a phrase's
/// frequency, weighted by its slack when sloppy, or a graph phrase's, each
/// match weighing at most 1 by its arc boosts. A graph phrase scores as a
/// phrase does, with the largest sum of IDFs along a path and its boost
/// times the largest product of a path's arc boosts, and BM25's bound
/// holds for any frequency. Any other clause type is not yet wired in (a
/// `BlockMaxConjunction` follow-up could extend this).
fn is_bmw_leaf(query: &dyn Query) -> bool {
    let any = query.as_any();
    any.is::<TermQuery>()
        || any.is::<SynonymQuery>()
        || any.is::<PhraseQuery>()
        || any.is::<GraphPhraseQuery>()
}

/// Cheap eligibility check at the searcher entrypoint: BMW fast
/// path requires a Should-only [`BooleanQuery`] with at least two
/// clauses and `minimum_should_match == 0`, every clause a leaf
/// [`is_bmw_leaf`] knows.
pub(crate) fn is_bmw_eligible(query: &dyn Query) -> Option<&BooleanQuery> {
    let bq = query.as_any().downcast_ref::<BooleanQuery>()?;
    if bq.minimum_should_match() > 0 {
        return None;
    }
    if bq.clauses().len() < 2 {
        return None;
    }
    if bq
        .clauses()
        .iter()
        .any(|c| !matches!(c.occur, Occur::Should))
    {
        return None;
    }
    // Future work (NumericRange) extends `is_bmw_leaf`. A leaf without a
    // block-max table, such as a `SynonymQuery` (#1257), a `PhraseQuery` or
    // a `GraphPhraseQuery` (#1936), still qualifies: it runs with a constant
    // bound (see `BlockMaxOrExecutor::new`).
    if !bq.clauses().iter().all(|c| is_bmw_leaf(c.query.as_ref())) {
        return None;
    }
    Some(bq)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexical::query::boolean::BooleanQueryBuilder;
    use crate::lexical::query::term::TermQuery;

    /// Eligibility: must reject must / must_not, single-clause,
    /// and minimum_should_match > 0. The end-to-end top-K equivalence
    /// vs the existing matcher-driven path is covered by the
    /// integration test in [`super::super::searcher::tests`] using a
    /// real `InvertedIndexReader`.
    #[test]
    fn eligibility_rejects_non_should_only_or_thin_queries() {
        let single = BooleanQueryBuilder::new()
            .should(Box::new(TermQuery::new("text", "x")))
            .build();
        assert!(is_bmw_eligible(&single).is_none());

        let mixed = BooleanQueryBuilder::new()
            .must(Box::new(TermQuery::new("text", "x")))
            .should(Box::new(TermQuery::new("text", "y")))
            .build();
        assert!(is_bmw_eligible(&mixed).is_none());

        let msm = BooleanQueryBuilder::new()
            .should(Box::new(TermQuery::new("text", "x")))
            .should(Box::new(TermQuery::new("text", "y")))
            .minimum_should_match(2)
            .build();
        assert!(is_bmw_eligible(&msm).is_none());

        let ok = BooleanQueryBuilder::new()
            .should(Box::new(TermQuery::new("text", "x")))
            .should(Box::new(TermQuery::new("text", "y")))
            .build();
        assert!(is_bmw_eligible(&ok).is_some());
    }

    /// A `SynonymQuery` clause (#1257) is eligible, and although it has no
    /// block-max table by design, it joins the executor with a constant
    /// bound (#1283) rather than sending the query to the standard path.
    /// `searcher::tests::bmw_runs_clauses_without_block_max_metadata`
    /// checks the results on a real index.
    #[test]
    fn synonym_clause_joins_the_executor() {
        use crate::lexical::index::inverted::reader::InvertedIndexReader;
        use crate::lexical::query::synonym::SynonymQuery;
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
        use std::sync::Arc;

        let query = BooleanQueryBuilder::new()
            .should(Box::new(TermQuery::new("text", "x")))
            .should(Box::new(SynonymQuery::new(
                "text",
                vec!["y".to_string(), "z".to_string()],
            )))
            .build();
        assert!(is_bmw_eligible(&query).is_some());

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let reader = InvertedIndexReader::new(
            vec![],
            storage,
            crate::lexical::index::inverted::reader::InvertedIndexReaderConfig::default(),
        )
        .unwrap();
        assert!(BlockMaxOrExecutor::new(&query, &reader).is_ok());
    }

    /// An executor over one clause per list of doc ids, every clause scored
    /// by the same [`BoundProbe`], which records their bound lookups
    /// (Issue #1855).
    fn probe_executor(
        lists: &[Vec<u64>],
    ) -> (
        BlockMaxOrExecutor,
        crate::lexical::query::scorer::BoundProbe,
    ) {
        use crate::lexical::query::matcher::{LeafMatcher, PreComputedMatcher};
        use crate::lexical::query::scorer::{BoundProbe, LeafScorer};

        let probe = BoundProbe::default();
        let clauses = lists
            .iter()
            .map(|docs| BmwClause {
                scorer: LeafScorer::Other(Box::new(probe.clone())),
                matcher: LeafMatcher::from_box(Box::new(PreComputedMatcher::new(docs.clone()))),
            })
            .collect();
        (BlockMaxOrExecutor { clauses }, probe)
    }

    /// The even doc ids up to 98, and 1 to 50: 75 documents, of which the
    /// 25 in both lists score 2 and the others 1.
    fn two_lists() -> Vec<Vec<u64>> {
        vec![(0..100).step_by(2).collect(), (1..=50).collect()]
    }

    /// #1855: while the collector has no floor (it only counts, or counts
    /// an exact total), the pivot loop takes the first clause as the pivot
    /// and collects every match, looking no bound up.
    #[test]
    fn the_pivot_loop_reads_no_bound_while_the_collector_has_no_floor() {
        use crate::lexical::query::collector::{CountCollector, TopDocsCollector};

        let (executor, probe) = probe_executor(&two_lists());
        let count = executor.run(CountCollector::new(), None).unwrap();
        assert_eq!(count.total_hits(), 75);
        assert_eq!(probe.reads(), Vec::<u64>::new(), "counting only");

        let (executor, probe) = probe_executor(&two_lists());
        let top = executor
            .run(
                TopDocsCollector::new(3).with_total_hits_threshold(Some(u64::MAX)),
                None,
            )
            .unwrap();
        assert_eq!(top.total_hits(), 75);
        assert!(top.results().iter().all(|hit| hit.score == 2.0));
        assert_eq!(probe.reads(), Vec::<u64>::new(), "an exact total");
    }

    /// #1855: once the top 3 is full the pivot loop looks the bounds up
    /// again, and stops when they cannot beat it; it looks none up before.
    #[test]
    fn the_pivot_loop_reads_bounds_once_the_collector_has_a_floor() {
        use crate::lexical::query::collector::TopDocsCollector;

        let (executor, probe) = probe_executor(&two_lists());
        let top = executor.run(TopDocsCollector::new(3), None).unwrap();
        assert!(top.results().iter().all(|hit| hit.score == 2.0));
        assert!(top.total_hits() < 75, "the search was not cut short");

        let reads = probe.reads();
        assert!(!reads.is_empty(), "no bound was looked up");
        assert!(
            reads.iter().all(|&doc_id| doc_id > 2),
            "a bound was looked up before the top 3 was full: {reads:?}"
        );
    }

    /// The size of the blocks of a [`TableScorer`].
    const TABLE_BLOCK: usize = 4;

    /// A clause of a case for the comparison with a full sort (Issue #603).
    #[derive(Debug, Clone)]
    struct TableScorer {
        /// The clause's documents, ascending.
        docs: Vec<u64>,
        /// The score of each document of `docs`. Each document scores a
        /// value of its own, so that the order in which a document's clause
        /// scores are added can change its rounding.
        scores: Vec<f32>,
        /// Whether the bounds follow blocks of [`TABLE_BLOCK`] documents, as
        /// a block-max table does. Without blocks every bound is the
        /// clause's highest score and there is no block boundary, as for a
        /// clause without a block-max table (see
        /// [`BlockMaxOrExecutor::new`]).
        blocked: bool,
    }

    impl TableScorer {
        /// The block of the first document at or after `doc_id`, if any.
        fn block(&self, doc_id: u64) -> Option<usize> {
            let i = self.docs.partition_point(|&d| d < doc_id);
            (i < self.docs.len()).then_some(i / TABLE_BLOCK)
        }

        /// The highest score of the documents `from..to`.
        fn max_from(&self, from: usize, to: usize) -> f32 {
            self.scores[from..to].iter().copied().fold(0.0, f32::max)
        }
    }

    impl crate::lexical::query::scorer::Scorer for TableScorer {
        fn score(&self, doc_id: u64, _term_freq: f32, _field_length: Option<f32>) -> Result<f32> {
            let i = self
                .docs
                .binary_search(&doc_id)
                .expect("a document of the clause");
            Ok(self.scores[i])
        }

        fn boost(&self) -> f32 {
            1.0
        }

        fn set_boost(&mut self, _boost: f32) {}

        fn max_score(&self) -> f32 {
            self.max_from(0, self.scores.len())
        }

        /// The highest score from the block on, as the right-cumulative
        /// maximum of a block-max table.
        fn block_max_score_at(&self, doc_id: u64) -> f32 {
            if !self.blocked {
                return self.max_score();
            }
            self.block(doc_id)
                .map_or(0.0, |b| self.max_from(b * TABLE_BLOCK, self.scores.len()))
        }

        fn current_block_max_score(&self, doc_id: u64) -> f32 {
            if !self.blocked {
                return self.max_score();
            }
            self.block(doc_id).map_or(0.0, |b| {
                self.max_from(
                    b * TABLE_BLOCK,
                    ((b + 1) * TABLE_BLOCK).min(self.scores.len()),
                )
            })
        }

        fn next_block_boundary(&self, doc_id: u64) -> Option<u64> {
            if !self.blocked {
                return None;
            }
            Some(self.block(doc_id).map_or(u64::MAX, |b| {
                self.docs[((b + 1) * TABLE_BLOCK).min(self.docs.len()) - 1] + 1
            }))
        }

        fn name(&self) -> &'static str {
            "TableScorer"
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// splitmix64, for cases that are the same on every run.
    struct Cases(u64);

    impl Cases {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        /// A number in `0..n`.
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }

        /// The clauses of a case. A set of shared documents puts several
        /// clauses on the same documents, and each clause ends at a point of
        /// its own.
        ///
        /// - Most cases have 2 to 8 clauses. One in ten has 33 to 64, more
        ///   than the 32 up to which the standard library's unstable sort
        ///   sorts this element type as a stable sort does, so that only a
        ///   stable sort keeps the clauses on one document in order.
        /// - One clause in sixteen matches nothing, so it has run out before
        ///   the loop starts.
        /// - One clause in five has no blocks.
        fn case(&mut self) -> Vec<TableScorer> {
            const DOCS: u64 = 400;
            let clauses = if self.below(10) == 0 {
                33 + self.below(32)
            } else {
                2 + self.below(7)
            };
            let shared: Vec<u64> = (0..DOCS).filter(|_| self.below(6) == 0).collect();
            (0..clauses)
                .map(|_| {
                    let docs: Vec<u64> = if self.below(16) == 0 {
                        Vec::new()
                    } else {
                        let end = 100 + self.below(DOCS - 100);
                        let density = 1 + self.below(8);
                        (0..end)
                            .filter(|d| {
                                (shared.binary_search(d).is_ok() && self.below(4) != 0)
                                    || self.below(20) < density
                            })
                            .collect()
                    };
                    // Values whose sums round differently by their order.
                    let scores = docs
                        .iter()
                        .map(|_| 0.05 + self.below(10_000) as f32 / 7_919.0)
                        .collect();
                    let blocked = self.below(5) != 0;
                    TableScorer {
                        docs,
                        scores,
                        blocked,
                    }
                })
                .collect()
        }
    }

    /// An executor over the clauses of a case.
    fn table_executor(case: &[TableScorer]) -> BlockMaxOrExecutor {
        use crate::lexical::query::matcher::{LeafMatcher, PreComputedMatcher};
        use crate::lexical::query::scorer::LeafScorer;

        let clauses = case
            .iter()
            .map(|clause| BmwClause {
                scorer: LeafScorer::Other(Box::new(clause.clone())),
                matcher: LeafMatcher::from_box(Box::new(PreComputedMatcher::new(
                    clause.docs.clone(),
                ))),
            })
            .collect();
        BlockMaxOrExecutor { clauses }
    }

    /// The pivot loop as it was before Issue #603: every iteration sorts all
    /// the active clauses by their matchers' current documents, and drops the
    /// ones that ran out. Its order is what the scores are added in, so the
    /// executor must keep it. It leaves out the deadline and the
    /// `debug_assert!`, which change no result.
    fn run_with_a_full_sort<C: Collector>(
        mut executor: BlockMaxOrExecutor,
        mut collector: C,
    ) -> Result<C> {
        let clauses = &mut executor.clauses;
        let mut active: Vec<usize> = Vec::with_capacity(clauses.len());
        for (i, c) in clauses.iter().enumerate() {
            if !c.matcher.is_exhausted() && c.matcher.doc_id() != u64::MAX {
                active.push(i);
            }
        }
        loop {
            if active.is_empty() {
                break;
            }
            active.sort_by_key(|&i| clauses[i].matcher.doc_id());
            let min_comp = collector.min_competitive();
            let no_floor = min_comp == f32::NEG_INFINITY;
            let pivot = if no_floor {
                Some(0)
            } else {
                let mut sum = 0.0_f32;
                active.iter().position(|&i| {
                    let doc_id = clauses[i].matcher.doc_id();
                    sum += clauses[i].scorer.block_max_score_at(doc_id);
                    sum > min_comp
                })
            };
            let Some(mut last) = pivot else {
                break;
            };
            let pivot_doc = clauses[active[last]].matcher.doc_id();
            while last + 1 < active.len() && clauses[active[last + 1]].matcher.doc_id() == pivot_doc
            {
                last += 1;
            }
            let pivot_side = &active[..=last];
            let competitive = no_floor || {
                let block_sum: f32 = pivot_side
                    .iter()
                    .map(|&i| clauses[i].scorer.current_block_max_score(pivot_doc))
                    .sum();
                block_sum > min_comp
            };
            if competitive {
                if clauses[active[0]].matcher.doc_id() == pivot_doc {
                    let mut total_score = 0.0_f32;
                    for &i in pivot_side {
                        let tf = clauses[i].matcher.weighted_term_freq();
                        total_score += clauses[i].scorer.score(pivot_doc, tf, None).unwrap();
                    }
                    collector.collect(pivot_doc, total_score)?;
                    if !collector.needs_more() {
                        break;
                    }
                    for &i in pivot_side {
                        clauses[i].matcher.next()?;
                    }
                } else {
                    for &i in pivot_side {
                        if clauses[i].matcher.doc_id() < pivot_doc {
                            clauses[i].matcher.skip_to(pivot_doc)?;
                        }
                    }
                }
            } else {
                let mut next = active
                    .get(last + 1)
                    .map_or(u64::MAX, |&i| clauses[i].matcher.doc_id());
                for &i in pivot_side {
                    if let Some(boundary) = clauses[i].scorer.next_block_boundary(pivot_doc) {
                        next = next.min(boundary);
                    }
                }
                for &i in pivot_side {
                    clauses[i].matcher.skip_to(next)?;
                }
            }
            active.retain(|&i| {
                !clauses[i].matcher.is_exhausted() && clauses[i].matcher.doc_id() != u64::MAX
            });
        }
        Ok(collector)
    }

    /// Issue #603: the pivot loop returns what the loop that sorts every
    /// active clause on every iteration returns: the same documents, in the
    /// same order, with the same scores to the bit, and the same total. The
    /// cases put three or more clauses on the same documents, so the order
    /// in which their scores are added shows, and the collectors range from
    /// a top 1 that prunes at once to a top 1,000 that keeps every match.
    #[test]
    fn the_pivot_loop_returns_what_a_full_sort_on_every_iteration_returns() {
        use crate::lexical::query::collector::TopDocsCollector;

        let mut cases = Cases(603);
        let mut shared_by_three = 0;
        let mut pruned = 0;
        let mut long = 0;
        let mut empty = 0;
        let mut unblocked = 0;
        for n in 0..200 {
            let case = cases.case();
            long += usize::from(case.len() > 32);
            empty += case.iter().filter(|c| c.docs.is_empty()).count();
            unblocked += case.iter().filter(|c| !c.blocked).count();
            let mut on_doc = std::collections::HashMap::<u64, usize>::new();
            for clause in &case {
                for &d in &clause.docs {
                    *on_doc.entry(d).or_default() += 1;
                }
            }
            shared_by_three += on_doc.values().filter(|&&c| c >= 3).count();
            let matches = on_doc.len() as u64;
            for k in [1, 5, 20, 1_000] {
                for threshold in [None, Some(30), Some(u64::MAX)] {
                    let collector =
                        || TopDocsCollector::new(k).with_total_hits_threshold(threshold);
                    let expected =
                        run_with_a_full_sort(table_executor(&case), collector()).unwrap();
                    let actual = table_executor(&case).run(collector(), None).unwrap();
                    let hits = |c: &TopDocsCollector| -> Vec<(u64, u32)> {
                        c.results()
                            .iter()
                            .map(|h| (h.doc_id, h.score.to_bits()))
                            .collect()
                    };
                    let at = format!("case {n}, top {k}, threshold {threshold:?}");
                    assert_eq!(hits(&actual), hits(&expected), "hits of {at}");
                    assert_eq!(actual.total_hits(), expected.total_hits(), "total of {at}");
                    if expected.total_hits() < matches {
                        pruned += 1;
                    }
                }
            }
        }
        // The cases do what they are for: many documents of three clauses or
        // more, searches that skip matches, cases of more than 32 clauses,
        // and clauses that match nothing or have no blocks.
        assert!(
            shared_by_three > 10_000,
            "{shared_by_three} documents of 3 clauses"
        );
        assert!(pruned > 1_000, "{pruned} pruned searches");
        assert!(long >= 10, "{long} cases of more than 32 clauses");
        assert!(empty >= 50, "{empty} clauses that match nothing");
        assert!(unblocked >= 200, "{unblocked} clauses without blocks");
    }

    /// A clause whose scorer fails makes the search fail, rather than
    /// leaving the clause out of the score (Issue #1918).
    #[test]
    fn a_clause_scorer_error_reaches_the_search() {
        use crate::lexical::query::collector::TopDocsCollector;
        use crate::lexical::query::matcher::{LeafMatcher, PreComputedMatcher};
        use crate::lexical::query::scorer::{FailingScorer, LeafScorer};

        let executor = |fail_at: u64| BlockMaxOrExecutor {
            clauses: vec![
                BmwClause {
                    scorer: LeafScorer::Other(Box::new(FailingScorer::new(u64::MAX))),
                    matcher: LeafMatcher::from_box(Box::new(PreComputedMatcher::new(vec![
                        1, 3, 5,
                    ]))),
                },
                BmwClause {
                    scorer: LeafScorer::Other(Box::new(FailingScorer::new(fail_at))),
                    matcher: LeafMatcher::from_box(Box::new(PreComputedMatcher::new(vec![
                        3, 4, 5,
                    ]))),
                },
            ],
        };

        let top = executor(u64::MAX)
            .run(TopDocsCollector::new(10), None)
            .unwrap();
        assert_eq!(top.results().len(), 4);
        match executor(4).run(TopDocsCollector::new(10), None) {
            Ok(top) => panic!("{} hits, not an error", top.results().len()),
            Err(error) => assert!(error.to_string().contains("scoring doc 4 fails"), "{error}"),
        }
    }
}
