//! Scoring a Boolean query's match from the matcher that found it (Issue
//! #2121).
//!
//! A matcher that has found a document is on it in every clause that decides
//! the match, with the clause's frequency at hand. A [`ClauseSumMatcher`]
//! scores the clauses there and gives the sum as its
//! [`Matcher::score_input`], which the [`ClauseSumScorer`] made for it only
//! multiplies by the query's boost. No clause's postings are opened a second
//! time to score it, at any depth: a nested Boolean query's sum is what its
//! scorer reads as a clause of the outer one.
//!
//! The matchers of a query, down to the innermost, are made first, and the
//! scorers of its clauses only when a document matches the whole: over many
//! small segments, most queries match nothing in most of them. So a matcher
//! is made without its clauses' scorers, and the query gives them to it later
//! ([`Query::clause_scorer`](super::Query::clause_scorer)).
//!
//! The sum is the one [`BooleanScorer`](super::scorer::BooleanScorer) gives,
//! bit for bit: the clauses' scores are added in the clauses' order.

use std::cell::Cell;
use std::fmt::Debug;

use crate::error::{LaurusError, Result};
use crate::lexical::query::matcher::{
    ConjunctionMatcher, DisjunctionMatcher, LeafMatcher, Matcher,
};
use crate::lexical::query::scorer::{LeafScorer, Scorer};

/// The scores of the clauses that match the document a `W` is on.
pub(crate) trait ClauseScores<W>: Send + Debug {
    /// The sum of the scores of the clauses that match the current document
    /// of `walk`, a confirmed match, in the clauses' order.
    ///
    /// # Errors
    ///
    /// Returns the error of moving a clause to the document, or of its
    /// scorer, or an error if the query has not given the scorers.
    fn sum(&mut self, walk: &mut W) -> Result<f32>;
}

/// The error of a match scored before the query gave the clauses' scorers.
fn no_scorers() -> LaurusError {
    LaurusError::index("a Boolean query's matcher has no scorers to score its clauses with")
}

/// A matcher of the documents of `walk` that gives the sum of its clauses'
/// scores as [`Matcher::score_input`].
#[derive(Debug)]
pub(crate) struct ClauseSumMatcher<W, C> {
    /// The matcher that finds the documents.
    walk: W,
    /// The clauses that are scored.
    clauses: C,
}

impl<W: Matcher + 'static, C: ClauseScores<W> + 'static> ClauseSumMatcher<W, C> {
    /// A matcher of the documents of `walk`, which scores `clauses`.
    pub(crate) fn new(walk: W, clauses: C) -> Self {
        ClauseSumMatcher { walk, clauses }
    }

    /// The matcher that finds the documents, and the clauses, for the query
    /// to give them their scorers.
    pub(crate) fn parts(&mut self) -> (&mut W, &mut C) {
        (&mut self.walk, &mut self.clauses)
    }
}

impl<W: Matcher + 'static, C: ClauseScores<W> + 'static> Matcher for ClauseSumMatcher<W, C> {
    fn doc_id(&self) -> u64 {
        self.walk.doc_id()
    }

    fn next(&mut self) -> Result<bool> {
        self.walk.next()
    }

    fn skip_to(&mut self, target: u64) -> Result<bool> {
        self.walk.skip_to(target)
    }

    fn cost(&self) -> u64 {
        self.walk.cost()
    }

    fn is_exhausted(&self) -> bool {
        self.walk.is_exhausted()
    }

    fn term_freq(&self) -> u64 {
        self.walk.term_freq()
    }

    /// The sum of the scores of the clauses that match the document.
    fn score_input(&mut self) -> Result<f32> {
        self.clauses.sum(&mut self.walk)
    }

    fn is_two_phase(&self) -> bool {
        self.walk.is_two_phase()
    }

    fn approximate_next(&mut self) -> Result<u64> {
        self.walk.approximate_next()
    }

    fn approximate_advance(&mut self, target: u64) -> Result<u64> {
        self.walk.approximate_advance(target)
    }

    fn approximation_on_doc(&mut self) -> Result<bool> {
        self.walk.approximation_on_doc()
    }

    fn matches(&mut self) -> Result<bool> {
        self.walk.matches()
    }

    fn match_cost(&self) -> f32 {
        self.walk.match_cost()
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn clause_sum(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }
}

/// Where a clause of a [`ConjunctionScores`] is read.
#[derive(Debug)]
pub(crate) enum ScoredClause {
    /// A clause every match matches: the conjunction's matcher at this
    /// place ([`ConjunctionMatcher::matcher_at`]).
    Required(usize),
    /// A clause a match may not match, with a matcher of its own, moved by
    /// its approximation to the documents scored.
    Optional(LeafMatcher),
}

/// The `Must` and `Should` clauses scored for a conjunction's matches.
#[derive(Debug)]
pub(crate) struct ConjunctionScores {
    /// The scorers made with the required clauses' matchers, one for each
    /// matcher in the order given to the conjunction, until they are taken.
    pub(crate) made: Vec<Option<Box<dyn Scorer>>>,
    /// The scored clauses, each with its scorer, in the query's order; `None`
    /// until the query gives them.
    pub(crate) clauses: Option<Vec<(LeafScorer, ScoredClause)>>,
}

impl ClauseScores<ConjunctionMatcher> for ConjunctionScores {
    fn sum(&mut self, walk: &mut ConjunctionMatcher) -> Result<f32> {
        let doc = walk.doc_id();
        let mut total = 0.0_f32;
        for (scorer, clause) in self.clauses.as_mut().ok_or_else(no_scorers)? {
            let input = match clause {
                ScoredClause::Required(place) => walk.matcher_at(*place).score_input()?,
                ScoredClause::Optional(matcher) => {
                    // Confirmed on the document only (Issue #579).
                    if matcher.approximate_advance(doc)? != doc || !matcher.matches()? {
                        continue;
                    }
                    matcher.score_input()?
                }
            };
            total += scorer.score(doc, input, None)?;
        }
        Ok(total)
    }
}

/// The `Should` clauses scored for a disjunction's matches, one for each of
/// its matchers, in the order they were given.
#[derive(Debug)]
pub(crate) struct DisjunctionScores {
    /// The scorers made with the clauses' matchers, until they are taken.
    made: Vec<Option<Box<dyn Scorer>>>,
    /// Empty until the query gives them.
    scorers: Vec<LeafScorer>,
    /// Each clause's score of the current document, zeros between two calls
    /// of [`ClauseScores::sum`]: the heap gives the clauses in no order,
    /// and `f32` sums depend on it.
    scores: Vec<f32>,
}

impl DisjunctionScores {
    /// The scores of the clauses whose matchers were `made` with a scorer or
    /// without one, in the order the disjunction was given them.
    pub(crate) fn new(made: Vec<Option<Box<dyn Scorer>>>) -> Self {
        DisjunctionScores {
            made,
            scorers: Vec::new(),
            scores: Vec::new(),
        }
    }

    /// The scorers made with the clauses' matchers.
    pub(crate) fn take_made(&mut self) -> Vec<Option<Box<dyn Scorer>>> {
        std::mem::take(&mut self.made)
    }

    /// Score with `scorers`, one for each matcher of the disjunction.
    pub(crate) fn give(&mut self, scorers: Vec<LeafScorer>) {
        self.scores = vec![0.0; scorers.len()];
        self.scorers = scorers;
    }
}

impl ClauseScores<DisjunctionMatcher> for DisjunctionScores {
    fn sum(&mut self, walk: &mut DisjunctionMatcher) -> Result<f32> {
        let doc = walk.doc_id();
        let DisjunctionScores {
            scorers, scores, ..
        } = self;
        if scorers.is_empty() {
            return Err(no_scorers());
        }
        let (mut matched, mut last) = (0, 0);
        walk.for_each_match(|slot, matcher| {
            scores[slot] = scorers[slot].score(doc, matcher.score_input()?, None)?;
            matched += 1;
            last = slot;
            Ok(())
        })?;
        if matched == 1 {
            return Ok(0.0 + std::mem::take(&mut scores[last]));
        }
        // A clause that does not match adds +0.0, which changes no bit of a
        // sum begun at +0.0.
        Ok(scores
            .iter_mut()
            .fold(0.0, |total, score| total + std::mem::take(score)))
    }
}

/// The scorer made for a [`ClauseSumMatcher`]: it multiplies the sum the
/// matcher gives by the query's boost.
///
/// The matcher holds the clauses' scorers, so this one keeps the clauses'
/// bounds ([`Scorer::bounds`]), by which a search skips blocks. It scores
/// nothing without that matcher: the `term_freq` it is given is the sum.
#[derive(Debug)]
pub(crate) struct ClauseSumScorer {
    /// The bounds of the clauses scored, in the query's order, so that a
    /// bound is summed as a score is and no rounding takes it below one.
    clauses: Vec<LeafScorer>,
    boost: f32,
    /// The bound [`Scorer::current_block_max_score`] last gave.
    block: Cell<BlockBound>,
}

/// The bound of the documents from `first` up to `end`, which are in one
/// block of each clause.
#[derive(Debug, Clone, Copy, Default)]
struct BlockBound {
    first: u64,
    end: u64,
    bound: f32,
}

impl ClauseSumScorer {
    /// The scorer of a query of `boost` whose scored clauses have the bounds
    /// `clauses`.
    pub(crate) fn new(clauses: Vec<LeafScorer>, boost: f32) -> Self {
        ClauseSumScorer {
            clauses,
            boost,
            block: Cell::default(),
        }
    }

    /// The sum of the clauses' `bound`, times the boost.
    #[inline(always)]
    fn sum(&self, bound: impl Fn(&LeafScorer) -> f32) -> f32 {
        self.clauses
            .iter()
            .fold(0.0, |total, clause| total + bound(clause))
            * self.boost
    }
}

impl Scorer for ClauseSumScorer {
    fn score(&self, _doc_id: u64, term_freq: f32, _field_length: Option<f32>) -> Result<f32> {
        Ok(term_freq * self.boost)
    }

    fn boost(&self) -> f32 {
        self.boost
    }

    fn set_boost(&mut self, boost: f32) {
        self.boost = boost;
        self.block = Cell::default();
    }

    fn max_score(&self) -> f32 {
        self.sum(LeafScorer::max_score)
    }

    fn block_max_score_at(&self, doc_id: u64) -> f32 {
        self.sum(|clause| clause.block_max_score_at(doc_id))
    }

    /// The bound holds up to [`next_block_boundary`](Scorer::next_block_boundary),
    /// so the clauses are asked once for the documents of one block.
    #[inline]
    fn current_block_max_score(&self, doc_id: u64) -> f32 {
        let block = self.block.get();
        if (block.first..block.end).contains(&doc_id) {
            return block.bound;
        }
        let bound = self.sum(|clause| clause.current_block_max_score(doc_id));
        if let Some(end) = nearest_boundary(&self.clauses, doc_id) {
            self.block.set(BlockBound {
                first: doc_id,
                end,
                bound,
            });
        }
        bound
    }

    /// The nearest of the clauses' boundaries, or `None` when a clause has
    /// none.
    fn next_block_boundary(&self, doc_id: u64) -> Option<u64> {
        nearest_boundary(&self.clauses, doc_id)
    }

    fn bounds(&self) -> Box<dyn Scorer> {
        let clauses = self.clauses.iter().map(LeafScorer::bounds).collect();
        Box::new(ClauseSumScorer::new(clauses, self.boost))
    }

    fn name(&self) -> &'static str {
        "ClauseSum"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// The nearest block boundary past `doc_id` of `clauses`, so that a search
/// jumps past no clause's current block, or `None` when a clause has no
/// block metadata: a jump could then pass a document it lifts (#403 PR-E).
pub(crate) fn nearest_boundary<'a>(
    clauses: impl IntoIterator<Item = &'a LeafScorer>,
    doc_id: u64,
) -> Option<u64> {
    let mut nearest: Option<u64> = None;
    for clause in clauses {
        let boundary = clause.next_block_boundary(doc_id)?;
        nearest = Some(nearest.map_or(boundary, |other| other.min(boundary)));
    }
    nearest
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::Arc;

    use super::*;
    use crate::Document;
    use crate::data::{DataValue, GeoPoint};
    use crate::lexical::core::field::{FieldOption, GeoOption};
    use crate::lexical::index::inverted::searcher::InvertedIndexSearcher;
    use crate::lexical::query::Query;
    use crate::lexical::query::boolean::{BooleanClause, BooleanQuery, Occur};
    use crate::lexical::query::collector::{Collector, TopDocsCollector};
    use crate::lexical::query::geo::{GeoBoundingBoxQuery, GeoDistanceQuery};
    use crate::lexical::query::geo_doc_values::test_support::{
        Op, count, new_store, readers, targets, uniform,
    };
    use crate::lexical::query::graph_phrase::test_support::Lcg;
    use crate::lexical::query::graph_phrase::tests::{
        confirmed_moves_disagree, two_phase_moves_disagree,
    };
    use crate::lexical::query::phrase::PhraseQuery;
    use crate::lexical::query::phrase::test_hooks::candidates_checked;
    use crate::lexical::query::scorer::clause_matcher_scorer;
    use crate::lexical::query::term::TermQuery;
    use crate::lexical::reader::LexicalIndexReader;
    use crate::lexical::search::searcher::TrackTotalHits;
    use crate::lexical::{LexicalIndexConfig, LexicalSearchRequest, LexicalStore};
    use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
    use Occur::{Filter, Must, MustNot, Should};

    /// The words of [`random_store`], the commonest first, none of them a
    /// stop word. "none" is in no document.
    const WORDS: [&str; 5] = ["filler", "red", "green", "blue", "none"];

    /// 900 documents in `segments` segments. `body` holds 3 to 30 of
    /// [`WORDS`], drawn from weights that change every 60 documents, so that
    /// the blocks of a term's list have bounds of their own, and one
    /// document in 16 begins with "red green" repeated; three in four have a
    /// random point in `location`. Some documents are deleted.
    fn random_store(segments: u64) -> LexicalStore {
        const DOCS: u64 = 900;
        let mut rng = Lcg(2121 + segments);
        let mut weights = [40, 0, 0, 0];
        let mut batches: Vec<Vec<Op>> = Vec::new();
        for id in 0..DOCS {
            if id % 60 == 0 {
                for weight in &mut weights[1..] {
                    *weight = [1, 5, 20, 60][rng.below(4) as usize];
                }
            }
            if id % (DOCS / segments) == 0 {
                batches.push(Vec::new());
            }
            let mut words = Vec::new();
            if rng.below(16) == 0 {
                words.extend(["red", "green"].repeat(1 + rng.below(6) as usize));
            }
            for _ in 0..3 + rng.below(28) {
                let mut pick = rng.below(weights.iter().sum());
                let mut word = 0;
                while pick >= weights[word] {
                    pick -= weights[word];
                    word += 1;
                }
                words.push(WORDS[word]);
            }
            let point = GeoPoint::new(37.0 + uniform(&mut rng), 137.0 + uniform(&mut rng));
            let location = (rng.below(4) > 0).then_some(DataValue::Geo(point));
            let batch = batches.last_mut().unwrap();
            batch.push(Op::Put(id, words.join(" "), location));
        }
        batches.push((0..40).map(|_| Op::Delete(rng.below(DOCS))).collect());
        new_store(FieldOption::Geo(GeoOption::default()), batches)
    }

    /// The leaves of the random queries: each word alone, one of them
    /// boosted, two phrases, and three geo queries, of which the box scores
    /// alike.
    fn leaves() -> Vec<Box<dyn Query>> {
        let mut leaves: Vec<Box<dyn Query>> = Vec::new();
        for word in WORDS {
            leaves.push(Box::new(TermQuery::new("body", word)));
        }
        leaves.push(Box::new(TermQuery::new("body", "blue").with_boost(2.5)));
        for slop in [0, 2] {
            let words = vec!["red".to_string(), "green".to_string()];
            leaves.push(Box::new(PhraseQuery::new("body", words).with_slop(slop)));
        }
        let center = GeoPoint::new(37.5, 137.5);
        for radius in [10_000.0, 45_000.0] {
            leaves.push(Box::new(GeoDistanceQuery::new("location", center, radius)));
        }
        leaves.push(Box::new(
            GeoBoundingBoxQuery::within_bounding_box("location", 37.1, 137.1, 37.8, 137.9).unwrap(),
        ));
        leaves
    }

    /// A random query.
    #[derive(Debug)]
    enum Case {
        /// One of [`leaves`], by index.
        Leaf(usize),
        Boolean {
            minimum: usize,
            boost: f32,
            clauses: Vec<(Occur, Case)>,
        },
    }

    impl Case {
        /// A Boolean of one to five clauses, with Boolean clauses down to
        /// `depth` levels below it. A third have no required clause.
        fn random(rng: &mut Lcg, leaves: usize, depth: usize) -> Case {
            let occurs = if rng.below(3) == 0 {
                [Should, Should, Should, Should, Should, MustNot]
            } else {
                [Must, Must, Should, Should, Filter, MustNot]
            };
            let clauses: Vec<(Occur, Case)> = (0..1 + rng.below(5))
                .map(|_| {
                    let occur = occurs[rng.below(6) as usize];
                    let case = if depth > 0 && rng.below(3) == 0 {
                        Case::random(rng, leaves, depth - 1)
                    } else {
                        Case::Leaf(rng.below(leaves as u64) as usize)
                    };
                    (occur, case)
                })
                .collect();
            let shoulds = clauses.iter().filter(|(occur, _)| *occur == Should);
            Case::Boolean {
                minimum: ([0, 0, 0, 1, 2][rng.below(5) as usize]).min(shoulds.count()),
                boost: [1.0, 1.0, 0.3][rng.below(3) as usize],
                clauses,
            }
        }

        fn query(&self, leaves: &[Box<dyn Query>]) -> Box<dyn Query> {
            match self {
                Case::Leaf(leaf) => leaves[*leaf].clone_box(),
                Case::Boolean {
                    minimum,
                    boost,
                    clauses,
                } => {
                    let mut query = BooleanQuery::new()
                        .with_minimum_should_match(*minimum)
                        .with_boost(*boost);
                    for (occur, case) in clauses {
                        query.add_clause(BooleanClause::new(case.query(leaves), *occur));
                    }
                    Box::new(query)
                }
            }
        }

        /// The documents the query matches among the `live` ones, with their
        /// scores, from those of its leaves.
        fn reference(
            &self,
            leaves: &[BTreeMap<u64, f32>],
            live: &BTreeSet<u64>,
        ) -> BTreeMap<u64, f32> {
            let (minimum, boost, clauses) = match self {
                Case::Leaf(leaf) => return leaves[*leaf].clone(),
                Case::Boolean {
                    minimum,
                    boost,
                    clauses,
                } => (*minimum, *boost, clauses),
            };
            let found: Vec<(Occur, BTreeMap<u64, f32>)> = clauses
                .iter()
                .map(|(occur, case)| (*occur, case.reference(leaves, live)))
                .collect();
            let of = |occurs: &[Occur]| -> Vec<&BTreeMap<u64, f32>> {
                let of = found.iter().filter(|(occur, _)| occurs.contains(occur));
                of.map(|(_, docs)| docs).collect()
            };
            let (required, shoulds, excluded) =
                (of(&[Must, Filter]), of(&[Should]), of(&[MustNot]));
            let any_of_shoulds = required.is_empty() && !shoulds.is_empty();
            live.iter()
                .filter(|doc| {
                    let matched = shoulds.iter().filter(|docs| docs.contains_key(doc)).count();
                    required.iter().all(|docs| docs.contains_key(doc))
                        && matched >= minimum.max(usize::from(any_of_shoulds))
                        && !excluded.iter().any(|docs| docs.contains_key(doc))
                })
                .map(|doc| {
                    let scores = of(&[Must, Should]);
                    let scores = scores.iter().filter_map(|docs| docs.get(doc));
                    (*doc, scores.fold(0.0, |total, score| total + score) * boost)
                })
                .collect()
        }
    }

    /// The matches of `query` on `target`, in its matcher's order, with what
    /// each one's score is made from, for the tests of its moves, and with
    /// its score. A Boolean's frequency depends on the clauses it has asked,
    /// and no score is made from it: it is 0, not to be compared.
    #[allow(clippy::type_complexity)]
    fn walk(
        query: &dyn Query,
        target: &dyn LexicalIndexReader,
    ) -> (Vec<(u64, u32, f32)>, Vec<(u64, f32)>, Box<dyn Scorer>) {
        let (mut matcher, scorer) = query.matcher_scorer(target).unwrap();
        let (mut moves, mut scores) = (Vec::new(), Vec::new());
        while !matcher.is_exhausted() && matcher.doc_id() != u64::MAX {
            let doc = matcher.doc_id();
            let input = matcher.score_input().unwrap();
            moves.push((doc, 0, input));
            scores.push((doc, scorer.score(doc, input, None).unwrap()));
            if !matcher.next().unwrap() {
                break;
            }
        }
        (moves, scores, scorer)
    }

    fn bits(scores: &[(u64, f32)]) -> Vec<(u64, u32)> {
        let bits = scores.iter().map(|&(doc, score)| (doc, score.to_bits()));
        bits.collect()
    }

    /// Issue #2121: random Boolean queries, nested down to three levels, of
    /// words, phrases and geo queries, with every kind of clause, a
    /// `minimum_should_match` and boosts, match the documents a reference
    /// made from the clauses matches, with the bits of its scores: over one
    /// segment, over three together and each alone, by a walk and by random
    /// moves, as a query and as a clause moved in two phases. Every bound of
    /// a scorer is at least the scores it bounds. The searches of the store
    /// return the reference's top 10 and its count.
    #[test]
    fn random_boolean_queries_score_the_sum_of_their_clauses() {
        let leaves = leaves();
        let mut rng = Lcg(2121);
        let cases: Vec<Case> = (0..250)
            .map(|_| Case::random(&mut rng, leaves.len(), 2))
            .collect();
        // Queries that match, matches, and block boundaries within them.
        let (mut matching, mut matches, mut boundaries) = (0, 0, 0);
        for segments in [1, 3] {
            let store = random_store(segments);
            let (reader, views) = readers(&store);
            // Each target's references, for the searches: a search of
            // several segments scores each on its own.
            let mut by_target: Vec<Vec<Vec<(u64, f32)>>> = Vec::new();
            for (name, target) in targets(reader.as_ref(), &views) {
                let live: BTreeSet<u64> = target.live_doc_ids().unwrap().into_iter().collect();
                let leaf_scores: Vec<BTreeMap<u64, f32>> = leaves
                    .iter()
                    .map(|leaf| walk(leaf.as_ref(), target).1.into_iter().collect())
                    .collect();
                for (leaf, scores) in leaves.iter().zip(&leaf_scores) {
                    let leaf = leaf.description();
                    let none = leaf.contains("none");
                    assert_eq!(scores.is_empty(), none, "the premise: {leaf} on {name}");
                }
                let mut references = Vec::new();
                for (n, case) in cases.iter().enumerate() {
                    let at = format!("query {n} on {name} of {segments}: {case:?}");
                    let query = case.query(&leaves);
                    let want: Vec<(u64, f32)> =
                        case.reference(&leaf_scores, &live).into_iter().collect();
                    let (moves, got, mut scorer) = walk(query.as_ref(), target);
                    assert_eq!(bits(&got), bits(&want), "{at}");
                    matching += usize::from(!want.is_empty());
                    matches += want.len();

                    let (mut matcher, _) = query.matcher_scorer(target).unwrap();
                    let fault = confirmed_moves_disagree(matcher.as_mut(), &moves, &mut rng);
                    assert_eq!(fault, None, "{at}");
                    let (mut matcher, _) =
                        clause_matcher_scorer(target, query.as_ref(), true).unwrap();
                    let fault = two_phase_moves_disagree(matcher.as_mut(), &moves, None, &mut rng);
                    assert!(fault.is_ok(), "{at}: as a clause: {fault:?}");

                    let ceiling = scorer.max_score();
                    let mut left = f32::NEG_INFINITY;
                    for &(doc, score) in got.iter().rev() {
                        left = left.max(score);
                        let bound = scorer.block_max_score_at(doc);
                        assert!(
                            left <= bound && bound <= ceiling,
                            "{at}: {left} from {doc} on, bounds {bound} and {ceiling}"
                        );
                    }
                    let mut block = (0, f32::INFINITY);
                    for &(doc, score) in &got {
                        let bound = scorer.current_block_max_score(doc);
                        let end = scorer.next_block_boundary(doc).unwrap_or(doc);
                        assert!(score <= bound, "{at}: {score} at {doc}, bound {bound}");
                        assert!(
                            doc >= block.0 || score <= block.1,
                            "{at}: {score} at {doc}, before the boundary {}",
                            block.0
                        );
                        boundaries += usize::from(doc >= block.0 && block.0 > 0);
                        block = (end, bound);
                    }
                    // A new boost is a bound's too, in the block at hand.
                    if let Some(&(doc, _)) = got.last() {
                        let bound = scorer.current_block_max_score(doc);
                        scorer.set_boost(scorer.boost() * 2.0);
                        assert_eq!(scorer.current_block_max_score(doc), bound * 2.0, "{at}");
                    }
                    references.push(want);
                }
                by_target.push(references);
            }

            for (n, case) in cases.iter().enumerate() {
                let query = case.query(&leaves);
                let searched = if segments == 1 {
                    &by_target[..1]
                } else {
                    &by_target[1..]
                };
                let mut want: Vec<(u64, f32)> =
                    searched.iter().flat_map(|found| found[n].clone()).collect();
                want.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                let all = want.len() as u64;
                want.truncate(10);
                for total in [TrackTotalHits::Disabled, TrackTotalHits::Exact] {
                    let request = LexicalSearchRequest::new(query.clone_box())
                        .limit(10)
                        .track_total_hits(total);
                    let hits = store.search(request).unwrap().hits;
                    let got: Vec<(u64, f32)> =
                        hits.iter().map(|hit| (hit.doc_id, hit.score)).collect();
                    assert_eq!(
                        bits(&got),
                        bits(&want),
                        "query {n} over {segments} segments, {total:?}: {case:?}"
                    );
                }
                assert_eq!(count(&store, query.as_ref()), all, "query {n}: {case:?}");
            }
        }
        // The cases do what they are for.
        assert!(
            matching > 600 && matches > 50_000 && boundaries > 1_000,
            "{matching} queries match {matches} documents, across {boundaries} boundaries"
        );
    }

    /// A Boolean query of `clauses`.
    fn boolean(clauses: Vec<(Occur, Box<dyn Query>)>) -> Box<dyn Query> {
        let mut query = BooleanQuery::new();
        for (occur, clause) in clauses {
            query.add_clause(BooleanClause::new(clause, occur));
        }
        Box::new(query)
    }

    /// Issue #2121: the matcher of a Boolean query finds documents before
    /// the query gives it the clauses' scorers, and does not score one: the
    /// score is an error, never 0. It scores once it has them, an excluding
    /// matcher's too.
    #[test]
    fn a_match_is_not_scored_without_the_clauses_scorers() {
        let store = random_store(1);
        let (reader, _) = readers(&store);
        let word = |word: &str| -> Box<dyn Query> { Box::new(TermQuery::new("body", word)) };
        let all = || vec![(Must, word("red")), (Must, word("green"))];
        let any = || vec![(Should, word("red")), (Should, word("green"))];
        let without = |mut clauses: Vec<(Occur, Box<dyn Query>)>| {
            clauses.push((MustNot, word("blue")));
            clauses
        };
        for clauses in [all(), any(), without(all()), without(any())] {
            let query = boolean(clauses);
            let name = query.description();
            let (mut matcher, scorer) = query.clause_matcher(reader.as_ref(), false).unwrap();
            assert!(scorer.is_none() && !matcher.is_exhausted(), "{name}");
            let error = matcher.score_input().unwrap_err().to_string();
            assert!(error.contains("no scorers"), "{name}: {error}");

            let scorer = query
                .clause_scorer(reader.as_ref(), matcher.as_mut())
                .unwrap();
            let doc = matcher.doc_id();
            let input = matcher.score_input().unwrap();
            let want = query.scorer(reader.as_ref()).unwrap();
            assert_eq!(
                scorer.score(doc, input, None).unwrap().to_bits(),
                want.score(doc, 1.0, None).unwrap().to_bits(),
                "{name}: at {doc}"
            );
        }
    }

    /// Boolean queries of `query`, by name, at up to three levels, each
    /// matching the documents of `query` with "every".
    fn nestings(query: impl Fn() -> Box<dyn Query>) -> Vec<(&'static str, Box<dyn Query>)> {
        let term = |word: &str| -> Box<dyn Query> { Box::new(TermQuery::new("body", word)) };
        let and = || boolean(vec![(Must, query()), (Must, term("every"))]);
        let or = || boolean(vec![(Should, query()), (Should, term("gold"))]);
        let and_or = || boolean(vec![(Must, and()), (Should, term("gold"))]);
        let filter = || (Filter, term("every"));
        vec![
            ("+query +every", and()),
            (
                "+query gold #every",
                boolean(vec![(Must, query()), (Should, term("gold")), filter()]),
            ),
            (
                "query gold -none",
                boolean(vec![
                    (Should, query()),
                    (Should, term("gold")),
                    (MustNot, term("none")),
                ]),
            ),
            (
                "+every (+query +every)",
                boolean(vec![(Must, term("every")), (Should, and())]),
            ),
            (
                "+(+query +every) #every",
                boolean(vec![(Must, and()), filter()]),
            ),
            (
                "+(query gold) +every",
                boolean(vec![(Must, or()), (Must, term("every"))]),
            ),
            (
                "+(+(+query +every) gold) #every",
                boolean(vec![(Must, and_or()), filter()]),
            ),
        ]
    }

    /// Issue #2121: a Boolean query checks a phrase's positions once for each
    /// document it finds, the matcher that finds it scoring it, however the
    /// phrase is nested. A search skips blocks by the bounds of the clauses,
    /// however they are nested: the first 10 and the last 10 of 1,000
    /// documents are the best, the last ones above the first, so that only
    /// the bounds of the blocks between them tell that they can be skipped.
    #[test]
    fn a_nested_clause_is_checked_once_and_its_blocks_are_skipped() {
        /// Counts the documents given to its collector.
        #[derive(Debug)]
        struct Counting(TopDocsCollector, usize);

        impl Collector for Counting {
            fn collect(&mut self, doc_id: u64, score: f32) -> Result<()> {
                self.1 += 1;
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
            fn reset(&mut self) {
                self.0.reset();
            }
            fn min_competitive(&self) -> f32 {
                self.0.min_competitive()
            }
        }

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        for id in 0..1_000 {
            let body = match id {
                0..10 => format!("red green every gold {}", "filler ".repeat(4)),
                990.. => "red green red green red green every gold".to_string(),
                _ => format!("red green every {}", "filler ".repeat(20)),
            };
            let doc = Document::builder().add_text("body", body).build();
            store.upsert_document(id, doc).unwrap();
        }
        store.commit().unwrap();
        let searcher = InvertedIndexSearcher::from_arc(store.reader_for_tests().unwrap());

        for (name, query) in nestings(|| {
            let words = vec!["red".to_string(), "green".to_string()];
            Box::new(PhraseQuery::new("body", words))
        }) {
            let before = candidates_checked();
            let all = searcher
                .search_with_collector(query, TopDocsCollector::new(5_000))
                .unwrap()
                .results();
            assert_eq!(
                (candidates_checked() - before, all.len()),
                (1_000, 1_000),
                "{name}: checked, found"
            );
        }

        for (name, query) in nestings(|| Box::new(TermQuery::new("body", "red"))) {
            let scored = |k: usize| {
                let counting = Counting(TopDocsCollector::new(k), 0);
                let counting = searcher
                    .search_with_collector(query.clone_box(), counting)
                    .unwrap();
                (counting.1, counting.0.results())
            };
            let (all, found) = scored(5_000);
            assert_eq!((all, found.len()), (1_000, 1_000), "{name}: scored, found");
            let (some, found) = scored(3);
            assert!(
                some < 500 && found.len() == 3 && found.iter().all(|hit| hit.doc_id >= 990),
                "{name}: {some} scored for {found:?}"
            );
        }
    }
}
