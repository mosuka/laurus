//! Boolean query implementation for combining multiple queries.

use std::sync::Arc;

use crate::error::Result;
use crate::lexical::index::inverted::filter_docs::FilterDocs;
use crate::lexical::index::inverted::per_segment_view::PerSegmentReaderView;
use crate::lexical::index::inverted::query_cache::OnMiss;
use crate::lexical::index::inverted::reader::InvertedIndexReader;
use crate::lexical::query::clause_sum::{
    ClauseSumMatcher, ClauseSumScorer, ConjunctionScores, DisjunctionScores, ScoredClause,
};
use crate::lexical::query::constant_score::ConstantScoreQuery;
use crate::lexical::query::matcher::{
    ConjunctionMatcher, ConjunctionNotMatcher, DisjunctionMatcher, EmptyMatcher, LeafMatcher,
    Matcher, MinShouldMatchMatcher, PreComputedMatcher,
};
use crate::lexical::query::scorer::{ConstantScorer, LeafScorer, Scorer, clause_matcher_scorer};
use crate::lexical::query::{
    ClauseMatcher, HighlightTerm, MatcherScorer, NearestScope, Query, QueryShape, check_query_boost,
};
use crate::lexical::reader::LexicalIndexReader;

/// Occurrence requirements for boolean clauses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Occur {
    /// The clause must match (equivalent to AND).
    Must,
    /// The clause should match (equivalent to OR).
    Should,
    /// The clause must not match (equivalent to NOT).
    MustNot,
    /// The clause must match but does not contribute to scoring.
    /// Used for filtering results without affecting relevance scores.
    Filter,
}

/// A clause in a boolean query.
///
/// `query` is stored as `Arc<dyn Query>` so cloning a clause — and by
/// extension cloning a [`BooleanQuery`] — is a refcount bump rather
/// than a deep `clone_box()` of the entire subtree (#413). External
/// constructors continue to accept `Box<dyn Query>` for backwards
/// compatibility; the box is converted into an `Arc` once at clause
/// construction.
#[derive(Debug, Clone)]
pub struct BooleanClause {
    /// The query for this clause.
    pub query: Arc<dyn Query>,
    /// The occurrence requirement.
    pub occur: Occur,
}

impl BooleanClause {
    /// Create a new boolean clause.
    pub fn new(query: Box<dyn Query>, occur: Occur) -> Self {
        BooleanClause {
            query: Arc::<dyn Query>::from(query),
            occur,
        }
    }

    /// Create a MUST clause.
    pub fn must(query: Box<dyn Query>) -> Self {
        BooleanClause::new(query, Occur::Must)
    }

    /// Create a SHOULD clause.
    pub fn should(query: Box<dyn Query>) -> Self {
        BooleanClause::new(query, Occur::Should)
    }

    /// Create a MUST_NOT clause.
    pub fn must_not(query: Box<dyn Query>) -> Self {
        BooleanClause::new(query, Occur::MustNot)
    }

    /// Create a FILTER clause (matches like Must but does not affect scoring).
    pub fn filter(query: Box<dyn Query>) -> Self {
        BooleanClause::new(query, Occur::Filter)
    }
}

/// A boolean query that combines multiple queries with boolean logic.
#[derive(Debug)]
pub struct BooleanQuery {
    /// The clauses in this boolean query.
    clauses: Vec<BooleanClause>,
    /// The boost factor for this query.
    boost: f32,
    /// Minimum number of should clauses that must match (see
    /// [`with_minimum_should_match`](Self::with_minimum_should_match)).
    minimum_should_match: usize,
}

impl BooleanQuery {
    /// Create a new empty boolean query.
    pub fn new() -> Self {
        BooleanQuery {
            clauses: Vec::new(),
            boost: 1.0,
            minimum_should_match: 0,
        }
    }

    /// Add a clause to this boolean query.
    pub fn add_clause(&mut self, clause: BooleanClause) {
        self.clauses.push(clause);
    }

    /// Add a MUST clause.
    pub fn add_must(&mut self, query: Box<dyn Query>) {
        self.add_clause(BooleanClause::must(query));
    }

    /// Add a SHOULD clause.
    pub fn add_should(&mut self, query: Box<dyn Query>) {
        self.add_clause(BooleanClause::should(query));
    }

    /// Add a MUST_NOT clause.
    pub fn add_must_not(&mut self, query: Box<dyn Query>) {
        self.add_clause(BooleanClause::must_not(query));
    }

    /// Add a FILTER clause (matches like Must but does not affect scoring).
    pub fn add_filter(&mut self, query: Box<dyn Query>) {
        self.add_clause(BooleanClause::filter(query));
    }

    /// Set the boost factor.
    pub fn with_boost(mut self, boost: f32) -> Self {
        self.boost = boost;
        self
    }

    /// Set the minimum number of should clauses that must match.
    ///
    /// A document matches when it matches every `Must` and `Filter` clause,
    /// no `MustNot` clause, and at least `minimum` of the `Should` clauses,
    /// as Lucene's `minimumNumberShouldMatch`. A value above the number of
    /// `Should` clauses matches nothing, a value of 1 with no `Should`
    /// clause too, and a value equal to it requires every `Should` clause.
    /// The default, 0, makes the `Should` clauses optional when there is a
    /// `Must` or `Filter` clause, and requires one of them otherwise, as a
    /// value of 1 does.
    pub fn with_minimum_should_match(mut self, minimum: usize) -> Self {
        self.minimum_should_match = minimum;
        self
    }

    /// Get the clauses.
    pub fn clauses(&self) -> &[BooleanClause] {
        &self.clauses
    }

    /// Get the minimum should match value.
    pub fn minimum_should_match(&self) -> usize {
        self.minimum_should_match
    }

    /// Check if this query is empty.
    pub fn is_empty(&self) -> bool {
        self.clauses.is_empty()
    }

    /// Get clauses by occurrence type.
    pub fn clauses_by_occur(&self, occur: Occur) -> Vec<&BooleanClause> {
        self.clauses.iter().filter(|c| c.occur == occur).collect()
    }
}

impl Default for BooleanQuery {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for BooleanQuery {
    fn clone(&self) -> Self {
        // Cloning is now a refcount bump per clause: `BooleanClause`
        // derives `Clone` and `clause.query` is `Arc<dyn Query>` so
        // there is no deep `clone_box()` walk through the subtree
        // anymore (#413).
        BooleanQuery {
            clauses: self.clauses.clone(),
            boost: self.boost,
            minimum_should_match: self.minimum_should_match,
        }
    }
}

/// The documents of the cached doc-id set for `query` when `reader` exposes a
/// snapshot query/filter cache (#578/#764).
///
/// Reachable on the cross-segment [`InvertedIndexReader`], which gives the set
/// of the whole index, and on the per-segment fanout
/// [`PerSegmentReaderView`], which gives its segment's share of that set
/// (Issue #1743), so the set holds only documents the reader's own matchers
/// could return. Returns `None` when no cache is reachable or kept, or when
/// another caller is computing the set (Issue #1884), so the caller falls back
/// to the query's normal matcher, and as `on_miss` asks.
pub(crate) fn cached_filter_docs(
    query: &dyn Query,
    reader: &dyn LexicalIndexReader,
    on_miss: OnMiss,
) -> Result<Option<FilterDocs>> {
    if let Some(inverted) = reader.as_any().downcast_ref::<InvertedIndexReader>() {
        return Ok(inverted
            .cached_matching_doc_ids(query, None, on_miss)?
            .map(|filter| FilterDocs::new(Arc::clone(filter.docs()), reader.doc_count())));
    }
    if let Some(view) = reader.as_any().downcast_ref::<PerSegmentReaderView>() {
        return view.matching_doc_ids(query, on_miss);
    }
    Ok(None)
}

/// Build the matcher for a single boolean clause, reusing the snapshot-scoped
/// filter cache for cacheable `Occur::Filter` clauses (#764).
///
/// A Filter clause selects documents without contributing to scoring, so its
/// matched set can be served from the cache as a `RoaringTreemap` and read
/// there by the membership-only matcher of [`FilterDocs`] instead of re-walking
/// posting lists. Any non-Filter clause, an uncacheable query
/// ([`Query::cache_key`] is `None`), or a reader without a reachable cache
/// falls back to the query's normal matcher — so behaviour is unchanged there.
/// So does a cacheable Filter clause whose set another caller is computing
/// (Issue #1884).
///
/// With `two_phase`, for a consumer that moves the matcher in two phases
/// (Issue #579), a clause not served from the cache gives its two-phase
/// matcher, not moved to a match, when it has one.
fn lone_required_matcher(
    clause: &BooleanClause,
    reader: &dyn LexicalIndexReader,
    two_phase: bool,
) -> Result<Box<dyn Matcher>> {
    if let Some(matcher) = cached_filter_matcher(clause, reader)? {
        return Ok(matcher);
    }
    if two_phase {
        two_phase_or_matcher(clause.query.as_ref(), reader)
    } else {
        clause.query.matcher(reader)
    }
}

/// The matcher of a cacheable `Occur::Filter` clause whose matched set the
/// snapshot's filter cache serves (#764), membership only, or `None` for
/// any other clause, or when no cache is reachable or another caller is
/// computing the set (Issue #1884).
fn cached_filter_matcher(
    clause: &BooleanClause,
    reader: &dyn LexicalIndexReader,
) -> Result<Option<Box<dyn Matcher>>> {
    if clause.occur != Occur::Filter || clause.query.cache_key().is_none() {
        return Ok(None);
    }
    let docs = cached_filter_docs(clause.query.as_ref(), reader, OnMiss::Compute)?;
    Ok(docs.map(FilterDocs::matcher))
}

/// The matchers of a conjunction's `required` clauses, each its two-phase
/// matcher (Issue #579) or its cached set, in the clauses' order; `None`
/// when one of them can match nothing. With `scored`, a `Must` clause that
/// makes its scorer with its matcher gives both (Issue #2121).
///
/// The clauses are made in their order, but a `Filter` clause after the
/// others (Issue #2121): it is looked up in the filter cache, which a clause
/// that matches nothing spares, as over many small segments one often does. A
/// clause with an [`index_cost_estimate`](Query::index_cost_estimate),
/// such as a geo query, is made after all of them (Issue #1951), in the order
/// of the estimates. Its lead is the cheapest of the clauses that give their
/// documents: those without an estimate, and those before it that walk
/// their index; a clause that checks from DocValues gives none, as its
/// approximation is every id. It checks the lead's documents from DocValues
/// when that costs less than its index, as
/// [`doc_values_matcher_scorer`](Query::doc_values_matcher_scorer) decides,
/// so that the first, without a lead, walks its index, and of two geo
/// clauses at least one walks.
fn conjunction_matchers(
    required: &[&BooleanClause],
    reader: &dyn LexicalIndexReader,
    scored: bool,
) -> Result<Option<Vec<ClauseMatcher>>> {
    let make = |clause: &BooleanClause| -> Result<ClauseMatcher> {
        if scored && clause.occur == Occur::Must {
            clause.query.clause_matcher(reader, true)
        } else {
            Ok((two_phase_or_matcher(clause.query.as_ref(), reader)?, None))
        }
    };
    let mut made: Vec<Option<ClauseMatcher>> = Vec::new();
    made.resize_with(required.len(), || None);
    let slots = |filters: bool| {
        let clauses = required.iter().enumerate();
        clauses.filter(move |(_, clause)| (clause.occur == Occur::Filter) == filters)
    };
    let mut deferred = Vec::new();
    // The cost of the cheapest clause that gives its documents.
    let mut lead_cost = u64::MAX;
    for (slot, &clause) in slots(false).chain(slots(true)) {
        let clause_made = match cached_filter_matcher(clause, reader)? {
            Some(matcher) => (matcher, None),
            None => {
                if let Some(estimate) = clause.query.index_cost_estimate(reader)? {
                    deferred.push((slot, estimate));
                    continue;
                }
                make(clause)?
            }
        };
        if clause_made.0.is_exhausted() {
            return Ok(None);
        }
        lead_cost = lead_cost.min(clause_made.0.cost());
        made[slot] = Some(clause_made);
    }
    // By the estimate, and in the clauses' order where they are equal.
    deferred.sort_by_key(|&(slot, estimate)| (estimate, slot));
    for (slot, estimate) in deferred {
        let clause = required[slot];
        let clause_made = match clause
            .query
            .doc_values_matcher_scorer(reader, lead_cost, estimate)?
        {
            Some((matcher, scorer)) => (matcher, Some(scorer)),
            None => {
                // It walks its index and gives its documents.
                let walked = make(clause)?;
                lead_cost = lead_cost.min(walked.0.cost());
                walked
            }
        };
        if clause_made.0.is_exhausted() {
            return Ok(None);
        }
        made[slot] = Some(clause_made);
    }
    Ok(Some(made.into_iter().flatten().collect()))
}

/// The smallest of `costs`, by slot, but the one at `slot`, and of `floor`:
/// the lead of the documents a scorer's clause at `slot` is asked about,
/// `floor` when no other clause leads (Issue #1951).
fn cheapest_but(costs: impl Iterator<Item = (usize, u64)>, slot: usize, floor: u64) -> u64 {
    costs
        .filter(|&(other, _)| other != slot)
        .fold(floor, |cheapest, (_, cost)| cheapest.min(cost))
}

/// The cost of the cheapest of a conjunction's clauses `made`, which bounds
/// the documents the conjunction gives.
fn cheapest(made: &[ClauseMatcher]) -> u64 {
    made.iter()
        .map(|(matcher, _)| matcher.cost())
        .min()
        .unwrap_or(0)
}

/// The conjunction of `matchers`: with `two_phase`, not moved to a match
/// (Issue #579).
fn conjunction(matchers: Vec<Box<dyn Matcher>>, two_phase: bool) -> Result<Box<dyn Matcher>> {
    Ok(Box::new(aligned(matchers, two_phase)?))
}

/// [`conjunction`], not boxed.
fn aligned(matchers: Vec<Box<dyn Matcher>>, two_phase: bool) -> Result<ConjunctionMatcher> {
    if two_phase {
        ConjunctionMatcher::approximate(matchers)
    } else {
        ConjunctionMatcher::new(matchers)
    }
}

/// The exclusion of `negatives` from `positive`: with `two_phase`, not moved
/// to a match (Issue #579).
fn exclusion(
    positive: Box<dyn Matcher>,
    negatives: Vec<Box<dyn Matcher>>,
    two_phase: bool,
) -> Result<Box<dyn Matcher>> {
    Ok(Box::new(if two_phase {
        ConjunctionNotMatcher::approximate(positive, negatives)?
    } else {
        ConjunctionNotMatcher::new(positive, negatives)?
    }))
}

/// The matchers a document must match for `minimum` (2 or more) of the
/// `Should` clauses whose `matchers`, not moved to a match, are not
/// exhausted (Issue #2035), or `None` when fewer clauses are left than
/// `minimum`, so that nothing matches: each of them when exactly as many are
/// left, as Lucene then requires every `SHOULD` clause, and otherwise one
/// [`MinShouldMatchMatcher`], on its first match with `confirmed`, else on
/// its first candidate. The clauses are counted in each reader, so a clause
/// a segment does not hold does not count there.
fn counted_should_matchers(
    matchers: Vec<Box<dyn Matcher>>,
    minimum: usize,
    confirmed: bool,
) -> Result<Option<Vec<Box<dyn Matcher>>>> {
    debug_assert!(minimum >= 2);
    if matchers.len() < minimum {
        return Ok(None);
    }
    if matchers.len() == minimum {
        return Ok(Some(matchers));
    }
    let matcher = if confirmed {
        MinShouldMatchMatcher::new(matchers, minimum)?
    } else {
        MinShouldMatchMatcher::approximate(matchers, minimum)?
    };
    Ok(Some(vec![Box::new(matcher)]))
}

/// The query's two-phase matcher, not moved to a match, for a consumer that
/// moves it in two phases (Issue #579), or else its matcher.
fn two_phase_or_matcher(
    query: &dyn Query,
    reader: &dyn LexicalIndexReader,
) -> Result<Box<dyn Matcher>> {
    match query.two_phase_matcher(reader)? {
        Some(matcher) => Ok(matcher),
        None => query.matcher(reader),
    }
}

/// The matcher of a `MustNot` clause excluded from the documents of a
/// positive matcher of `lead_cost`: the exclusion asks it only about those
/// documents, so a clause with an
/// [`index_cost_estimate`](Query::index_cost_estimate), such as a geo query,
/// checks them from DocValues when that costs less than its index, as
/// [`doc_values_matcher_scorer`](Query::doc_values_matcher_scorer) decides
/// (Issue #1951); otherwise its two-phase matcher. An excluded clause leads
/// no other, so the excluded clauses do not decide in any order.
fn excluded_matcher(
    query: &dyn Query,
    reader: &dyn LexicalIndexReader,
    lead_cost: u64,
) -> Result<Box<dyn Matcher>> {
    if let Some(estimate) = query.index_cost_estimate(reader)?
        && let Some((matcher, _)) = query.doc_values_matcher_scorer(reader, lead_cost, estimate)?
    {
        return Ok(matcher);
    }
    two_phase_or_matcher(query, reader)
}

impl BooleanQuery {
    /// The clauses that the nearest queries this one holds pick among the
    /// matches of (Issue #2142): those that every match of this query
    /// matches, or does not.
    ///
    /// They are the `Must`, `Filter` and `MustNot` clauses, and the `Should`
    /// clauses as far as a match needs some of them, in a query of their own:
    /// `minimum_should_match` of them, and one at least where no clause is
    /// required. A clause that holds a nearest query is not among them: two
    /// nearest queries do not narrow each other. Such a `Should` clause may be
    /// one of those that a document matches, so the others need one fewer.
    fn clauses_around_nearest(&self) -> Vec<BooleanClause> {
        let mut around = Vec::new();
        let mut should = BooleanQuery::new();
        let required = |clause: &BooleanClause| matches!(clause.occur, Occur::Must | Occur::Filter);
        let mut minimum = self.minimum_should_match;
        if !self.clauses.iter().any(required) {
            minimum = minimum.max(1);
        }
        for clause in &self.clauses {
            let nearest = clause.query.has_nearest();
            match clause.occur {
                Occur::Should if nearest => minimum = minimum.saturating_sub(1),
                Occur::Should => should.add_clause(clause.clone()),
                _ if nearest => {}
                _ => around.push(clause.clone()),
            }
        }
        if minimum > 0 && !should.is_empty() {
            let should = should.with_minimum_should_match(minimum);
            around.push(BooleanClause::must(Box::new(should)));
        }
        around
    }

    /// This query with its nearest queries' documents, for a caller that
    /// matches it without a search, which picks them first (Issue #2142), or
    /// `None` when it holds no nearest query.
    fn picked_alone(&self, reader: &dyn LexicalIndexReader) -> Result<Option<Box<dyn Query>>> {
        if self.has_nearest() {
            self.pick_nearest(reader, &NearestScope::default())
        } else {
            Ok(None)
        }
    }

    /// The query's matcher: with `two_phase`, for a consumer that moves it
    /// in two phases (Issue #579), not moved to a match (see
    /// [`Query::two_phase_matcher`]); otherwise on its first match.
    ///
    /// Either way, a conjunction's clauses, the excluded clauses and the
    /// `Should` clauses under `minimum_should_match` are their two-phase
    /// matchers, which the conjunction, the exclusion, the disjunction and
    /// the [`MinShouldMatchMatcher`] that counts them move in two phases.
    ///
    /// A document matches `minimum_should_match` of the `Should` clauses
    /// (Issue #2035): with a value above their number, nothing matches; in
    /// a reader where exactly that many are not exhausted, each of them is
    /// required; with a value of 2 or more, below that number, a
    /// [`MinShouldMatchMatcher`] counts them.
    fn build_matcher(
        &self,
        reader: &dyn LexicalIndexReader,
        two_phase: bool,
    ) -> Result<Box<dyn Matcher>> {
        if self.clauses.is_empty() {
            return Ok(Box::new(EmptyMatcher::new()));
        }

        let must_clauses = self.clauses_by_occur(Occur::Must);
        let filter_clauses = self.clauses_by_occur(Occur::Filter);
        let should_clauses = self.clauses_by_occur(Occur::Should);
        let must_not_clauses = self.clauses_by_occur(Occur::MustNot);

        // A document must match `minimum_should_match` of the `Should`
        // clauses (Issue #2035): more than there are matches nothing, as in
        // Lucene, a value of 1 with no `Should` clause too.
        let minimum = self.minimum_should_match;
        if minimum > should_clauses.len() {
            return Ok(Box::new(EmptyMatcher::new()));
        }

        // Combine Must and Filter clauses for matching (Filter behaves like Must)
        let mut required_clauses: Vec<&BooleanClause> = Vec::new();
        required_clauses.extend(&must_clauses);
        required_clauses.extend(&filter_clauses);

        // Handle MUST/FILTER and MUST_NOT clauses
        if !required_clauses.is_empty()
            || (!must_not_clauses.is_empty() && should_clauses.is_empty())
        {
            // Create positive matcher from MUST and FILTER clauses, with the
            // documents its lead gives at most, the lead of an excluded
            // clause (Issue #1951): a conjunction's cost is its clauses' sum,
            // but it gives no more than its cheapest clause does.
            let (mut positive_matcher, mut positive_lead) = if !required_clauses.is_empty() {
                if required_clauses.len() == 1 {
                    // Single required clause
                    let matcher = lone_required_matcher(required_clauses[0], reader, two_phase)?;
                    let lead = matcher.cost();
                    (matcher, lead)
                } else {
                    // Multiple required clauses - use ConjunctionMatcher
                    let Some(made) = conjunction_matchers(&required_clauses, reader, false)? else {
                        return Ok(Box::new(EmptyMatcher::new()));
                    };
                    let lead = cheapest(&made);
                    let matchers = made.into_iter().map(|(matcher, _)| matcher).collect();
                    (conjunction(matchers, two_phase)?, lead)
                }
            } else {
                // No required clauses, but we have MUST_NOT clauses and no
                // SHOULD clauses: match every present, live document and
                // exclude the MUST_NOT matches. The universe is the ids
                // actually present in the reader (segment-bounded under the
                // fanout, correct for sparse id spaces) minus soft-deleted
                // docs — not the dense `0..max_doc()` range, which yielded
                // cross-segment, phantom, and deleted ids (#997). Each id is
                // checked against the deletions of the segment that holds
                // it, so another segment's bit for the same id cannot hide it
                // (Issue #1211).
                let matcher: Box<dyn Matcher> =
                    Box::new(PreComputedMatcher::new(reader.live_doc_ids()?));
                let lead = matcher.cost();
                (matcher, lead)
            };

            // With a `minimum_should_match`, which is no more than the
            // `Should` clauses (checked above), a document must also match
            // that many of them.
            if minimum > 0 {
                let mut should_matchers = Vec::new();
                for clause in &should_clauses {
                    let matcher = two_phase_or_matcher(clause.query.as_ref(), reader)?;
                    if !matcher.is_exhausted() {
                        should_matchers.push(matcher);
                    }
                }

                if minimum >= 2 {
                    // Counted (Issue #2035): each of them when exactly
                    // as many are left in this reader.
                    let Some(counted) = counted_should_matchers(should_matchers, minimum, false)?
                    else {
                        return Ok(Box::new(EmptyMatcher::new()));
                    };
                    for matcher in &counted {
                        positive_lead = positive_lead.min(matcher.cost());
                    }
                    let mut matchers = Vec::with_capacity(counted.len() + 1);
                    matchers.push(positive_matcher);
                    matchers.extend(counted);
                    positive_matcher = conjunction(matchers, two_phase)?;
                } else if !should_matchers.is_empty() {
                    let should_matcher = if should_matchers.len() == 1 {
                        should_matchers.into_iter().next().unwrap()
                    } else {
                        Box::new(DisjunctionMatcher::approximate(should_matchers))
                    };

                    // Combine MUST and SHOULD with ConjunctionMatcher
                    positive_lead = positive_lead.min(should_matcher.cost());
                    positive_matcher =
                        conjunction(vec![positive_matcher, should_matcher], two_phase)?;
                } else if !required_clauses.is_empty() {
                    // SHOULD clauses are exhausted but minimum_should_match requires them
                    // This means no documents can match
                    return Ok(Box::new(EmptyMatcher::new()));
                }
            }

            // The positive matcher is either the required-clause conjunction
            // or the present-live universe (MustNot-only shape); either way
            // `ConjunctionNotMatcher` applies the exclusions. #997 removed the
            // dense `NotMatcher` path, which walked `0..max_doc()` and broke
            // multi-segment MustNot-only results.
            self.without_excluded(positive_matcher, positive_lead, reader, two_phase)
        } else if !should_clauses.is_empty() {
            // SHOULD clauses (possibly with MUST_NOT). Counted ones, under a
            // `minimum_should_match` of 2 or more, are their two-phase
            // matchers, which the counting matcher confirms (Issue #2035).
            let counted = minimum >= 2;
            let mut should_matchers = Vec::new();
            for clause in &should_clauses {
                let matcher = if two_phase || counted {
                    two_phase_or_matcher(clause.query.as_ref(), reader)?
                } else {
                    clause.query.matcher(reader)?
                };
                if !matcher.is_exhausted() {
                    should_matchers.push(matcher);
                }
            }

            if should_matchers.is_empty() {
                return Ok(Box::new(EmptyMatcher::new()));
            }

            let positive_matcher = if counted {
                let Some(mut matchers) =
                    counted_should_matchers(should_matchers, minimum, !two_phase)?
                else {
                    return Ok(Box::new(EmptyMatcher::new()));
                };
                if matchers.len() == 1 {
                    matchers.pop().unwrap()
                } else {
                    conjunction(matchers, two_phase)?
                }
            } else if should_matchers.len() == 1 {
                should_matchers.into_iter().next().unwrap()
            } else if two_phase {
                Box::new(DisjunctionMatcher::approximate(should_matchers))
            } else {
                Box::new(DisjunctionMatcher::new(should_matchers))
            };

            // The matcher's cost bounds the documents it gives: the clauses'
            // sum for their disjunction.
            let lead = positive_matcher.cost();
            self.without_excluded(positive_matcher, lead, reader, two_phase)
        } else {
            Ok(Box::new(EmptyMatcher::new()))
        }
    }

    /// The documents of `positive` that no `MustNot` clause matches, where
    /// `positive` gives about `lead` documents at most: with `two_phase`,
    /// not moved to a match (Issue #579).
    ///
    /// With a `positive` that matches nothing, the excluded clauses are not
    /// made: a geo clause would read its column or walk its tree for nothing
    /// (Issue #1951).
    fn without_excluded(
        &self,
        positive: Box<dyn Matcher>,
        lead: u64,
        reader: &dyn LexicalIndexReader,
        two_phase: bool,
    ) -> Result<Box<dyn Matcher>> {
        if positive.is_exhausted() {
            return Ok(positive);
        }
        let negatives = self.excluded_matchers(reader, lead)?;
        if negatives.is_empty() {
            Ok(positive)
        } else {
            exclusion(positive, negatives, two_phase)
        }
    }

    /// The matchers of the `MustNot` clauses that match something in
    /// `reader`, to be asked, in two phases, about `lead` documents at most
    /// (see [`excluded_matcher`]).
    ///
    /// # Errors
    ///
    /// Returns a clause's error in making its matcher.
    pub(crate) fn excluded_matchers(
        &self,
        reader: &dyn LexicalIndexReader,
        lead: u64,
    ) -> Result<Vec<Box<dyn Matcher>>> {
        let mut matchers = Vec::new();
        for clause in &self.clauses {
            if clause.occur == Occur::MustNot {
                let matcher = excluded_matcher(clause.query.as_ref(), reader, lead)?;
                if !matcher.is_exhausted() {
                    matchers.push(matcher);
                }
            }
        }
        Ok(matchers)
    }

    /// The conjunction of the `required` clauses, which sums the scores of the
    /// `Must` and `Should` clauses, with the most documents it can give;
    /// `None` when it matches nothing.
    fn summed_conjunction(
        &self,
        required: &[&BooleanClause],
        reader: &dyn LexicalIndexReader,
        two_phase: bool,
    ) -> Result<Option<(Box<dyn Matcher>, u64)>> {
        let Some(made) = conjunction_matchers(required, reader, true)? else {
            return Ok(None);
        };
        let (matchers, made): (Vec<_>, Vec<_>) = made.into_iter().unzip();
        let walk = aligned(matchers, two_phase)?;
        let lead = walk.lead_cost();
        let scores = ConjunctionScores {
            made,
            clauses: None,
        };
        Ok(Some((Box::new(ConjunctionSum::new(walk, scores)), lead)))
    }

    /// Give the matcher of [`summed_conjunction`](Self::summed_conjunction)
    /// the scorers of its clauses, and return their bounds, in the query's
    /// order. Its `Should` clauses' matchers are made here, as they are only
    /// asked about the documents scored.
    fn score_conjunction(
        &self,
        matcher: &mut ConjunctionSum,
        reader: &dyn LexicalIndexReader,
    ) -> Result<Vec<LeafScorer>> {
        let (walk, scores) = matcher.parts();
        let lead = walk.lead_cost();
        // The required clauses in the query's order, as they were given.
        let mut required = walk.places().into_iter().zip(&mut scores.made);
        let mut clauses = Vec::with_capacity(self.clauses.len());
        let mut bounds = Vec::with_capacity(self.clauses.len());
        for clause in &self.clauses {
            let query = clause.query.as_ref();
            let (scorer, scored) = match clause.occur {
                Occur::MustNot => continue,
                Occur::Must | Occur::Filter => {
                    let (place, made) = required.next().expect("a matcher per required clause");
                    if clause.occur == Occur::Filter {
                        continue;
                    }
                    let scorer = match made.take() {
                        Some(scorer) => scorer,
                        None => query.clause_scorer(reader, walk.matcher_at(place))?,
                    };
                    (scorer, ScoredClause::Required(place))
                }
                Occur::Should => {
                    let (matcher, scorer) = optional_clause(query, reader, lead)?;
                    if matcher.is_exhausted() {
                        continue;
                    }
                    (
                        scorer,
                        ScoredClause::Optional(LeafMatcher::from_box(matcher)),
                    )
                }
            };
            let scorer = LeafScorer::from_box(scorer);
            bounds.push(scorer.bounds());
            clauses.push((scorer, scored));
        }
        scores.clauses = Some(clauses);
        Ok(bounds)
    }

    /// The disjunction of the `Should` clauses, which sums their scores, with
    /// the most documents it can give.
    fn summed_disjunction(
        &self,
        reader: &dyn LexicalIndexReader,
        two_phase: bool,
    ) -> Result<(Box<dyn Matcher>, u64)> {
        let mut matchers = Vec::with_capacity(self.clauses.len());
        let mut made = Vec::with_capacity(self.clauses.len());
        for clause in self.clauses_by_occur(Occur::Should) {
            let (matcher, scorer) = clause.query.clause_matcher(reader, two_phase)?;
            matchers.push(matcher);
            made.push(scorer);
        }
        let walk = if two_phase {
            DisjunctionMatcher::approximate(matchers)
        } else {
            DisjunctionMatcher::new(matchers)
        };
        let lead = walk.cost();
        let scores = DisjunctionScores::new(made);
        Ok((Box::new(DisjunctionSum::new(walk, scores)), lead))
    }

    /// Give the matcher of [`summed_disjunction`](Self::summed_disjunction)
    /// the scorers of its clauses, and return the bounds of those that match
    /// anything, in the query's order.
    fn score_disjunction(
        &self,
        matcher: &mut DisjunctionSum,
        reader: &dyn LexicalIndexReader,
    ) -> Result<Vec<LeafScorer>> {
        let (walk, scores) = matcher.parts();
        let mut scorers = Vec::with_capacity(self.clauses.len());
        let mut bounds = Vec::with_capacity(self.clauses.len());
        let clauses = self.clauses_by_occur(Occur::Should);
        let matchers = walk.matchers_mut().iter_mut().zip(scores.take_made());
        for (clause, (matcher, made)) in clauses.into_iter().zip(matchers) {
            let scorer = match made {
                // Never asked for a score.
                _ if matcher.is_exhausted() => {
                    scorers.push(LeafScorer::from_box(Box::new(ConstantScorer::new(0.0))));
                    continue;
                }
                Some(scorer) => scorer,
                None => clause.query.clause_scorer(reader, matcher.as_mut())?,
            };
            let scorer = LeafScorer::from_box(scorer);
            bounds.push(scorer.bounds());
            scorers.push(scorer);
        }
        scores.give(scorers);
        Ok(bounds)
    }
}

/// The matcher of a Boolean query with a required clause, which sums its
/// clauses' scores.
type ConjunctionSum = ClauseSumMatcher<ConjunctionMatcher, ConjunctionScores>;

/// The matcher of a Boolean query of `Should` clauses, which sums their
/// scores.
type DisjunctionSum = ClauseSumMatcher<DisjunctionMatcher, DisjunctionScores>;

/// The matcher and scorer of a `Should` clause that a conjunction only
/// scores, asked about the conjunction's documents, `lead` at most: a clause
/// with an [`index_cost_estimate`](Query::index_cost_estimate), such as a
/// geo query, checks them from DocValues when that costs less than its index
/// (Issue #1951).
fn optional_clause(
    query: &dyn Query,
    reader: &dyn LexicalIndexReader,
    lead: u64,
) -> Result<MatcherScorer> {
    if let Some(estimate) = query.index_cost_estimate(reader)?
        && let Some(pair) = query.doc_values_matcher_scorer(reader, lead, estimate)?
    {
        return Ok(pair);
    }
    clause_matcher_scorer(reader, query, true)
}

impl Query for BooleanQuery {
    fn matcher(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Matcher>> {
        if let Some(picked) = self.picked_alone(reader)? {
            return picked.matcher(reader);
        }
        self.build_matcher(reader, false)
    }

    /// The query's matcher for a consumer that moves it in two phases (Issue
    /// #579): the conjunction, exclusion or disjunction of its clauses'
    /// two-phase matchers, not moved to a match.
    fn two_phase_matcher(
        &self,
        reader: &dyn LexicalIndexReader,
    ) -> Result<Option<Box<dyn Matcher>>> {
        if let Some(picked) = self.picked_alone(reader)? {
            return picked.two_phase_matcher(reader);
        }
        Ok(Some(self.build_matcher(reader, true)?))
    }

    /// The matcher that finds a document sums its clauses' scores (Issue
    /// #2121), so that no clause's postings are read a second time to score
    /// it. No scorer is made where nothing matches.
    fn matcher_scorer(
        &self,
        reader: &dyn LexicalIndexReader,
    ) -> Result<(Box<dyn Matcher>, Box<dyn Scorer>)> {
        if let Some(picked) = self.picked_alone(reader)? {
            return picked.matcher_scorer(reader);
        }
        clause_matcher_scorer(reader, self, false)
    }

    /// The query's matcher, which finds the documents of
    /// [`matcher`](Query::matcher) and sums the scores of the clauses that
    /// match one, each read where the matcher found it (Issue #2121), once
    /// [`clause_scorer`](Query::clause_scorer) has given it their scorers.
    ///
    /// `Should` clauses counted for a `minimum_should_match` are not summed,
    /// as the counting stops at the number required and does not know every
    /// clause that matches, and a query without a scored clause has nothing
    /// to sum. Either has the matcher of [`matcher`](Query::matcher).
    fn clause_matcher(
        &self,
        reader: &dyn LexicalIndexReader,
        two_phase: bool,
    ) -> Result<ClauseMatcher> {
        if let Some(picked) = self.picked_alone(reader)? {
            return picked.clause_matcher(reader, two_phase);
        }
        let required: Vec<&BooleanClause> = self
            .clauses
            .iter()
            .filter(|clause| matches!(clause.occur, Occur::Must | Occur::Filter))
            .collect();
        let scored = self
            .clauses
            .iter()
            .any(|clause| matches!(clause.occur, Occur::Must | Occur::Should));
        // A match of `Should` clauses alone matches one of them already.
        let counted = self.minimum_should_match > usize::from(required.is_empty());
        if counted || !scored {
            return Ok((self.build_matcher(reader, two_phase)?, None));
        }
        let (positive, lead) = if required.is_empty() {
            self.summed_disjunction(reader, two_phase)?
        } else {
            match self.summed_conjunction(&required, reader, two_phase)? {
                Some(summed) => summed,
                None => return Ok((Box::new(EmptyMatcher::new()), None)),
            }
        };
        let matcher = self.without_excluded(positive, lead, reader, two_phase)?;
        Ok((matcher, None))
    }

    /// The scorer with the bounds of the clauses whose scorers it gives
    /// `matcher` to sum with, or, for a matcher that sums none,
    /// [`scorer`](Query::scorer)'s, with matchers of its own.
    fn clause_scorer(
        &self,
        reader: &dyn LexicalIndexReader,
        matcher: &mut dyn Matcher,
    ) -> Result<Box<dyn Scorer>> {
        if let Some(picked) = self.picked_alone(reader)? {
            return picked.clause_scorer(reader, matcher);
        }
        let Some(summed) = matcher.clause_sum() else {
            return self.scorer(reader);
        };
        let bounds = if let Some(conjunction) = summed.downcast_mut::<ConjunctionSum>() {
            self.score_conjunction(conjunction, reader)?
        } else if let Some(disjunction) = summed.downcast_mut::<DisjunctionSum>() {
            self.score_disjunction(disjunction, reader)?
        } else {
            return self.scorer(reader);
        };
        Ok(Box::new(ClauseSumScorer::new(bounds, self.boost)))
    }

    /// The query with its `Must`, `Should` and `MustNot` clauses' copies
    /// for a search that only ranks its top hits (Issue #2045), or `None`
    /// when none of them has one.
    ///
    /// A `Filter` clause keeps its query: the filter cache (#764) gathers a
    /// cacheable one's documents by walking every match, which costs less
    /// on the gathered documents.
    fn for_top_scores(&self) -> Option<Box<dyn Query>> {
        // The clauses are copied only from the first one that changes: each
        // segment of the fanout asks the copy again, which changes nothing,
        // and copying its clauses there would touch every clause's shared
        // count from every thread.
        let mut clauses: Option<Vec<BooleanClause>> = None;
        for (at, clause) in self.clauses.iter().enumerate() {
            let copy = (clause.occur != Occur::Filter)
                .then(|| clause.query.for_top_scores())
                .flatten();
            match (copy, clauses.as_mut()) {
                (Some(query), Some(copied)) => {
                    copied.push(BooleanClause::new(query, clause.occur));
                }
                (Some(query), None) => {
                    let mut copied = self.clauses[..at].to_vec();
                    copied.push(BooleanClause::new(query, clause.occur));
                    clauses = Some(copied);
                }
                (None, Some(copied)) => copied.push(clause.clone()),
                (None, None) => {}
            }
        }
        clauses.map(|clauses| {
            Box::new(BooleanQuery {
                clauses,
                boost: self.boost,
                minimum_should_match: self.minimum_should_match,
            }) as Box<dyn Query>
        })
    }

    /// The scorer of the `Must` and `Should` clauses, which sums their scores,
    /// for a matcher made apart: it moves matchers of its own to the documents
    /// it scores. [`matcher_scorer`](Query::matcher_scorer) makes none where
    /// its matcher can score the clauses.
    ///
    /// Without such a clause every match scores 0, whatever the boost (Issue
    /// #1744): `Filter` and `MustNot` clauses decide which documents match and
    /// carry no score, as Lucene and Elasticsearch score filters and
    /// Elasticsearch a negation alone. Inside another query such a query adds
    /// nothing.
    ///
    /// With a `Must` or `Filter` clause, every document scored matches all
    /// of them, so a clause asked about it is asked about at most the
    /// documents of the cheapest of the others. A clause with an
    /// [`index_cost_estimate`](Query::index_cost_estimate), such as a geo
    /// query, then checks them from DocValues when that costs less than its
    /// index (Issue #1951), as in the matcher. When a `Must` clause matches
    /// nothing, no document is scored, and such a clause takes neither.
    fn scorer(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Scorer>> {
        use crate::lexical::query::scorer::BooleanScorer;

        if let Some(picked) = self.picked_alone(reader)? {
            return picked.scorer(reader);
        }
        let required = self
            .clauses
            .iter()
            .any(|clause| matches!(clause.occur, Occur::Must | Occur::Filter));
        let mut clauses: Vec<Option<MatcherScorer>> = Vec::new();
        let mut deferred = Vec::new();
        // The cost of each Must clause as a lead, by slot: its estimate or
        // its matcher's.
        let mut must_costs = Vec::new();
        // Whether a Must clause matches nothing, so that no document is
        // scored.
        let mut nothing_scored = false;
        // The MUST and SHOULD clauses, in the order their scores are summed.
        for clause in &self.clauses {
            if !matches!(clause.occur, Occur::Must | Occur::Should) {
                continue;
            }
            if required && let Some(estimate) = clause.query.index_cost_estimate(reader)? {
                if clause.occur == Occur::Must {
                    must_costs.push((clauses.len(), estimate));
                }
                deferred.push((clauses.len(), clause, estimate));
                clauses.push(None);
                continue;
            }
            let (matcher, scorer) = clause_matcher_scorer(reader, clause.query.as_ref(), true)?;
            if clause.occur == Occur::Must {
                must_costs.push((clauses.len(), matcher.cost()));
                nothing_scored |= matcher.is_exhausted();
            }
            clauses.push(Some((matcher, scorer)));
        }

        if clauses.is_empty() {
            return Ok(Box::new(ConstantScorer::new(0.0)));
        }

        if !deferred.is_empty() {
            // A Filter clause is not made here: its estimate, or its cost.
            let mut filter_cost = u64::MAX;
            for clause in &self.clauses {
                if clause.occur == Occur::Filter {
                    let cost = match clause.query.index_cost_estimate(reader)? {
                        Some(estimate) => estimate,
                        None => clause.query.cost(reader)?,
                    };
                    filter_cost = filter_cost.min(cost);
                }
            }
            for (slot, clause, estimate) in deferred {
                // With no document scored, the clause is never asked about
                // one: it neither walks its index nor loads its DocValues.
                if nothing_scored {
                    clauses[slot] = Some((
                        Box::new(EmptyMatcher::new()),
                        Box::new(ConstantScorer::new(0.0)),
                    ));
                    continue;
                }
                // The cheapest of the other required clauses leads.
                let lead_cost = cheapest_but(must_costs.iter().copied(), slot, filter_cost);
                clauses[slot] = Some(
                    match clause
                        .query
                        .doc_values_matcher_scorer(reader, lead_cost, estimate)?
                    {
                        Some(pair) => pair,
                        None => clause_matcher_scorer(reader, clause.query.as_ref(), true)?,
                    },
                );
            }
        }

        let mut boolean_scorer =
            BooleanScorer::from_clauses(clauses.into_iter().flatten().collect());
        boolean_scorer.set_boost(self.boost);
        Ok(Box::new(boolean_scorer))
    }

    fn boost(&self) -> f32 {
        self.boost
    }

    fn set_boost(&mut self, boost: f32) {
        self.boost = boost;
    }

    fn description(&self) -> String {
        if self.clauses.is_empty() {
            return "()".to_string();
        }

        let mut parts = Vec::new();

        for clause in &self.clauses {
            let clause_desc = match clause.occur {
                Occur::Must => format!("+{}", clause.query.description()),
                Occur::Should => clause.query.description(),
                Occur::MustNot => format!("-{}", clause.query.description()),
                Occur::Filter => format!("#{}", clause.query.description()),
            };
            parts.push(clause_desc);
        }

        let result = format!("({})", parts.join(" "));

        if self.boost == 1.0 {
            result
        } else {
            format!("{}^{}", result, self.boost)
        }
    }

    fn clone_box(&self) -> Box<dyn Query> {
        Box::new(self.clone())
    }

    fn is_empty(&self, reader: &dyn LexicalIndexReader) -> Result<bool> {
        if self.clauses.is_empty() {
            return Ok(true);
        }

        // More `Should` clauses required than there are (Issue #2035).
        let should_count = self
            .clauses
            .iter()
            .filter(|clause| clause.occur == Occur::Should)
            .count();
        if self.minimum_should_match > should_count {
            return Ok(true);
        }

        // MustNot clauses only restrict the result set; their own
        // emptiness says nothing about whether the query can match. An
        // exhausted negative excludes NOTHING — the query matches the
        // whole universe, not nothing (#997).
        let mut has_positive = false;
        for clause in &self.clauses {
            if clause.occur == Occur::MustNot {
                continue;
            }
            has_positive = true;
            if !clause.query.is_empty(reader)? {
                return Ok(false);
            }
        }

        if !has_positive {
            // MustNot-only: matches the present-live universe, which is
            // empty only when the reader holds no documents.
            return Ok(reader.doc_count() == 0);
        }

        Ok(true)
    }

    fn cost(&self, reader: &dyn LexicalIndexReader) -> Result<u64> {
        let mut total_cost = 0u64;

        for clause in &self.clauses {
            // Saturating: a clause's cost can come from on-disk statistics
            // a corrupt segment pushes to u64::MAX (Issue #1224).
            total_cost = total_cost.saturating_add(clause.query.cost(reader)?);
        }

        Ok(total_cost)
    }

    fn rewrite(&self, reader: &dyn LexicalIndexReader) -> Result<Option<Box<dyn Query>>> {
        // Lower multi-term subqueries once at the searcher level (Issue
        // #613), against the top-level reader before any per-segment
        // fanout. Only the Should and Must clauses are scored. A MustNot
        // clause is matched as it is, on a per-segment view too (Issue
        // #1313): rewritten, a multi-term query would exclude the terms it
        // scores alone (Issue #1740). So is a Filter clause, through the
        // cached doc-id path keyed by the ORIGINAL clause's `cache_key`,
        // which a rewrite would invalidate.
        //
        // A `Must` clause of a `ConstantScoreQuery` with a boost of 0 (the
        // DSL's `+clause^=0`) becomes a `Filter` clause of the query it
        // wraps (Issue #580): both are required, add 0 to the score and do
        // not count toward `minimum_should_match`, so the matches and the
        // scores are the same, and the `Filter` clause reads its matches
        // from the filter cache and is not searched for scores in a
        // parallel search.
        let mut rewritten_any = false;
        let mut clauses = Vec::with_capacity(self.clauses.len());
        for clause in &self.clauses {
            if clause.occur == Occur::Must
                && let Some(constant) = clause.query.as_any().downcast_ref::<ConstantScoreQuery>()
                && constant.boost() == 0.0
            {
                rewritten_any = true;
                clauses.push(BooleanClause {
                    query: constant.shared_query(),
                    occur: Occur::Filter,
                });
                continue;
            }
            let lowered = match clause.occur {
                Occur::Should | Occur::Must => clause.query.rewrite(reader)?,
                Occur::MustNot | Occur::Filter => None,
            };
            match lowered {
                Some(query) => {
                    rewritten_any = true;
                    clauses.push(BooleanClause::new(query, clause.occur));
                }
                None => clauses.push(clause.clone()),
            }
        }
        if !rewritten_any {
            return Ok(None);
        }
        let mut rewritten =
            BooleanQuery::new().with_minimum_should_match(self.minimum_should_match);
        rewritten.set_boost(self.boost);
        for clause in clauses {
            rewritten.add_clause(clause);
        }
        Ok(Some(Box::new(rewritten)))
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn collect_field_refs(&self, out: &mut std::collections::HashSet<String>) {
        for clause in &self.clauses {
            clause.query.collect_field_refs(out);
        }
    }

    fn collect_positional_field_refs(&self, out: &mut std::collections::HashSet<String>) {
        for clause in &self.clauses {
            clause.query.collect_positional_field_refs(out);
        }
    }

    /// Check this query's own boost and every clause's, including `MustNot`
    /// and `Filter` clauses, whose boosts have no effect (Issue #1550).
    fn validate_boosts(&self) -> Result<()> {
        check_query_boost(self.boost, || self.description())?;
        self.clauses
            .iter()
            .try_for_each(|clause| clause.query.validate_boosts())
    }

    /// Every clause's, whatever its occur, one level down (Issue #1965).
    fn shape(&self) -> QueryShape {
        QueryShape::compound(self.clauses.iter().map(|clause| clause.query.shape()))
    }

    /// Every clause's, whatever its occur: a `MustNot` or `Filter` clause
    /// decides which documents match as much as a scoring one (Issue
    /// #1856).
    fn matches_by_segment(&self) -> bool {
        self.clauses
            .iter()
            .all(|clause| clause.query.matches_by_segment())
    }

    fn has_nearest(&self) -> bool {
        self.clauses.iter().any(|clause| clause.query.has_nearest())
    }

    /// Each nearest query picks among the documents that match the other
    /// clauses, whatever its own occur: beside `+category:cafe`, a `Should`
    /// one scores the nearest cafes, and a `MustNot` one leaves them out.
    fn pick_nearest(
        &self,
        reader: &dyn LexicalIndexReader,
        scope: &NearestScope,
    ) -> Result<Option<Box<dyn Query>>> {
        if !self.has_nearest() {
            return Ok(None);
        }
        let scope = scope.narrowed_by(self.clauses_around_nearest());
        let mut picked = self.clone();
        for clause in &mut picked.clauses {
            let query = if clause.occur == Occur::MustNot {
                clause.query.pick_nearest(reader, &scope.strict())?
            } else {
                clause.query.pick_nearest(reader, &scope)?
            };
            if let Some(query) = query {
                clause.query = Arc::from(query);
            }
        }
        Ok(Some(Box::new(picked)))
    }

    fn collect_highlight_terms(&self, field: Option<&str>, out: &mut Vec<HighlightTerm>) {
        // A MustNot clause describes what a hit does not contain.
        for clause in &self.clauses {
            if clause.occur != Occur::MustNot {
                clause.query.collect_highlight_terms(field, out);
            }
        }
    }

    /// Every clause's, the `MustNot` and `Filter` clauses included: a
    /// segment asks their `is_empty` and `cost` too (Issue #2025).
    fn collect_scored_terms(&self, out: &mut Vec<(String, String)>) {
        for clause in &self.clauses {
            clause.query.collect_scored_terms(out);
        }
    }

    fn apply_field_boosts(&mut self, boosts: &std::collections::HashMap<String, f32>) {
        // Apply overall boost if targeted (BooleanQuery doesn't target a field usually, but we check anyway)
        if let Some(f) = self.field()
            && let Some(&b) = boosts.get(f)
        {
            self.set_boost(self.boost() * b);
        }

        // Recursively apply to all clauses. Sub-queries are stored as
        // `Arc<dyn Query>` (#413) so the tree is shared by default;
        // when a sub-query has other holders we deep-copy it via
        // `clone_box`, mutate the owned copy, and swap the `Arc`.
        // `apply_field_boosts` is invoked at request preparation
        // time, not in the per-doc hot path, so the conditional
        // clone is acceptable.
        for clause in &mut self.clauses {
            if let Some(q) = Arc::get_mut(&mut clause.query) {
                q.apply_field_boosts(boosts);
            } else {
                let mut owned = clause.query.clone_box();
                owned.apply_field_boosts(boosts);
                clause.query = Arc::<dyn Query>::from(owned);
            }
        }
    }

    fn cache_key(&self) -> Option<String> {
        // R1 safety: a boolean with no positive (Must/Should/Filter) clause is
        // realised as `AllMatcher` / `NotMatcher` over the entire
        // `[0, max_doc)` doc-id space (see `matcher` above), which includes
        // deleted and never-assigned ids. That set is not a canonical "live
        // document" set, so refuse to cache it.
        let has_positive = self
            .clauses
            .iter()
            .any(|c| matches!(c.occur, Occur::Must | Occur::Should | Occur::Filter));
        if !has_positive {
            return None;
        }

        // Compose from each clause's own `cache_key`. If any child is
        // uncacheable, the whole boolean is uncacheable — a non-canonical
        // child would make the composite key non-canonical (the `?` below
        // short-circuits to `None`). Clause order is preserved: the matched
        // set is order-independent, so order only affects cache fragmentation,
        // never correctness. `minimum_should_match` affects membership and is
        // included; boost is score-only and excluded. Each child key is
        // prefixed with its length in bytes, so the concatenation is
        // unambiguous. It is not escaped: escaping a child key that holds
        // escaped keys of its own doubled the key's length at each level, so
        // that a filter 30 levels deep built a key of about 6 GB (Issue
        // #1965).
        let mut key = format!("bool|msm={}|", self.minimum_should_match);
        for clause in &self.clauses {
            let tag = match clause.occur {
                Occur::Must => 'M',
                Occur::Should => 'S',
                Occur::MustNot => 'N',
                Occur::Filter => 'F',
            };
            let child = clause.query.cache_key()?;
            key.push_str(&format!("{tag}{}:{child};", child.len()));
        }
        Some(key)
    }
}

/// Builder for creating boolean queries.
#[derive(Debug)]
pub struct BooleanQueryBuilder {
    query: BooleanQuery,
}

impl BooleanQueryBuilder {
    /// Create a new boolean query builder.
    pub fn new() -> Self {
        BooleanQueryBuilder {
            query: BooleanQuery::new(),
        }
    }

    /// Add a MUST clause.
    pub fn must(mut self, query: Box<dyn Query>) -> Self {
        self.query.add_must(query);
        self
    }

    /// Add a SHOULD clause.
    pub fn should(mut self, query: Box<dyn Query>) -> Self {
        self.query.add_should(query);
        self
    }

    /// Add a MUST_NOT clause.
    pub fn must_not(mut self, query: Box<dyn Query>) -> Self {
        self.query.add_must_not(query);
        self
    }

    /// Add a FILTER clause (matches like Must but does not affect scoring).
    pub fn filter(mut self, query: Box<dyn Query>) -> Self {
        self.query.add_filter(query);
        self
    }

    /// Set the boost factor.
    pub fn boost(mut self, boost: f32) -> Self {
        self.query = self.query.with_boost(boost);
        self
    }

    /// Set the minimum number of should clauses that must match (see
    /// [`BooleanQuery::with_minimum_should_match`]).
    pub fn minimum_should_match(mut self, minimum: usize) -> Self {
        self.query = self.query.with_minimum_should_match(minimum);
        self
    }

    /// Build the boolean query.
    pub fn build(self) -> BooleanQuery {
        self.query
    }
}

impl Default for BooleanQueryBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexical::index::inverted::reader::{InvertedIndexReader, InvertedIndexReaderConfig};
    use crate::lexical::query::term::TermQuery;

    use crate::storage::memory::MemoryStorage;
    use crate::storage::memory::MemoryStorageConfig;
    use std::sync::Arc;

    /// Whether `query` is a multi-term query marked for top scores (Issue
    /// #2045), or `None` for another query.
    fn marked(query: &dyn Query) -> Option<bool> {
        use crate::lexical::query::fuzzy::FuzzyQuery;
        use crate::lexical::query::multi_term::MultiTermQuery;
        use crate::lexical::query::prefix::PrefixQuery;
        use crate::lexical::query::regexp::RegexpQuery;
        use crate::lexical::query::wildcard::WildcardQuery;
        let any = query.as_any();
        any.downcast_ref::<PrefixQuery>()
            .map(MultiTermQuery::blends)
            .or_else(|| {
                any.downcast_ref::<WildcardQuery>()
                    .map(MultiTermQuery::blends)
            })
            .or_else(|| {
                any.downcast_ref::<RegexpQuery>()
                    .map(MultiTermQuery::blends)
            })
            .or_else(|| any.downcast_ref::<FuzzyQuery>().map(MultiTermQuery::blends))
    }

    /// The copy for top scores (Issue #2045) marks the constant-score
    /// multi-term queries of `Must`, `Should` and `MustNot` clauses, through
    /// nested Boolean queries and wrappers, and leaves `Filter` clauses, a
    /// multi-term query that scores its terms and other queries as they
    /// are. A query with nothing to mark, and a copy, have no copy.
    #[test]
    fn the_copy_for_top_scores_marks_the_scored_and_excluded_multi_term_clauses() {
        use crate::lexical::query::advanced_query::AdvancedQuery;
        use crate::lexical::query::constant_score::ConstantScoreQuery;
        use crate::lexical::query::fuzzy::FuzzyQuery;
        use crate::lexical::query::multi_term::RewriteMethod;
        use crate::lexical::query::prefix::PrefixQuery;
        use crate::lexical::query::regexp::RegexpQuery;
        use crate::lexical::query::wildcard::WildcardQuery;

        let mut nested = BooleanQuery::new();
        nested.add_clause(BooleanClause::should(Box::new(ConstantScoreQuery::new(
            Box::new(WildcardQuery::new("f", "n*").unwrap()),
        ))));
        nested.add_clause(BooleanClause::should(Box::new(AdvancedQuery::new(
            Box::new(RegexpQuery::new("f", "a.*").unwrap()),
        ))));
        let mut query = BooleanQuery::new().with_minimum_should_match(1);
        query.add_clause(BooleanClause::must(Box::new(PrefixQuery::new("f", "m"))));
        query.add_clause(BooleanClause::should(Box::new(
            FuzzyQuery::new("f", "s").with_rewrite_method(RewriteMethod::ConstantScore),
        )));
        query.add_clause(BooleanClause::should(Box::new(nested)));
        query.add_clause(BooleanClause::must_not(Box::new(
            RegexpQuery::new("f", "x.*").unwrap(),
        )));
        query.add_clause(BooleanClause::filter(Box::new(PrefixQuery::new("f", "f"))));
        query.add_clause(BooleanClause::should(Box::new(
            PrefixQuery::new("f", "t").with_rewrite_method(RewriteMethod::BooleanQuery),
        )));
        query.add_clause(BooleanClause::should(Box::new(FuzzyQuery::new("f", "z"))));
        query.add_clause(BooleanClause::should(Box::new(TermQuery::new("f", "term"))));

        let copy = query.for_top_scores().expect("a copy");
        let copy = copy.as_any().downcast_ref::<BooleanQuery>().unwrap();
        assert_eq!(copy.minimum_should_match(), 1);
        let clauses = copy.clauses();
        let marks: Vec<Option<bool>> = clauses.iter().map(|c| marked(c.query.as_ref())).collect();
        assert_eq!(
            marks,
            [
                Some(true),
                Some(true),
                None,
                Some(true),
                Some(false),
                Some(false),
                Some(false),
                None,
            ]
        );
        let occurs: Vec<Occur> = clauses.iter().map(|c| c.occur).collect();
        let original: Vec<Occur> = query.clauses().iter().map(|c| c.occur).collect();
        assert_eq!(occurs, original);

        let nested = clauses[2]
            .query
            .as_any()
            .downcast_ref::<BooleanQuery>()
            .unwrap();
        let wrapped = nested.clauses()[0]
            .query
            .as_any()
            .downcast_ref::<ConstantScoreQuery>()
            .unwrap();
        assert_eq!(marked(wrapped.query()), Some(true));
        // The advanced query's copy is the query it means.
        assert_eq!(marked(nested.clauses()[1].query.as_ref()), Some(true));

        // The original is unchanged, and the copy has no copy.
        assert!(
            query
                .clauses()
                .iter()
                .all(|c| marked(c.query.as_ref()) != Some(true))
        );
        assert!(copy.for_top_scores().is_none());

        let mut nothing = BooleanQuery::new();
        nothing.add_clause(BooleanClause::must(Box::new(TermQuery::new("f", "a"))));
        nothing.add_clause(BooleanClause::filter(Box::new(PrefixQuery::new("f", "b"))));
        assert!(nothing.for_top_scores().is_none());
    }

    #[allow(dead_code)]
    #[test]
    fn test_boolean_query_creation() {
        let query = BooleanQuery::new();

        assert!(query.is_empty());
        assert_eq!(query.clauses().len(), 0);
        assert_eq!(query.boost(), 1.0);
        assert_eq!(query.minimum_should_match(), 0);
    }

    #[test]
    fn test_boolean_query_clauses() {
        let mut query = BooleanQuery::new();

        query.add_must(Box::new(TermQuery::new("title", "hello")));
        query.add_should(Box::new(TermQuery::new("body", "world")));
        query.add_must_not(Box::new(TermQuery::new("title", "spam")));

        assert_eq!(query.clauses().len(), 3);
        assert!(!query.is_empty());

        let must_clauses = query.clauses_by_occur(Occur::Must);
        let should_clauses = query.clauses_by_occur(Occur::Should);
        let must_not_clauses = query.clauses_by_occur(Occur::MustNot);

        assert_eq!(must_clauses.len(), 1);
        assert_eq!(should_clauses.len(), 1);
        assert_eq!(must_not_clauses.len(), 1);
    }

    #[test]
    fn test_boolean_query_builder() {
        let query = BooleanQueryBuilder::new()
            .must(Box::new(TermQuery::new("title", "hello")))
            .should(Box::new(TermQuery::new("body", "world")))
            .must_not(Box::new(TermQuery::new("title", "spam")))
            .boost(2.0)
            .minimum_should_match(1)
            .build();

        assert_eq!(query.clauses().len(), 3);
        assert_eq!(query.boost(), 2.0);
        assert_eq!(query.minimum_should_match(), 1);
    }

    #[test]
    fn test_boolean_query_description() {
        let query = BooleanQueryBuilder::new()
            .must(Box::new(TermQuery::new("title", "hello")))
            .should(Box::new(TermQuery::new("body", "world")))
            .must_not(Box::new(TermQuery::new("title", "spam")))
            .build();

        let desc = query.description();
        assert!(desc.contains("+title:hello"));
        assert!(desc.contains("body:world"));
        assert!(desc.contains("-title:spam"));
    }

    #[test]
    fn test_boolean_query_matcher() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let reader =
            InvertedIndexReader::new(vec![], storage, InvertedIndexReaderConfig::default())
                .unwrap();

        let query = BooleanQueryBuilder::new()
            .must(Box::new(TermQuery::new("title", "hello")))
            .build();

        let matcher = query.matcher(&reader).unwrap();
        // Should create a matcher without error
        assert!(matcher.is_exhausted() || matcher.doc_id() != u64::MAX);
    }

    #[test]
    fn test_boolean_query_scorer() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let reader =
            InvertedIndexReader::new(vec![], storage, InvertedIndexReaderConfig::default())
                .unwrap();

        let query = BooleanQueryBuilder::new()
            .must(Box::new(TermQuery::new("title", "hello")))
            .build();

        let scorer = query.scorer(&reader).unwrap();
        // Should create a scorer without error
        assert!(scorer.score(0, 1.0, None).unwrap() >= 0.0);
    }

    /// Without a `Must` or `Should` clause every match scores 0, whatever the
    /// boost (Issue #1744).
    #[test]
    fn a_query_without_a_scored_clause_scores_0() {
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        // Documents, so that a score taken from the index's statistics would
        // not be 0.
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::builder().build()).unwrap();
        for id in 0..12u64 {
            let text = if id % 3 == 0 { "hello world" } else { "world" };
            let doc = crate::Document::builder().add_text("title", text).build();
            store.upsert_document(id, doc).unwrap();
        }
        store.commit().unwrap();
        let reader = store.reader_for_tests().unwrap();
        let reader = reader.as_ref();
        let term = || Box::new(TermQuery::new("title", "hello")) as Box<dyn Query>;
        for (what, query) in [
            (
                "a filter",
                BooleanQueryBuilder::new().filter(term()).build(),
            ),
            (
                "a negation",
                BooleanQueryBuilder::new().must_not(term()).build(),
            ),
            (
                "a filter and a negation, boost 2",
                BooleanQueryBuilder::new()
                    .filter(term())
                    .must_not(term())
                    .boost(2.0)
                    .build(),
            ),
        ] {
            let scorer = query.scorer(reader).unwrap();
            assert_eq!(scorer.score(0, 1.0, None).unwrap(), 0.0, "{what}");
            assert_eq!(scorer.score(7, 3.0, Some(10.0)).unwrap(), 0.0, "{what}");
            assert_eq!(scorer.max_score(), 0.0, "{what}");
        }
    }

    /// A `BooleanQuery` of 2 to 4 `Must` terms finds the documents holding
    /// every term, as many as there are, in a top-K search, with an exact
    /// total and in a count, on one segment and on three whose ids
    /// interleave (Issue #1886).
    #[test]
    fn must_terms_find_the_documents_holding_every_term() {
        use crate::lexical::search::searcher::{LexicalSearchRequest, TrackTotalHits};
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;

        // `alpha` every 2nd id, `bravo` every 3rd, `charlie` every 5th,
        // `delta` every 7th; `zulu` in every document. Not stop words, which
        // the standard analyzer drops.
        let terms = [("alpha", 2u64), ("bravo", 3), ("charlie", 5), ("delta", 7)];
        let text = |id: u64| {
            let mut words: Vec<&str> = terms
                .iter()
                .filter(|(_, every)| id.is_multiple_of(*every))
                .map(|(word, _)| *word)
                .collect();
            words.push("zulu");
            words.join(" ")
        };
        for commits in [1u64, 3] {
            let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
            let store = LexicalStore::new(storage, LexicalIndexConfig::builder().build()).unwrap();
            for k in 0..commits {
                for id in (0..600u64).filter(|id| id % commits == k) {
                    let doc = crate::Document::builder()
                        .add_text("body", text(id))
                        .build();
                    store.upsert_document(id, doc).unwrap();
                }
                store.commit().unwrap();
            }
            let segments = store.stats().unwrap().segment_count as u64;
            assert_eq!(segments, commits, "the segments of {commits} commits");
            for n in 2..=4 {
                let label = format!("{commits} commits, {n} terms");
                let want: Vec<u64> = (0..600u64)
                    .filter(|id| {
                        terms[..n]
                            .iter()
                            .all(|(_, every)| id.is_multiple_of(*every))
                    })
                    .collect();
                let query = || {
                    let mut builder = BooleanQueryBuilder::new();
                    for (word, _) in &terms[..n] {
                        builder = builder.must(Box::new(TermQuery::new("body", *word)));
                    }
                    Box::new(builder.build()) as Box<dyn Query>
                };
                let results = store
                    .search(
                        LexicalSearchRequest::new(query())
                            .limit(1_000)
                            .load_documents(false)
                            .track_total_hits(TrackTotalHits::Exact),
                    )
                    .unwrap();
                let mut got: Vec<u64> = results.hits.iter().map(|hit| hit.doc_id).collect();
                got.sort_unstable();
                assert_eq!(got, want, "{label}: the hits");
                assert_eq!(
                    results.total_hits.map(|total| total.value),
                    Some(want.len() as u64),
                    "{label}: the exact total"
                );
                assert_eq!(
                    store.count(LexicalSearchRequest::new(query())).unwrap(),
                    want.len() as u64,
                    "{label}: the count"
                );
            }
        }
    }

    #[test]
    fn test_boolean_clause_creation() {
        let query = Box::new(TermQuery::new("title", "hello"));

        let must_clause = BooleanClause::must(query.clone_box());
        assert_eq!(must_clause.occur, Occur::Must);

        let should_clause = BooleanClause::should(query.clone_box());
        assert_eq!(should_clause.occur, Occur::Should);

        let must_not_clause = BooleanClause::must_not(query.clone_box());
        assert_eq!(must_not_clause.occur, Occur::MustNot);
    }

    #[test]
    fn test_empty_boolean_query() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let reader =
            InvertedIndexReader::new(vec![], storage, InvertedIndexReaderConfig::default())
                .unwrap();

        let query = BooleanQuery::new();

        assert!(query.is_empty());
        assert_eq!(query.cost(&reader).unwrap(), 0);

        let matcher = query.matcher(&reader).unwrap();
        assert!(matcher.is_exhausted());
    }

    // ----- Issue #578: cache_key composition rules -----

    /// `cache_key` composes children and excludes boost (which scales scores,
    /// not membership); a different child term yields a different key.
    #[test]
    fn cache_key_composes_and_excludes_boost() {
        let base = BooleanQueryBuilder::new()
            .must(Box::new(TermQuery::new("f", "a")))
            .should(Box::new(TermQuery::new("g", "b")))
            .build();
        let key = base
            .cache_key()
            .expect("a boolean over cacheable children is cacheable");

        let mut boosted = BooleanQueryBuilder::new()
            .must(Box::new(TermQuery::new("f", "a")))
            .should(Box::new(TermQuery::new("g", "b")))
            .build();
        boosted.set_boost(3.5);
        assert_eq!(
            boosted.cache_key().unwrap(),
            key,
            "boost must not change the cache key"
        );

        let other = BooleanQueryBuilder::new()
            .must(Box::new(TermQuery::new("f", "z")))
            .should(Box::new(TermQuery::new("g", "b")))
            .build();
        assert_ne!(
            other.cache_key().unwrap(),
            key,
            "a different child term must change the key"
        );
    }

    /// A boolean with no positive (Must/Should/Filter) clause is realised over
    /// the whole doc-id space (R1) and must be uncacheable.
    #[test]
    fn cache_key_none_for_mustnot_only() {
        let q = BooleanQueryBuilder::new()
            .must_not(Box::new(TermQuery::new("f", "a")))
            .build();
        assert!(
            q.cache_key().is_none(),
            "a MustNot-only boolean has no positive clause and must be uncacheable"
        );
    }

    /// An uncacheable child (here a span query, whose key is `None`) must make
    /// the whole boolean uncacheable.
    #[test]
    fn cache_key_none_when_child_uncacheable() {
        use crate::lexical::query::span::{SpanQueryWrapper, SpanTermQuery};

        let span: Box<dyn Query> = Box::new(SpanQueryWrapper::new(Box::new(SpanTermQuery::new(
            "f", "a",
        ))));
        assert!(span.cache_key().is_none(), "span queries are not cacheable");

        let q = BooleanQueryBuilder::new()
            .must(span)
            .should(Box::new(TermQuery::new("g", "b")))
            .build();
        assert!(
            q.cache_key().is_none(),
            "an uncacheable child must make the whole boolean uncacheable"
        );
    }

    /// Reader with a sparse id set: ids exist beyond `max_doc()` (sparse
    /// post-merge id spaces, fanout views reporting the global
    /// `max_doc`) — see #997.
    #[derive(Debug)]
    struct SparseIdReader {
        ids: Vec<u64>,
        max_doc: u64,
    }

    impl crate::lexical::reader::LexicalIndexReader for SparseIdReader {
        fn doc_count(&self) -> u64 {
            self.max_doc
        }
        fn max_doc(&self) -> u64 {
            self.max_doc
        }
        fn is_deleted(&self, _doc_id: u64) -> bool {
            false
        }
        fn document(
            &self,
            _doc_id: u64,
        ) -> crate::error::Result<Option<crate::lexical::core::document::Document>> {
            Ok(None)
        }
        fn doc_ids(&self) -> crate::error::Result<Vec<u64>> {
            Ok(self.ids.clone())
        }
        fn term_info(
            &self,
            _field: &str,
            _term: &str,
        ) -> crate::error::Result<Option<crate::lexical::reader::ReaderTermInfo>> {
            Ok(None)
        }
        fn postings(
            &self,
            _field: &str,
            _term: &str,
        ) -> crate::error::Result<Option<Box<dyn crate::lexical::reader::PostingIterator>>>
        {
            Ok(None)
        }
        fn field_stats(
            &self,
            _field: &str,
        ) -> crate::error::Result<Option<crate::lexical::reader::FieldStats>> {
            Ok(None)
        }
        fn close(&mut self) -> crate::error::Result<()> {
            Ok(())
        }
        fn is_closed(&self) -> bool {
            false
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// #997 regression: a MustNot-only query whose negatives all come up
    /// empty must match exactly the docs present in the reader — not the
    /// dense `0..max_doc()` range, which over-scans under the fanout and
    /// cannot reach ids above `max_doc()`.
    #[test]
    fn must_not_only_universe_is_present_docs() {
        let reader = SparseIdReader {
            ids: vec![5, 1500],
            max_doc: 10,
        };
        let query = BooleanQueryBuilder::new()
            .must_not(Box::new(TermQuery::new("body", "absent")))
            .build();

        let mut matcher = query.matcher(&reader).unwrap();
        let mut found = Vec::new();
        while !matcher.is_exhausted() {
            let doc_id = matcher.doc_id();
            if doc_id == u64::MAX {
                break;
            }
            found.push(doc_id);
            if !matcher.next().unwrap() {
                break;
            }
        }

        assert_eq!(
            found,
            vec![5, 1500],
            "universe must be the present ids, not 0..max_doc()"
        );
    }

    /// Issue #580: a `Must` clause of a `ConstantScoreQuery` with a boost of
    /// 0 is rewritten into a `Filter` clause of the query it wraps; another
    /// boost, or a clause of another occurrence, is kept as it is.
    #[test]
    fn a_must_clause_of_a_zero_constant_score_becomes_a_filter() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let reader =
            InvertedIndexReader::new(vec![], storage, InvertedIndexReaderConfig::default())
                .unwrap();
        let constant = |boost: f32| -> Box<dyn Query> {
            Box::new(
                ConstantScoreQuery::new(Box::new(TermQuery::new("title", "x"))).with_boost(boost),
            )
        };

        let query = BooleanQueryBuilder::new()
            .must(constant(0.0))
            .should(Box::new(TermQuery::new("body", "y")))
            .build();
        let rewritten = query.rewrite(&reader).unwrap().expect("rewritten");
        let rewritten = rewritten
            .as_any()
            .downcast_ref::<BooleanQuery>()
            .expect("a BooleanQuery");
        let clauses = rewritten.clauses();
        assert_eq!(clauses.len(), 2);
        assert_eq!(clauses[0].occur, Occur::Filter);
        assert!(
            clauses[0]
                .query
                .as_any()
                .downcast_ref::<TermQuery>()
                .is_some(),
            "the Filter clause holds the wrapped query: {}",
            clauses[0].query.description()
        );
        assert_eq!(clauses[1].occur, Occur::Should);

        for (occur, boost) in [
            (Occur::Must, 1.0),
            (Occur::Should, 0.0),
            (Occur::Filter, 0.0),
            (Occur::MustNot, 0.0),
        ] {
            let mut query = BooleanQuery::new();
            query.add_clause(BooleanClause::new(constant(boost), occur));
            assert!(
                query.rewrite(&reader).unwrap().is_none(),
                "{occur:?} of a constant score of {boost} is kept"
            );
        }
    }

    /// Issue #1951: a query of fixed documents and score, which may say
    /// its index would match `estimate` points, and records each lead cost
    /// and estimate a conjunction passes it. With `check`, its check from
    /// DocValues matches its documents with its score. It counts the matchers
    /// it makes in `matchers`, and the scorers in `scorers`.
    #[derive(Debug, Clone, Default)]
    struct Fixed {
        docs: Vec<u64>,
        score: f32,
        estimate: Option<u64>,
        check: bool,
        leads: Arc<std::sync::Mutex<Vec<(u64, u64)>>>,
        matchers: Arc<std::sync::atomic::AtomicUsize>,
        scorers: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl Query for Fixed {
        fn matcher(
            &self,
            _reader: &dyn LexicalIndexReader,
        ) -> crate::error::Result<Box<dyn Matcher>> {
            self.matchers
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(Box::new(PreComputedMatcher::new(self.docs.clone())))
        }

        fn scorer(
            &self,
            _reader: &dyn LexicalIndexReader,
        ) -> crate::error::Result<Box<dyn Scorer>> {
            self.scorers
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(Box::new(ConstantScorer::new(self.score)))
        }

        fn index_cost_estimate(
            &self,
            _reader: &dyn LexicalIndexReader,
        ) -> crate::error::Result<Option<u64>> {
            Ok(self.estimate)
        }

        fn doc_values_matcher_scorer(
            &self,
            reader: &dyn LexicalIndexReader,
            lead_cost: u64,
            index_estimate: u64,
        ) -> crate::error::Result<Option<crate::lexical::query::MatcherScorer>> {
            self.leads.lock().unwrap().push((lead_cost, index_estimate));
            if !self.check {
                return Ok(None);
            }
            Ok(Some((self.matcher(reader)?, self.scorer(reader)?)))
        }

        fn boost(&self) -> f32 {
            1.0
        }

        fn set_boost(&mut self, _boost: f32) {}

        fn description(&self) -> String {
            format!("Fixed({:?}, estimate {:?})", self.docs, self.estimate)
        }

        fn clone_box(&self) -> Box<dyn Query> {
            Box::new(self.clone())
        }

        fn is_empty(&self, _reader: &dyn LexicalIndexReader) -> crate::error::Result<bool> {
            Ok(self.docs.is_empty())
        }

        fn cost(&self, _reader: &dyn LexicalIndexReader) -> crate::error::Result<u64> {
            Ok(self.docs.len() as u64)
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// Issue #1951: a clause with an estimate learns the lead of the
    /// documents it is asked about. In the matcher, the clauses with an
    /// estimate learn it in the order of their estimates: the cheapest of
    /// the clauses without one and of those before that walk, by the cost
    /// of the walk's matcher (here, all walk, as none checks). In the
    /// scorer, which asks its clauses about the
    /// documents the matcher gives, it is the cheapest of the other
    /// required clauses, their costs and estimates. A `Filter` clause
    /// counts its cost, a `Should` clause, which only the scorer asks about
    /// the required clauses' documents, does not lead, and the only
    /// required clause learns none (`u64::MAX`) in the scorer and is made
    /// alone in the matcher. Without a required clause, no clause learns a
    /// lead.
    #[test]
    fn the_lead_cost_is_the_cheapest_required_clause() {
        let reader = SparseIdReader {
            ids: (0..10).collect(),
            max_doc: 10,
        };
        let leads = Arc::new(std::sync::Mutex::new(Vec::new()));
        let fixed = |docs: std::ops::Range<u64>, estimate: Option<u64>| -> Box<dyn Query> {
            Box::new(Fixed {
                docs: docs.collect(),
                score: 1.0,
                estimate,
                check: false,
                leads: Arc::clone(&leads),
                ..Default::default()
            })
        };
        let learned = |query: &BooleanQuery, scorer: bool| {
            leads.lock().unwrap().clear();
            if scorer {
                query.scorer(&reader).unwrap();
            } else {
                query.matcher(&reader).unwrap();
            }
            std::mem::take(&mut *leads.lock().unwrap())
        };

        let mut query = BooleanQuery::new();
        query.add_must(fixed(0..5, None));
        query.add_must(fixed(1..4, Some(3)));
        query.add_filter(fixed(2..4, None));
        assert_eq!(
            learned(&query, false),
            vec![(2, 3)],
            "matcher: the filter leads"
        );
        assert_eq!(
            learned(&query, true),
            vec![(2, 3)],
            "scorer: the filter leads"
        );

        let mut query = BooleanQuery::new();
        query.add_must(fixed(0..5, None));
        query.add_must(fixed(0..9, Some(4)));
        query.add_must(fixed(0..9, Some(1)));
        assert_eq!(
            learned(&query, false),
            vec![(5, 1), (5, 4)],
            "matcher: the smaller estimate first; its walk gives 9 documents"
        );
        assert_eq!(learned(&query, true), vec![(1, 4), (4, 1)], "scorer");

        let mut query = BooleanQuery::new();
        query.add_must(fixed(0..9, Some(4)));
        query.add_should(fixed(0..5, None));
        assert_eq!(
            learned(&query, false),
            vec![],
            "matcher: the only required clause, made alone"
        );
        assert_eq!(
            learned(&query, true),
            vec![(u64::MAX, 4)],
            "scorer: the only required clause"
        );

        let mut query = BooleanQuery::new();
        query.add_must(fixed(0..5, None));
        query.add_should(fixed(0..9, Some(9)));
        assert_eq!(learned(&query, false), vec![], "matcher: no should clause");
        assert_eq!(
            learned(&query, true),
            vec![(5, 9)],
            "scorer: the must leads"
        );

        let mut query = BooleanQuery::new();
        query.add_should(fixed(0..5, None));
        query.add_should(fixed(0..9, Some(9)));
        assert_eq!(learned(&query, false), vec![], "matcher of should clauses");
        assert_eq!(learned(&query, true), vec![], "scorer of should clauses");
    }

    /// Issue #1951: the scorer sums its clauses in their order, a clause
    /// checked from DocValues in its place: 4e-8 + 4e-8 + 1 rounds to just
    /// above 1 in `f32`, where 4e-8 + 1 + 4e-8, with that clause moved
    /// last, rounds to 1.
    #[test]
    fn a_conjunction_scores_its_clauses_in_their_order() {
        let reader = SparseIdReader {
            ids: vec![0],
            max_doc: 1,
        };
        let leads = Arc::new(std::sync::Mutex::new(Vec::new()));
        let fixed = |score: f32, estimate: Option<u64>| -> Box<dyn Query> {
            Box::new(Fixed {
                docs: vec![0],
                score,
                estimate,
                check: true,
                leads: Arc::clone(&leads),
                ..Default::default()
            })
        };
        let mut query = BooleanQuery::new();
        query.add_must(fixed(4e-8, None));
        query.add_must(fixed(4e-8, Some(10)));
        query.add_should(fixed(1.0, None));

        let score = query.scorer(&reader).unwrap().score(0, 1.0, None).unwrap();
        // The scorer made with the matcher, which sums the scores (Issue
        // #2121).
        let (mut matcher, scorer) = query.matcher_scorer(&reader).unwrap();
        let input = matcher.score_input().unwrap();
        let from_matcher = scorer.score(0, input, None).unwrap();
        assert_eq!(
            *leads.lock().unwrap(),
            vec![(1, 10); 2],
            "the premise: checked"
        );
        let in_order = (4e-8_f32 + 4e-8_f32) + 1.0_f32;
        let moved_last = (4e-8_f32 + 1.0_f32) + 4e-8_f32;
        assert_ne!(in_order.to_bits(), moved_last.to_bits(), "the premise");
        assert_eq!(score.to_bits(), in_order.to_bits(), "score {score}");
        assert_eq!(
            from_matcher.to_bits(),
            in_order.to_bits(),
            "score {from_matcher} from the matcher"
        );
    }

    /// Issue #2121: a conjunction makes its `Must` clauses in the order they
    /// are written, a leaf or a nested query, and its `Filter` clauses after
    /// them, wherever they are written. One that matches nothing spares those
    /// after it, whether the query is scored or only matched.
    #[test]
    fn a_clause_that_matches_nothing_spares_the_filters() {
        let reader = SparseIdReader {
            ids: (0..10).collect(),
            max_doc: 10,
        };
        let made = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let fixed = |empty: bool| -> Box<dyn Query> {
            Box::new(Fixed {
                docs: if empty { vec![] } else { vec![0, 1] },
                score: 1.0,
                matchers: Arc::clone(&made),
                ..Default::default()
            })
        };
        // `empty` is the clause that matches nothing.
        let clause = |kind: usize, empty: usize| match kind {
            0 => BooleanClause::new(fixed(empty == 0), Occur::Must),
            1 => {
                let mut nested = BooleanQuery::new();
                nested.add_should(fixed(empty == 1));
                BooleanClause::new(Box::new(nested), Occur::Must)
            }
            _ => BooleanClause::new(fixed(empty == 2), Occur::Filter),
        };
        for order in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let (filter, musts): (Vec<_>, Vec<_>) = order.iter().partition(|&&kind| kind == 2);
            let making: Vec<usize> = musts.into_iter().chain(filter).copied().collect();
            for empty in 0..4 {
                let made_of_them = making.iter().position(|&kind| kind == empty);
                let mut query = BooleanQuery::new();
                for kind in order {
                    query.add_clause(clause(kind, empty));
                }
                for scored in [true, false] {
                    made.store(0, std::sync::atomic::Ordering::Relaxed);
                    let exhausted = if scored {
                        query.matcher_scorer(&reader).unwrap().0.is_exhausted()
                    } else {
                        query.matcher(&reader).unwrap().is_exhausted()
                    };
                    assert_eq!(
                        (exhausted, made.load(std::sync::atomic::Ordering::Relaxed)),
                        (empty < 3, made_of_them.map_or(3, |at| at + 1)),
                        "clauses {order:?}, {empty} empty, scored {scored}: exhausted, made"
                    );
                }
            }
        }
    }

    /// Issue #2121: a Boolean of any shape that matches nothing makes no
    /// clause's scorer, and the scorer it gives scores 0. One that matches
    /// makes the scorer of each scored clause, its matcher giving the sum of
    /// their scores.
    #[test]
    fn a_boolean_without_a_match_makes_no_scorer() {
        let reader = SparseIdReader {
            ids: (0..10).collect(),
            max_doc: 10,
        };
        let scorers = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        type Clauses = [(Occur, &'static [u64])];
        let build = |minimum: usize, clauses: &Clauses| {
            let mut query = BooleanQuery::new().with_minimum_should_match(minimum);
            for &(occur, docs) in clauses {
                let fixed = Fixed {
                    docs: docs.to_vec(),
                    score: 1.0,
                    scorers: Arc::clone(&scorers),
                    ..Default::default()
                };
                query.add_clause(BooleanClause::new(Box::new(fixed), occur));
            }
            query
        };
        use Occur::{Filter, Must, MustNot, Should};
        let empty: [(&str, usize, &Clauses); 10] = [
            ("musts apart", 0, &[(Must, &[0, 1]), (Must, &[2, 3])]),
            ("an empty must", 0, &[(Must, &[]), (Should, &[1])]),
            (
                "an empty must, excluded",
                0,
                &[(Must, &[]), (Should, &[1]), (MustNot, &[1])],
            ),
            (
                "a must and a filter apart",
                0,
                &[(Filter, &[0]), (Must, &[1])],
            ),
            ("empty shoulds", 0, &[(Should, &[]), (Should, &[])]),
            (
                "empty shoulds, excluded",
                0,
                &[(Should, &[]), (MustNot, &[4])],
            ),
            ("too few shoulds", 2, &[(Should, &[0]), (Should, &[1])]),
            (
                "a must without its should",
                1,
                &[(Must, &[0]), (Should, &[1])],
            ),
            ("an excluded must", 0, &[(Must, &[4]), (MustNot, &[4, 5])]),
            ("an excluded should", 0, &[(Should, &[4]), (MustNot, &[4])]),
        ];
        let made = |query: &BooleanQuery| {
            scorers.store(0, std::sync::atomic::Ordering::Relaxed);
            let (mut matcher, scorer) = query.matcher_scorer(&reader).unwrap();
            let input = if matcher.is_exhausted() {
                1.0
            } else {
                assert_eq!(matcher.doc_id(), 0, "the first match");
                matcher.score_input().unwrap()
            };
            let score = scorer.score(0, input, None).unwrap();
            let made = scorers.load(std::sync::atomic::Ordering::Relaxed);
            (matcher.is_exhausted(), made, score)
        };
        for (name, minimum, clauses) in empty {
            assert_eq!(
                made(&build(minimum, clauses)),
                (true, 0, 0.0),
                "{name}: exhausted, scorers made, score"
            );
        }
        assert_eq!(
            made(&build(
                0,
                &[(Must, &[0, 1]), (Filter, &[0]), (Should, &[0])]
            )),
            (false, 2, 2.0),
            "a match: exhausted, scorers made, score"
        );
    }

    /// `levels` Boolean queries, each the only clause of the one around it,
    /// over one term.
    fn nested_must(levels: usize) -> BooleanQuery {
        let mut query = BooleanQuery::new();
        query.add_must(Box::new(TermQuery::new("title", "a")));
        for _ in 1..levels {
            let mut outer = BooleanQuery::new();
            outer.add_must(Box::new(query));
            query = outer;
        }
        query
    }

    /// Issue #1965: a nested query's cache key grows by a few bytes at each
    /// level, one more when a child's length gains a digit. Escaping each
    /// child key doubled it at each level instead, so that
    /// a filter 30 levels deep, the most a search takes, built a key of
    /// about 6 GB. 20 levels keep that key at about 6 MB, should it come
    /// back.
    #[test]
    fn a_nested_cache_key_grows_linearly_with_its_depth() {
        let lengths: Vec<usize> = (1..=20)
            .map(|levels| nested_must(levels).cache_key().unwrap().len())
            .collect();
        let steps: Vec<usize> = lengths.windows(2).map(|pair| pair[1] - pair[0]).collect();
        assert!(
            steps.iter().all(|&step| step <= 32),
            "steps {steps:?} of lengths {lengths:?}"
        );
        assert!(lengths[19] < 1024, "20 levels: {} bytes", lengths[19]);
    }

    /// A leaf whose cache key is given, which matches nothing.
    #[derive(Debug, Clone)]
    struct Keyed(String);

    impl Query for Keyed {
        fn matcher(
            &self,
            _reader: &dyn LexicalIndexReader,
        ) -> crate::error::Result<Box<dyn Matcher>> {
            Ok(Box::new(PreComputedMatcher::new(Vec::new())))
        }

        fn scorer(
            &self,
            _reader: &dyn LexicalIndexReader,
        ) -> crate::error::Result<Box<dyn Scorer>> {
            Ok(Box::new(
                crate::lexical::query::scorer::ConstantScorer::new(1.0),
            ))
        }

        fn boost(&self) -> f32 {
            1.0
        }

        fn set_boost(&mut self, _boost: f32) {}

        fn description(&self) -> String {
            format!("Keyed({})", self.0)
        }

        fn clone_box(&self) -> Box<dyn Query> {
            Box::new(self.clone())
        }

        fn is_empty(&self, _reader: &dyn LexicalIndexReader) -> crate::error::Result<bool> {
            Ok(true)
        }

        fn cost(&self, _reader: &dyn LexicalIndexReader) -> crate::error::Result<u64> {
            Ok(0)
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn cache_key(&self) -> Option<String> {
            Some(self.0.clone())
        }
    }

    /// Issue #1965: child keys are delimited by their lengths, so that two
    /// Boolean queries over different children never share a key, whatever
    /// the children's keys hold: here, one child whose key reads as two
    /// clauses if child keys were only joined.
    #[test]
    fn cache_keys_of_different_children_differ() {
        let mut two = BooleanQuery::new();
        two.add_must(Box::new(Keyed("a".to_string())));
        two.add_must(Box::new(Keyed("b".to_string())));
        let mut one = BooleanQuery::new();
        one.add_must(Box::new(Keyed("a;Mb".to_string())));
        assert_ne!(two.cache_key(), one.cache_key());
    }
}
