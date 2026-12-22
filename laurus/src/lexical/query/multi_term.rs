//! Multi-term query support.
//!
//! This module provides traits and utilities for queries that match multiple terms,
//! similar to Lucene's MultiTermQuery.
//!
//! Which documents a multi-term query matches does not depend on how it is
//! scored (Issue #1740): its matcher covers every term its automaton matches,
//! whatever their number, and each segment looks those terms up in its own
//! dictionary. The [`RewriteMethod`] decides the scores: the boost for every
//! match, or the BM25 scores of some or all of the terms. A search for the
//! query itself returns the documents that are scored, so a method that limits
//! the terms limits its hits too.

use std::ops::RangeInclusive;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::engine::interrupt::{Interrupt, Site};
use crate::error::{LaurusError, Result};
use crate::lexical::index::inverted::core::automaton::Automaton;
use crate::lexical::index::inverted::reader::InvertedIndexReader;
use crate::lexical::index::structures::doc_bit_set::{DocBitSet, MatchingDocsBuilder};
use crate::lexical::query::boolean::{BooleanClause, BooleanQuery, Occur};
use crate::lexical::query::matcher::{
    BitSetMatcher, DisjunctionMatcher, EmptyMatcher, Matcher, PostingMatcher, PreComputedMatcher,
};
use crate::lexical::query::scorer::{ConstantScorer, Scorer};
use crate::lexical::query::term::TermQuery;
use crate::lexical::query::{Query, check_query_boost};
use crate::lexical::reader::{LexicalIndexReader, MatchingDocs};

/// A query that matches multiple terms based on some pattern or criteria.
///
/// This is the base trait for queries like:
/// - `FuzzyQuery`: matches terms within edit distance
/// - `PrefixQuery`: matches terms with a common prefix
/// - `WildcardQuery`: matches terms matching a wildcard pattern
/// - `RegexpQuery`: matches terms matching a regular expression
///
/// Similar to Lucene's MultiTermQuery, this trait provides a common interface
/// for queries that need to enumerate and match against the term dictionary.
///
/// # Design
///
/// An implementation says which terms match, with its
/// [`automaton`](Self::automaton), and how the matches are scored, with its
/// [`rewrite_method`](Self::rewrite_method).
///
/// # Example (conceptual)
///
/// ```ignore
/// use laurus::lexical::query::multi_term::MultiTermQuery;
/// use laurus::lexical::query::prefix::PrefixQuery;
///
/// let query = PrefixQuery::new("content", "hel");
///
/// // Every term of the field that starts with "hel"
/// let reader = index.reader()?;
/// let matching_terms = query.enumerate_terms(&reader)?;
/// println!("Found {} matching terms", matching_terms.len());
/// ```
pub trait MultiTermQuery: Query {
    /// Get the field name this query searches in.
    fn field(&self) -> &str;

    /// Get the rewrite method.
    fn rewrite_method(&self) -> RewriteMethod;

    /// Build the automaton that decides which terms this query matches.
    ///
    /// # Errors
    ///
    /// Returns an error if the query's pattern is invalid.
    fn automaton(&self) -> Result<Box<dyn Automaton>>;

    /// The factor of the score of a term that this query matches, in the
    /// rewrite methods that score terms. The terms with the highest factors
    /// are scored first. The default is the same for every term, `1.0`.
    ///
    /// # Arguments
    ///
    /// * `term` - A term the query's automaton matches.
    ///
    /// # Returns
    ///
    /// A finite factor of at least `0`.
    fn term_boost(&self, term: &str) -> f32 {
        let _ = term;
        1.0
    }

    /// Whether this query is the copy of [`Query::for_top_scores`] (Issue
    /// #2045): its matcher keeps the posting lists of the most frequent
    /// matching terms unread, for a search that only ranks its top hits. The
    /// default is `false`.
    fn blends(&self) -> bool {
        false
    }

    /// Enumerate every term of the index that this query matches.
    ///
    /// # Arguments
    ///
    /// * `reader` - The index reader to enumerate terms from
    ///
    /// # Returns
    ///
    /// A vector of tuples in ascending order of the terms, containing:
    /// - `term`: The matching term text
    /// - `doc_freq`: Number of documents containing this term
    /// - `boost`: The factor of the term's score (see
    ///   [`term_boost`](Self::term_boost))
    ///
    /// It is empty if the reader cannot enumerate terms.
    ///
    /// # Errors
    ///
    /// Returns an error if the automaton cannot be built or a term dictionary
    /// cannot be read.
    fn enumerate_terms(&self, reader: &dyn LexicalIndexReader) -> Result<Vec<(String, u64, f32)>> {
        let automaton = self.automaton()?;
        let terms = reader
            .matching_terms(MultiTermQuery::field(self), automaton.as_ref())?
            .unwrap_or_default();
        Ok(terms
            .into_iter()
            .map(|(term, doc_freq)| {
                let boost = self.term_boost(&term);
                (term, doc_freq, boost)
            })
            .collect())
    }

    /// Rewrite the query into a `BooleanQuery` of the terms its
    /// [`rewrite_method`](Self::rewrite_method) scores: the top ones of a
    /// method with a limit, otherwise every term.
    ///
    /// # Arguments
    ///
    /// * `reader` - The index reader to enumerate terms from
    ///
    /// # Errors
    ///
    /// Returns an error if the terms cannot be enumerated.
    fn rewrite(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Query>> {
        let mut terms = self.enumerate_terms(reader)?;
        if let Some(limit) = self.rewrite_method().max_expansions() {
            keep_top_terms(&mut terms, limit);
        }
        let blended = match self.rewrite_method() {
            RewriteMethod::TopTermsBlended { .. } => {
                terms.iter().map(|(_, doc_freq, _)| *doc_freq).max()
            }
            _ => None,
        };
        // Without terms, the query produces an EmptyMatcher.
        let mut boolean_query = BooleanQuery::new();
        boolean_query.set_boost(self.boost());
        let field = MultiTermQuery::field(self);
        for (term, _, boost) in terms {
            let mut term_query = TermQuery::new(field, term).with_boost(boost);
            if let Some(doc_freq) = blended {
                term_query = term_query.with_doc_freq(doc_freq);
            }
            boolean_query.add_clause(BooleanClause::new(Box::new(term_query), Occur::Should));
        }
        Ok(Box::new(boolean_query))
    }
}

/// Keep the `limit` terms that rank best: by boost, then by document
/// frequency, then in the order of the terms.
fn keep_top_terms(terms: &mut Vec<(String, u64, f32)>, limit: usize) {
    if terms.len() <= limit {
        return;
    }
    if limit > 0 {
        terms.select_nth_unstable_by(limit - 1, |a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.0.cmp(&b.0))
        });
    }
    terms.truncate(limit);
}

/// The matcher of a multi-term query: every document that holds a term its
/// automaton matches.
///
/// The reader gathers the documents before the search walks them. Where
/// they are dense it holds them in a bit set, which the matcher walks as it
/// is; otherwise the matcher walks a sorted list of them (Issue #2041).
///
/// The copy of [`Query::for_top_scores`] ([`MultiTermQuery::blends`]) has
/// the reader keep the posting lists of the most frequent terms unread
/// (Issue #2045), and walks them beside the gathered documents: a top-k
/// search reads them only as far as its floor lets it.
///
/// # Arguments
///
/// * `query` - The multi-term query.
/// * `reader` - The reader whose documents are matched.
///
/// # Errors
///
/// Returns an error if the automaton cannot be built, or a dictionary or a
/// posting list cannot be read.
pub(crate) fn multi_term_matcher<Q: MultiTermQuery>(
    query: &Q,
    reader: &dyn LexicalIndexReader,
) -> Result<Box<dyn Matcher>> {
    let automaton = query.automaton()?;
    let field = MultiTermQuery::field(query);
    if !query.blends() {
        return Ok(match reader.matching_docs(field, automaton.as_ref())? {
            Some(docs) => gathered_matcher(docs),
            None => Box::new(EmptyMatcher::new()),
        });
    }
    let Some(blended) = reader.blended_matching_docs(field, automaton.as_ref())? else {
        return Ok(Box::new(EmptyMatcher::new()));
    };
    if blended.postings.is_empty() {
        return Ok(gathered_matcher(blended.docs));
    }
    // A bit set is shared with the matcher, which adds the lists' documents
    // to it once it gathers them, without copying it.
    let (gathered, set): (Box<dyn Matcher>, _) = match blended.docs {
        MatchingDocs::Dense(docs) => {
            let cost = docs.len();
            let docs = Arc::new(docs);
            (
                Box::new(BitSetMatcher::with_cost(docs.clone(), cost)),
                Some((docs, cost)),
            )
        }
        docs => (gathered_matcher(docs), None),
    };
    #[cfg(test)]
    BLENDED.with(|count| count.set(count.get() + 1));
    let mut kept: Vec<Box<dyn Matcher>> = Vec::with_capacity(blended.postings.len());
    for postings in blended.postings {
        kept.push(Box::new(PostingMatcher::new(postings)?));
    }
    Ok(Box::new(BlendedMatcher::new(
        gathered,
        set,
        kept,
        blended.doc_ids,
    )))
}

/// The documents of the lists a [`BlendedMatcher`] keeps unread that cost
/// about as much to gather into a set as one move of one of the lists costs
/// in its walk (Issue #2045): a list's move skips within it or decodes its
/// next block, where gathering a document copies it from a decoded block
/// and sets its bit. On the 8.8M MS MARCO passages in one segment, the
/// slowest searches of an OR or an AND of a term and a prefix took up to
/// about 2.5 times what gathering every list took; without gathering, an
/// OR's took up to 6 times.
const KEPT_DOCS_PER_LIST_MOVE: u64 = 8;

/// The number of doc ids a [`BlendedMatcher`] gathers at a time, between
/// which it checks for an interrupt as a reader gathering lists does.
const GATHER_BLOCK: usize = 256;

/// The matcher of a multi-term query whose reader kept the posting lists of
/// its most frequent terms unread (Issue #2045).
///
/// It walks the lists beside the gathered documents as a disjunction, which
/// a top-k search stops early once its floor passes the query's constant
/// score. A search whose floor stays below it, such as an OR of the query
/// and a rare term, moves the matcher over many documents instead, and a
/// conjunction moves it to each of its lead's documents, which moves every
/// list behind it. The lists count their moves: once those have cost about
/// what gathering the lists would have ([`KEPT_DOCS_PER_LIST_MOVE`]), the
/// matcher gathers what remains of them into one set with the gathered
/// documents and walks that set. As in a ski rental, it then costs a small
/// multiple of what gathering the lists before the search would have:
/// the walk until it gathers costs about as much as gathering.
#[derive(Debug)]
struct BlendedMatcher {
    /// The walk of the lists, or the set once gathered.
    state: Blend,
    /// The moves of the lists in the walk, which they count.
    moves: Arc<AtomicU64>,
    /// The moves of the lists at which the matcher gathers.
    budget: u64,
    /// The gathered documents' bit set, if they are held in one, and the
    /// number of its documents: the walk shares it.
    set: Option<(Arc<DocBitSet>, u64)>,
    /// The doc ids of the segment, which a gathered set spans.
    doc_ids: RangeInclusive<u64>,
}

/// What a [`BlendedMatcher`] walks.
#[derive(Debug)]
enum Blend {
    /// The disjunction of the gathered documents and the lists kept unread.
    Walking(DisjunctionMatcher),
    /// The documents of both, from where the walk stopped on.
    Gathered(Box<dyn Matcher>),
}

impl BlendedMatcher {
    /// A matcher on the first document of `gathered` and of the lists of
    /// `kept`, within the segment's `doc_ids`. `set` is the bit set
    /// `gathered` walks, if it walks one, and its number of documents. The
    /// budget of the lists' moves comes from their costs, which count their
    /// documents.
    fn new(
        gathered: Box<dyn Matcher>,
        set: Option<(Arc<DocBitSet>, u64)>,
        kept: Vec<Box<dyn Matcher>>,
        doc_ids: RangeInclusive<u64>,
    ) -> Self {
        let kept_docs: u64 = kept.iter().map(|list| list.cost()).sum();
        let moves = Arc::new(AtomicU64::new(0));
        let mut matchers = Vec::with_capacity(kept.len() + 1);
        matchers.push(gathered);
        for list in kept {
            matchers.push(Box::new(CountedMatcher {
                inner: list,
                moves: moves.clone(),
            }));
        }
        BlendedMatcher {
            state: Blend::Walking(DisjunctionMatcher::new(matchers)),
            moves,
            budget: kept_docs / KEPT_DOCS_PER_LIST_MOVE,
            set,
            doc_ids,
        }
    }

    /// The matcher walked now.
    fn current(&self) -> &dyn Matcher {
        match &self.state {
            Blend::Walking(walk) => walk,
            Blend::Gathered(set) => set.as_ref(),
        }
    }

    /// Before a move of the walk, gather what remains of it once the lists'
    /// moves have spent the budget.
    fn spend_move(&mut self) -> Result<()> {
        let Blend::Walking(walk) = &self.state else {
            return Ok(());
        };
        if self.moves.load(Ordering::Relaxed) < self.budget || walk.is_exhausted() {
            return Ok(());
        }
        let Blend::Walking(walk) = std::mem::replace(
            &mut self.state,
            Blend::Gathered(Box::new(EmptyMatcher::new())),
        ) else {
            unreachable!("the state was checked to be a walk");
        };
        self.state = Blend::Gathered(gather_rest(walk, self.set.take(), &self.doc_ids)?);
        Ok(())
    }
}

/// A list a [`BlendedMatcher`] keeps unread, which counts its moves in the
/// walk into the matcher's shared count (Issue #2045). Reading it a block at
/// a time, as gathering does, is not counted.
#[derive(Debug)]
struct CountedMatcher {
    /// The list's matcher.
    inner: Box<dyn Matcher>,
    /// The count of the matcher's lists' moves.
    moves: Arc<AtomicU64>,
}

impl Matcher for CountedMatcher {
    fn doc_id(&self) -> u64 {
        self.inner.doc_id()
    }

    fn next(&mut self) -> Result<bool> {
        self.moves.fetch_add(1, Ordering::Relaxed);
        self.inner.next()
    }

    fn skip_to(&mut self, target: u64) -> Result<bool> {
        self.moves.fetch_add(1, Ordering::Relaxed);
        self.inner.skip_to(target)
    }

    fn cost(&self) -> u64 {
        self.inner.cost()
    }

    fn is_exhausted(&self) -> bool {
        self.inner.is_exhausted()
    }

    fn term_freq(&self) -> u64 {
        self.inner.term_freq()
    }

    fn weighted_term_freq(&self) -> f32 {
        self.inner.weighted_term_freq()
    }

    fn fill_until(
        &mut self,
        upto: u64,
        docs: &mut [u64],
        tfs: &mut [f32],
    ) -> Result<(usize, bool)> {
        self.inner.fill_until(upto, docs, tfs)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// The documents of `walk` from its current one on, gathered into one set
/// over `doc_ids` (Issue #2045), and a matcher on that document.
///
/// With `set`, the gathered documents' bit set the walk shares, and its
/// number of documents, the other matchers' documents are added to that
/// set, which the walk's own matcher of it, dropped first, no longer
/// shares: gathering costs no copy of it, only the documents added.
/// Without, every matcher's documents are gathered anew.
fn gather_rest(
    walk: DisjunctionMatcher,
    set: Option<(Arc<DocBitSet>, u64)>,
    doc_ids: &RangeInclusive<u64>,
) -> Result<Box<dyn Matcher>> {
    /// Where the documents are gathered.
    enum Target {
        Set(DocBitSet, u64),
        Builder(MatchingDocsBuilder),
    }
    let doc = walk.doc_id();
    let mut matchers = walk.into_matchers();
    let mut into = match set {
        Some((set, cost)) => {
            matchers.retain(|matcher| !matcher.as_any().is::<BitSetMatcher<Arc<DocBitSet>>>());
            let set = Arc::try_unwrap(set).unwrap_or_else(|set| set.as_ref().clone());
            Target::Set(set, cost)
        }
        None => Target::Builder(MatchingDocsBuilder::new(*doc_ids.start(), *doc_ids.end())),
    };
    // Each matcher's documents are read a block at a time, as a reader
    // gathering lists decodes them, not one move at a time.
    let mut docs = [0u64; GATHER_BLOCK];
    let mut tfs = [0f32; GATHER_BLOCK];
    let mut ids: Vec<u32> = Vec::with_capacity(GATHER_BLOCK);
    let mut unchecked: u64 = 0;
    for mut matcher in matchers {
        let mut more =
            !matcher.is_exhausted() && (matcher.doc_id() >= doc || matcher.skip_to(doc)?);
        while more {
            let (read, left) = matcher.fill_block(&mut docs, &mut tfs)?;
            more = left;
            let read = &docs[..read];
            match &mut into {
                Target::Set(set, cost) => {
                    read.iter().for_each(|&id| set.insert(id));
                    *cost += read.len() as u64;
                }
                Target::Builder(builder) => {
                    ids.clear();
                    for &id in read {
                        ids.push(u32::try_from(id).map_err(|_| {
                            LaurusError::internal(format!(
                                "doc id {id} of a posting list exceeds u32"
                            ))
                        })?);
                    }
                    builder.add_ascending(&ids);
                }
            }
            unchecked += read.len() as u64;
            Interrupt::check_current_after(Site::Postings, &mut unchecked)?;
        }
    }
    let mut matcher = match into {
        // The count may hold a document twice: it is a cost, not a total.
        Target::Set(set, cost) => Box::new(BitSetMatcher::with_cost(set, cost)),
        Target::Builder(builder) => gathered_matcher(builder.build(None)),
    };
    matcher.skip_to(doc)?;
    Ok(matcher)
}

impl Matcher for BlendedMatcher {
    fn doc_id(&self) -> u64 {
        self.current().doc_id()
    }

    fn next(&mut self) -> Result<bool> {
        self.spend_move()?;
        match &mut self.state {
            Blend::Walking(walk) => walk.next(),
            Blend::Gathered(set) => set.next(),
        }
    }

    fn skip_to(&mut self, target: u64) -> Result<bool> {
        self.spend_move()?;
        match &mut self.state {
            Blend::Walking(walk) => walk.skip_to(target),
            Blend::Gathered(set) => set.skip_to(target),
        }
    }

    fn cost(&self) -> u64 {
        self.current().cost()
    }

    fn is_exhausted(&self) -> bool {
        self.current().is_exhausted()
    }

    fn term_freq(&self) -> u64 {
        self.current().term_freq()
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
thread_local! {
    /// The matchers [`multi_term_matcher`] made on this thread that walk
    /// posting lists kept unread (Issue #2045), for tests of which searches
    /// keep them.
    pub(crate) static BLENDED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The matcher of the documents a reader gathered for a multi-term query.
fn gathered_matcher(docs: MatchingDocs) -> Box<dyn Matcher> {
    match docs {
        MatchingDocs::Dense(docs) => Box::new(BitSetMatcher::new(docs)),
        MatchingDocs::Sparse(docs) if docs.is_empty() => Box::new(EmptyMatcher::new()),
        MatchingDocs::Sparse(docs) => Box::new(PreComputedMatcher::new(docs.iter().collect())),
    }
}

/// [`Query::for_top_scores`] of a multi-term query (Issue #2045): a copy
/// marked by `mark` to [`blend`](MultiTermQuery::blends), under a rewrite
/// method that scores by a constant, and `None` under one that scores terms
/// (it is rewritten into a Boolean query of its terms) or for a copy.
pub(crate) fn multi_term_for_top_scores<Q: MultiTermQuery + Clone + 'static>(
    query: &Q,
    mark: fn(&mut Q),
) -> Option<Box<dyn Query>> {
    if query.blends() || !query.rewrite_method().is_constant_score() {
        return None;
    }
    let mut copy = query.clone();
    mark(&mut copy);
    Some(Box::new(copy))
}

/// The scorer of a multi-term query.
///
/// # Arguments
///
/// * `query` - The multi-term query.
/// * `reader` - The reader whose documents are scored.
///
/// # Errors
///
/// Returns an error if the terms to score cannot be enumerated.
pub(crate) fn multi_term_scorer<Q: MultiTermQuery>(
    query: &Q,
    reader: &dyn LexicalIndexReader,
) -> Result<Box<dyn Scorer>> {
    if query.rewrite_method().is_constant_score() {
        return Ok(Box::new(ConstantScorer::with_boost(1.0, query.boost())));
    }
    MultiTermQuery::rewrite(query, reader)?.scorer(reader)
}

/// What [`Query::rewrite`] returns for a multi-term query.
///
/// `None` for a constant score, which needs no statistics of the index, and
/// for a reader of one segment, whose statistics are not the index's: the
/// matcher and the scorer then work on the query itself.
///
/// # Arguments
///
/// * `query` - The multi-term query.
/// * `reader` - The reader the search runs against.
///
/// # Errors
///
/// Returns an error if the terms cannot be enumerated.
pub(crate) fn rewrite_multi_term<Q: MultiTermQuery>(
    query: &Q,
    reader: &dyn LexicalIndexReader,
) -> Result<Option<Box<dyn Query>>> {
    if query.rewrite_method().is_constant_score() || !reader.as_any().is::<InvertedIndexReader>() {
        return Ok(None);
    }
    Ok(Some(MultiTermQuery::rewrite(query, reader)?))
}

/// What [`Query::validate_boosts`] checks for a multi-term query: its boost,
/// and that its rewrite method scores any term.
///
/// # Arguments
///
/// * `query` - The multi-term query.
///
/// # Errors
///
/// Returns [`LaurusError::InvalidArgument`] for a boost that is not finite or
/// is negative, or for a limit of no terms, which would find nothing without
/// an error (Issue #1740).
pub(crate) fn validate_multi_term<Q: MultiTermQuery>(query: &Q) -> Result<()> {
    check_query_boost(query.boost(), || query.description())?;
    if query.rewrite_method().max_expansions() == Some(0) {
        return Err(LaurusError::invalid_argument(format!(
            "max_expansions must be at least 1, got 0: {}",
            query.description()
        )));
    }
    Ok(())
}

/// Rewrite strategies for multi-term queries.
///
/// Similar to Lucene's RewriteMethod, these strategies determine how the
/// matches of a multi-term query are scored.
///
/// # Strategies
///
/// - **ConstantScore** (the default of a prefix, wildcard or regexp query):
///   every match scores the query's boost
/// - **TopTermsScoring** and **TopTermsBlended**: the top N terms are scored
/// - **BooleanQuery**: every term is scored
///
/// The choice affects the scores, the cost of a search, and with a limit the
/// documents a search for the query returns. A filter and an exclusion use the
/// set of matches alone, which covers every term with each of them.
///
/// A limit of `0` is rejected by a search (see [`Query::validate_boosts`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RewriteMethod {
    /// Score the top N terms as the clauses of a BooleanQuery, each with its
    /// factor (see [`MultiTermQuery::term_boost`]): the terms with the highest
    /// factors, among equal ones the most frequent, and among equally frequent
    /// ones the first.
    ///
    /// Similar to Lucene's TopTermsScoringBooleanQueryRewrite.
    TopTermsScoring { max_expansions: usize },

    /// Score the top N terms as `TopTermsScoring` does, but each as if it were
    /// in as many documents as the most frequent of them. Otherwise the rarest
    /// term typically ranks highest. The default of a fuzzy query, with 50.
    ///
    /// Similar to Lucene's TopTermsBlendedFreqScoringRewrite.
    TopTermsBlended { max_expansions: usize },

    /// Every match scores the query's boost, whatever its term and however
    /// many terms match.
    ///
    /// Similar to Lucene's CONSTANT_SCORE_REWRITE.
    ConstantScore,

    /// Score every matching term as a clause of a BooleanQuery.
    ///
    /// The cost of a search grows faster than the number of terms, to
    /// minutes for 10,000 terms in a large segment, and nothing limits it.
    ///
    /// Similar to Lucene's SCORING_BOOLEAN_REWRITE, which has a limit on the
    /// clauses.
    BooleanQuery,
}

impl Default for RewriteMethod {
    /// The default of a prefix, wildcard or regexp query, as in Lucene.
    fn default() -> Self {
        RewriteMethod::ConstantScore
    }
}

impl RewriteMethod {
    /// Get the maximum number of terms that are scored, if the method has one.
    pub fn max_expansions(&self) -> Option<usize> {
        match self {
            RewriteMethod::TopTermsScoring { max_expansions } => Some(*max_expansions),
            RewriteMethod::TopTermsBlended { max_expansions } => Some(*max_expansions),
            RewriteMethod::ConstantScore => None,
            RewriteMethod::BooleanQuery => None,
        }
    }

    /// Check if this rewrite method uses constant scoring.
    pub fn is_constant_score(&self) -> bool {
        matches!(self, RewriteMethod::ConstantScore)
    }

    /// Check if this rewrite method limits the number of expanded terms.
    pub fn is_top_terms(&self) -> bool {
        matches!(
            self,
            RewriteMethod::TopTermsScoring { .. } | RewriteMethod::TopTermsBlended { .. }
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Issue #2045: a blended matcher that gathers what remains of its walk
    /// after any number of moves, into a copy of a gathered bit set or into
    /// a new set, moves through the documents of its matchers as a matcher
    /// of their union does, by `next` and by `skip_to` targets drawn from a
    /// fixed seed, some behind the matchers the walk left lagging.
    #[test]
    fn a_blended_matcher_moves_as_the_union_wherever_it_gathers() {
        const SPAN: u64 = 5_000;
        let gathered_ids: Vec<u64> = (0..SPAN).filter(|id| id.is_multiple_of(3)).collect();
        let kept_ids: Vec<Vec<u64>> = [(7, 0), (11, 1), (13, 5), (97, 2)]
            .iter()
            .map(|&(step, from)| (from..SPAN).step_by(step).collect())
            .collect();
        let mut union: Vec<u64> = gathered_ids
            .iter()
            .chain(kept_ids.iter().flatten())
            .copied()
            .collect();
        union.sort_unstable();
        union.dedup();

        let mut gathered_at = Vec::new();
        for dense in [true, false] {
            for budget in [0u64, 1, 2, 5, 40, 300, u64::MAX] {
                for seed in 1..=8u64 {
                    let (gathered, set): (Box<dyn Matcher>, _) = if dense {
                        let docs = DocBitSet::from_ids(0, SPAN, gathered_ids.iter().copied());
                        let cost = docs.len();
                        let docs = Arc::new(docs);
                        (
                            Box::new(BitSetMatcher::with_cost(docs.clone(), cost)),
                            Some((docs, cost)),
                        )
                    } else {
                        (
                            Box::new(PreComputedMatcher::new(gathered_ids.clone())),
                            None,
                        )
                    };
                    let kept: Vec<Box<dyn Matcher>> = kept_ids
                        .iter()
                        .map(|ids| {
                            Box::new(PreComputedMatcher::new(ids.clone())) as Box<dyn Matcher>
                        })
                        .collect();
                    let mut blended = BlendedMatcher::new(gathered, set, kept, 0..=SPAN - 1);
                    blended.budget = budget;
                    let mut reference = PreComputedMatcher::new(union.clone());
                    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    let mut draw = move || {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        state
                    };
                    let at = format!("dense {dense}, a budget of {budget}, seed {seed}");
                    let mut made = 0u64;
                    while !reference.is_exhausted() {
                        let (found, expected) = if draw() % 3 == 0 {
                            (blended.next().unwrap(), reference.next().unwrap())
                        } else {
                            let target = reference.doc_id() + 1 + draw() % 200;
                            (
                                blended.skip_to(target).unwrap(),
                                reference.skip_to(target).unwrap(),
                            )
                        };
                        made += 1;
                        assert_eq!(found, expected, "{at}, move {made}");
                        assert_eq!(
                            (blended.doc_id(), blended.is_exhausted()),
                            (reference.doc_id(), reference.is_exhausted()),
                            "{at}, move {made}"
                        );
                    }
                    // The lists' moves stop counting once the matcher
                    // gathered, which it did only once they spent the
                    // budget: at once without one, never with an endless one.
                    let gathered = matches!(blended.state, Blend::Gathered(_));
                    let counted = blended.moves.load(Ordering::Relaxed);
                    if gathered {
                        gathered_at.push(budget);
                        assert!(counted >= budget, "{at}: gathered after {counted} moves");
                    }
                    match budget {
                        0 => assert!(gathered, "{at}"),
                        u64::MAX => assert!(!gathered && counted > 0, "{at}"),
                        _ => {}
                    }
                }
            }
        }
        assert!(
            gathered_at.len() > 50,
            "{} walks gathered",
            gathered_at.len()
        );
    }

    /// The boost ranks first, then the document frequency, then the order of
    /// the terms.
    #[test]
    fn top_terms_rank_by_boost_then_frequency_then_term() {
        let terms = || {
            vec![
                ("a".to_string(), 1, 1.0),
                ("b".to_string(), 9, 0.5),
                ("c".to_string(), 3, 1.0),
                ("d".to_string(), 3, 1.0),
                ("e".to_string(), 2, 1.0),
            ]
        };
        for (limit, expected) in [
            (0, vec![]),
            (1, vec!["c"]),
            (2, vec!["c", "d"]),
            (3, vec!["c", "d", "e"]),
            (4, vec!["a", "c", "d", "e"]),
            (5, vec!["a", "b", "c", "d", "e"]),
            (9, vec!["a", "b", "c", "d", "e"]),
        ] {
            let mut kept = terms();
            keep_top_terms(&mut kept, limit);
            let mut kept: Vec<&str> = kept.iter().map(|(term, _, _)| term.as_str()).collect();
            kept.sort_unstable();
            assert_eq!(kept, expected, "limit {limit}");
        }
    }
}
