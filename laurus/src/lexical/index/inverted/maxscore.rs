//! Block-max MaxScore for a top-level disjunction, alone or with required
//! clauses (Issues #2024, #2034 and #2036), for either, or a single term,
//! with excluded clauses (Issue #2127), and for a disjunction beside a filter
//! (Issue #2131).
//!
//! A top-k search of a Boolean query of two or more `Should` clauses alone,
//! with any `minimum_should_match`, or of one `Must` clause with one or
//! more `Should` clauses and no `minimum_should_match`, each a term, a
//! synonym, a phrase, a graph phrase, or a prefix, wildcard, regexp or
//! fuzzy query that scores by a constant (Issue #2042), runs on
//! [`MaxScoreExecutor`] instead of the Boolean's own matcher and scorer.
//! Lucene's `BooleanScorerSupplier` runs the first on its
//! `MaxScoreBulkScorer`, or with a `minimumNumberShouldMatch` above 1 on its
//! `WANDScorer`, and the second on its `ReqOptSumScorer`. The design follows
//! Lucene's; the code is laurus's own. Either may have `MustNot` clauses too,
//! of any kind, and so may a single term.
//!
//! The documents are cut into *outer windows* at the block boundaries of
//! the clauses. In a window, each clause's bound is the largest bound of its
//! blocks there ([`Scorer::max_score_between`]). Ordered by bound over cost,
//! the clauses whose bounds sum to no more than the collector's floor (the
//! k-th score) are *non-essential*: a document that only they match cannot
//! enter the top k. The *essential* clauses are read in batches into an
//! *inner window* of documents, and scored with the BM25 SIMD kernel. Each
//! document found is then given the non-essential clauses' scores, from the
//! last of that order back, until its score with the bounds still to add
//! cannot pass the floor. A clause's matcher is moved only to the documents
//! that get that far. Without a floor (the top k is not full, or the
//! collector counts an exact total), every clause is essential.
//!
//! With a `minimum_should_match` `m` above 1 (Issue #2036), a document must
//! match `m` clauses, and any `m - 1` clauses may also be non-essential: a
//! document that only they match cannot match enough, as Lucene's
//! `WANDScorer` keeps clauses in its tail. A clause is thus non-essential
//! when the non-essential clauses' bounds sum to no more than the floor, or
//! when they are `m - 1` clauses at most. Without a floor, the `m - 1`
//! clauses of the highest cost are non-essential, so that the `n - m + 1`
//! cheapest are read, as Lucene counts the cost of such a disjunction. Each
//! candidate counts the clauses it matches: one that cannot reach `m` with
//! the non-essential clauses still to add is dropped, and one that matches
//! fewer than `m` is not collected. The counting runs in its own instance
//! of the search's loops, so that a disjunction that counts nothing runs
//! the code it ran before. In a segment where fewer than `m` clauses match
//! anything, no document matches, as `BooleanQuery::build_matcher` decides.
//!
//! With `Must` clauses (one, from [`is_maxscore_eligible`]; the executor
//! takes any number), the one of the lowest cost leads: it is the only
//! essential clause, so that its documents are the candidates, with or
//! without a floor. The other `Must` clauses are non-essential and
//! required, added first, so that a candidate that one does not match is
//! dropped; the `Should` clauses are non-essential as above. A window
//! starts no earlier than the documents the `Must` clauses' matchers are
//! on, and the search ends once one runs out.
//!
//! The `MustNot` clauses (Issue #2127) take no part in the windows. They
//! are asked about a candidate last, when its score would enter the top k,
//! and one they match is not collected, so it never raises the floor. Few
//! documents get that far, so few are asked about. When most of them turn
//! out to be excluded, as by a clause that matches most of the index, the
//! non-essential clauses' scores of those were read for nothing: the
//! `MustNot` clauses are then asked first, about each candidate that the
//! bounds let pass ([`Exclusion`]). Lucene's `ReqExclBulkScorer` reads the
//! excluded documents of a window into a bit set instead.
//!
//! Beside a `Filter` clause (Issue #2131), of which only a cached set is used,
//! a disjunction runs in one of two ways, by the number of documents that the
//! filter leaves in the segment ([`walks_the_filter`]). Where it leaves many,
//! they are looked for in windows as above. A window starts no earlier than the
//! filter's next document, and the filter is asked about a candidate as the
//! `MustNot` clauses are, last or first. Where it leaves few, the floor rises
//! too slowly for the windows to skip much, and the filter's documents are
//! visited one by one instead ([`Walk`]). A disjunction with a phrase is left
//! to the Boolean's matcher unless the filter leaves over half.
//!
//! A segment that no document can match, as one that does not hold a `Must`
//! clause's term, costs the clauses' matchers only: their scorers and the
//! `MustNot` clauses' matchers are made for a segment where a document can.
//!
//! A document's score is the one [`BooleanScorer`] gives it: the clauses'
//! scores added in the clauses' order, in `f32`, times the query's boost.
//! The inner window keeps each essential clause's score, rather than a sum,
//! so that the order of the reads does not change the rounding. The score
//! does not depend on the segments or the windows, and the top k and the
//! order of ties are those of an exhaustive search. The pruning compares
//! with the floor the highest `f32` score a sum of bounds allows, which no
//! rounding of a sum of scores within them can exceed
//! ([`MaxScore::ceiling`]), or, for a candidate's own scores and the
//! bounds left, the sum raised by more than any rounding can add
//! ([`MaxScore::upper`]), so rounding cannot drop a competitive document. Of
//! every clause's bounds, it is their sum in the clauses' order, as a score is
//! summed ([`highest_score`]).
//! A document that scores the floor cannot enter the top k, which ranks
//! ties by the lower doc id: the executor collects in doc id order, and a
//! per-segment fanout shares a floor just below the k-th score (Issue
//! #2047), so a clause whose bounds can only tie the floor is not read.
//!
//! [`Scorer::max_score_between`]: crate::lexical::query::scorer::Scorer::max_score_between
//! [`BooleanScorer`]: crate::lexical::query::scorer::BooleanScorer

use std::cell::Cell;

use crate::engine::interrupt::{CHECK_INTERVAL, Interrupt, Site};
use crate::error::Result;
use crate::lexical::index::inverted::filter_docs::FilterDocsMatcher;
use crate::lexical::index::inverted::query_cache::OnMiss;
use crate::lexical::query::Query;
use crate::lexical::query::boolean::{BooleanClause, BooleanQuery, Occur, cached_filter_docs};
use crate::lexical::query::collector::Collector;
use crate::lexical::query::fuzzy::FuzzyQuery;
use crate::lexical::query::graph_phrase::GraphPhraseQuery;
use crate::lexical::query::matcher::{LeafMatcher, Matcher, any_matches};
use crate::lexical::query::multi_term::MultiTermQuery;
use crate::lexical::query::phrase::PhraseQuery;
use crate::lexical::query::prefix::PrefixQuery;
use crate::lexical::query::regexp::RegexpQuery;
use crate::lexical::query::scorer::LeafScorer;
use crate::lexical::query::synonym::SynonymQuery;
use crate::lexical::query::term::TermQuery;
use crate::lexical::query::wildcard::WildcardQuery;
use crate::lexical::reader::LexicalIndexReader;

/// The most documents an inner window spans.
const MAX_WINDOW: usize = 4096;
/// The fewest documents an inner window spans, however many clauses there
/// are. A multiple of 64, the documents of a word of the window's bitset.
const MIN_WINDOW: usize = 64;
/// The clause scores an inner window keeps at most (128 KiB), unless the
/// clauses are so many that [`MIN_WINDOW`] documents need more.
const WINDOW_SCORES: usize = 1 << 15;
/// The documents of the first inner window while the collector has no
/// floor. Each next one is twice as long, up to the window's size: a short
/// first window lets the top k fill, and the floor appear, early.
const FIRST_WINDOW: u64 = 256;
/// The postings read from a clause at once.
const BATCH: usize = 128;
/// The candidates per clause an outer window should yield on average, as in
/// Lucene: outer windows that yield fewer grow, up to [`MAX_WINDOW`]
/// documents, since each one costs a partition of the clauses.
const CANDIDATES_PER_CLAUSE: u64 = 32;

/// Whether `query` is a leaf the executor supports: a [`TermQuery`], a
/// [`SynonymQuery`], a [`PhraseQuery`] or a [`GraphPhraseQuery`] (Issue
/// #1936). Each one's BM25 scorer bounds its own scores, and on a confirmed
/// match its matcher reports the frequency the scorer scores: a phrase's
/// frequency, weighted by its slack when sloppy, or a graph phrase's, each
/// match weighing at most 1 by its arc boosts. A graph phrase scores as a
/// phrase does, with the largest sum of IDFs along a path and its boost
/// times the largest product of a path's arc boosts, and BM25's bound
/// holds for any frequency. A phrase's matcher moves from match to match,
/// checking positions as it goes, as Lucene's does under its WAND.
///
/// A multi-term query that scores by a constant is a leaf too (see
/// [`is_constant_multi_term`]).
fn is_maxscore_leaf(query: &dyn Query) -> bool {
    let any = query.as_any();
    any.is::<TermQuery>()
        || any.is::<SynonymQuery>()
        || is_phrase(any)
        || is_constant_multi_term(any)
}

/// Whether `any` is a [`PhraseQuery`] or a [`GraphPhraseQuery`], whose matcher
/// checks the positions of every document that holds the terms to find the next
/// match.
fn is_phrase(any: &dyn std::any::Any) -> bool {
    any.is::<PhraseQuery>() || any.is::<GraphPhraseQuery>()
}

/// Whether `any` is a [`PrefixQuery`], a [`WildcardQuery`], a
/// [`RegexpQuery`] or a [`FuzzyQuery`] under
/// [`RewriteMethod::ConstantScore`], the default of the first three (Issue
/// #2042). Its scorer scores every match its boost, which is its bound in
/// every window, and the executor scores it through
/// `Scorer::score`, as the Boolean's scorer does. Its matcher holds the
/// documents of every matching term, gathered when it is built, and skips
/// among them by binary search.
///
/// A query under a scoring rewrite is not one: it scores as a Boolean query
/// of its terms, into which it is rewritten before the search or, on a
/// segment's reader, when its scorer is built.
///
/// [`RewriteMethod::ConstantScore`]: crate::lexical::query::multi_term::RewriteMethod::ConstantScore
fn is_constant_multi_term(any: &dyn std::any::Any) -> bool {
    fn constant<Q: MultiTermQuery + 'static>(any: &dyn std::any::Any) -> Option<bool> {
        any.downcast_ref::<Q>()
            .map(|query| MultiTermQuery::rewrite_method(query).is_constant_score())
    }
    constant::<PrefixQuery>(any)
        .or_else(|| constant::<WildcardQuery>(any))
        .or_else(|| constant::<RegexpQuery>(any))
        .or_else(|| constant::<FuzzyQuery>(any))
        .unwrap_or(false)
}

/// What [`MaxScoreExecutor`] runs of a query that [`is_maxscore_eligible`]
/// accepts: a Boolean query, or one that is the only scored clause of
/// another.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Form<'a> {
    /// The Boolean query whose `Must` and `Should` clauses give the scores.
    /// Its `MustNot` clauses exclude documents.
    scored: &'a BooleanQuery,
    /// The Boolean query around `scored`, if any, whose `MustNot` clauses
    /// exclude documents too.
    around: Option<&'a BooleanQuery>,
    /// The `Filter` clause, if any, that every document must match.
    filter: Option<&'a dyn Query>,
    /// The boost of the sum of the clauses' scores.
    boost: f32,
}

/// The Boolean query that is the only `Must` clause of `outer`, which has no
/// `Should` clause and no `minimum_should_match`.
fn only_scored_boolean(outer: &BooleanQuery) -> Option<&BooleanQuery> {
    if outer.minimum_should_match() > 0 {
        return None;
    }
    let mut scored = outer
        .clauses()
        .iter()
        .filter(|clause| matches!(clause.occur, Occur::Must | Occur::Should));
    let only = scored.next()?;
    if only.occur != Occur::Must || scored.next().is_some() {
        return None;
    }
    only.query.as_any().downcast_ref::<BooleanQuery>()
}

/// What [`MaxScoreExecutor`] runs of `query`, when it does: no `Filter`
/// clause, `Must` and `Should` clauses that are each a leaf of
/// [`is_maxscore_leaf`], and a boost that is not negative (or NaN), under
/// which the clauses' bounds bound the query's scores. Either two or more
/// `Should` clauses alone, with any `minimum_should_match`, which Lucene runs
/// on its `MaxScoreBulkScorer` or, above 1, on its `WANDScorer` (Issue
/// #2036), or one `Must` clause with one or more `Should` clauses and no
/// `minimum_should_match` (Issue #2034), which Lucene runs on its
/// `ReqOptSumScorer`. A `minimum_should_match` of 1 makes a `Should`-only
/// query the disjunction it is without one.
///
/// Either may have `MustNot` clauses, of any kind, since the executor only
/// asks them about documents (Issue #2127). With one, a lone `Should` or
/// `Must` clause runs on the executor too when it is a [`TermQuery`], whose
/// blocks the executor skips by their bounds before it reads them. Another
/// lone leaf has no bound by block to gain from, and is left to the
/// Boolean's scorer, which ran a prefix with an exclusion faster over many
/// small segments.
///
/// Two or more `Should` clauses alone, of which a document must match one, may
/// also stand beside one `Filter` clause, and be the only scored clause of
/// another Boolean query, as in `+(a b) #f`, which `Engine::search` makes of a
/// disjunction with a filter query, or `+(a b) -c` (Issue #2131). They are read
/// where they are, as the clauses of one Boolean. Only one of the two Booleans
/// may have a boost then, since two factors round otherwise than their product.
/// Beside a filter, a `Must` clause and a `minimum_should_match` above 1 stay
/// with the Boolean's scorer: it leads with the cheapest of the clauses and the
/// filter, and many such searches took longer on the executor. So does a phrase
/// where the filter leaves at most half of the documents of the index or of a
/// segment ([`MaxScoreExecutor::new`]).
///
/// The others run on the Boolean's scorer, which scores every match: a
/// conjunction alone, which Lucene runs on its
/// `BlockMaxConjunctionBulkScorer`, and a `Must` clause with `Should`
/// clauses under a `minimum_should_match`, whose `Should` clauses Lucene
/// requires as a `WANDScorer`. The executor takes two or more `Must`
/// clauses too, but the Boolean's scorer runs such a query faster on MS
/// MARCO passages: it matches the `Must` clauses' conjunction before it
/// scores, where the executor scores every document of the lead.
///
/// A leaf without a block-max table, such as a `SynonymQuery` (#1257), a
/// `PhraseQuery`, a `GraphPhraseQuery` (#1936) or a multi-term query that
/// scores by a constant (Issue #2042), still qualifies: its bound is its
/// `max_score()` over every window.
pub(crate) fn is_maxscore_eligible(query: &dyn Query) -> Option<Form<'_>> {
    let outer = query.as_any().downcast_ref::<BooleanQuery>()?;
    let inner = only_scored_boolean(outer);
    let scored = inner.unwrap_or(outer);
    let mut filters = outer
        .clauses()
        .iter()
        .filter(|clause| clause.occur == Occur::Filter);
    let filter = filters.next().map(|clause| clause.query.as_ref());
    if filters.next().is_some() {
        return None;
    }
    let boost = match inner {
        None => outer.boost(),
        Some(inner) if inner.boost() == 1.0 => outer.boost(),
        Some(inner) if outer.boost() == 1.0 => inner.boost(),
        Some(_) => return None,
    };
    // A negative boost turns the clauses' bounds into floors, and a NaN one
    // compares with nothing.
    let boost_is_not_negative = boost >= 0.0;
    if !boost_is_not_negative {
        return None;
    }
    let (mut musts, mut shoulds) = (0, 0);
    let (mut terms, mut excludes) = (true, false);
    for clause in scored.clauses() {
        match clause.occur {
            Occur::Must => musts += 1,
            Occur::Should => shoulds += 1,
            Occur::MustNot => {
                excludes = true;
                continue;
            }
            Occur::Filter if inner.is_some() => return None,
            Occur::Filter => continue,
        }
        if !is_maxscore_leaf(clause.query.as_ref()) {
            return None;
        }
        terms &= clause.query.as_any().is::<TermQuery>();
    }
    let several = musts + shoulds >= 2;
    let minimum = scored.minimum_should_match();
    let takes = if filter.is_some() {
        // Beside a filter, `Should` clauses alone are optional unless they
        // have a Boolean query of their own.
        musts == 0 && several && (minimum == 1 || (minimum == 0 && inner.is_some()))
    } else if inner.is_some() {
        musts == 0 && several
    } else {
        match musts {
            0 => several || (shoulds == 1 && terms && excludes),
            1 => (several || (terms && excludes)) && minimum == 0,
            _ => false,
        }
    };
    takes.then_some(Form {
        scored,
        around: inner.map(|_| outer),
        filter,
        boost,
    })
}

/// The documents that a search with a filter visits one by one before it is
/// cheaper to look for the top k in block-max windows, as a multiple of the
/// square root of the documents it counts or keeps times the segment's
/// ([`walks_the_filter`]). Of 7,236 searches of MS MARCO queries over filters of
/// 0.01% to 70% of the documents, in segments of 10,000 to 8.8 million, 8 took
/// the fewest instructions, 1.6% more than the better way for each search.
const WALKED: f64 = 8.0;

/// Whether to visit the `left` documents that a filter leaves of a segment's
/// `docs`, instead of looking for the `top_k` in windows and asking the filter
/// about what would enter it (Issue #2131).
///
/// The first takes time by `left`. The second reads about as many documents as
/// it takes to find the top k among those left, `docs * k / left`, so the two
/// are even where `left` squared is a multiple of `docs * k`. A search that
/// counts its matches up to `counted` prunes nothing before then, which costs
/// it as an eighth of that many hits would. One that counts them all, or keeps
/// them all, never prunes: it reads the clauses to the end, unless the filter
/// leaves less than half.
fn walks_the_filter(left: u64, docs: u64, top_k: Option<usize>, counted: Option<u64>) -> bool {
    let k = top_k.map_or(f64::INFINITY, |k| k as f64);
    let counted = counted.map_or(0.0, |counted| match counted {
        u64::MAX => f64::INFINITY,
        counted => counted as f64 / 8.0,
    });
    let (left, docs) = (left as f64, docs as f64);
    left <= docs / 2.0 && left <= WALKED * (k.max(counted) * docs).sqrt()
}

/// A clause of the query, with the document its matcher is on and its
/// bound in the current outer window.
struct Clause {
    /// The clause's scorer. One without a block-max table bounds every
    /// window with its `max_score()` (#1283), and has no block boundary.
    scorer: LeafScorer,
    /// The clause's matcher, on confirmed matches only.
    matcher: LeafMatcher,
    /// The document the matcher is on, `u64::MAX` once it ran out.
    doc: u64,
    /// The matcher's cost, at least 1.
    cost: f64,
    /// The clause's bound in the current outer window.
    bound: f32,
    /// Whether the clause is a `Must` clause, which every document collected
    /// matches.
    must: bool,
}

impl Clause {
    fn read_doc(&mut self) {
        self.doc = if self.matcher.is_exhausted() {
            u64::MAX
        } else {
            self.matcher.doc_id()
        };
    }

    fn advance(&mut self, target: u64) -> Result<()> {
        self.matcher.skip_to(target)?;
        self.read_doc();
        Ok(())
    }
}

/// The block-max MaxScore executor of a top-level disjunction, alone or
/// with `Must` clauses (Issues #2024 and #2034), and `MustNot` ones (Issue
/// #2127). See the [module documentation](self).
pub(crate) struct MaxScoreExecutor {
    /// The `Must` and `Should` clauses that match something; none when no
    /// document can match.
    clauses: Vec<Clause>,
    /// The Boolean query's boost, which multiplies the sum of the clauses'
    /// scores, as [`BooleanScorer`] multiplies it.
    ///
    /// [`BooleanScorer`]: crate::lexical::query::scorer::BooleanScorer
    boost: f32,
    /// The `Should` clauses a document must match (Issue #2036); 0 or 1
    /// counts none.
    minimum: usize,
    /// The matchers of the `MustNot` clauses that match something.
    excluded: Vec<Box<dyn Matcher>>,
    /// The documents of the `Filter` clause, if there is one. In a box, since
    /// most searches have none, and run an executor for each segment.
    filter: Option<Box<Filter>>,
}

/// The documents that a `Filter` clause leaves (Issue #2131).
struct Filter {
    /// Its cached documents, which the clauses' matchers were moved to.
    docs: FilterDocsMatcher,
    /// How many documents the segment has.
    of: u64,
}

/// The clauses of a search beside a filter that match something, and what the
/// filter leaves: neither when no document can match both.
type Beside = (Vec<Clause>, Option<Box<Filter>>);

impl MaxScoreExecutor {
    /// Build the executor of what [`is_maxscore_eligible`] gives: a matcher
    /// for each `Must` and `Should` clause, then, when a document can match
    /// them, a scorer for each one that matches something, and the matchers of
    /// the `MustNot` clauses.
    ///
    /// Returns `None` when the set of the `Filter` clause is not cached: the
    /// Boolean's matcher then computes it, or matches the clause itself, when
    /// a document can match the others. Also `None` for a phrase beside a
    /// filter that leaves at most half of the documents of the index or of the
    /// segment.
    ///
    /// # Errors
    ///
    /// Returns a clause's error in making its scorer or matcher.
    pub fn new(form: Form<'_>, reader: &dyn LexicalIndexReader) -> Result<Option<Self>> {
        let (clauses, filter) = match form.filter {
            None => (Self::matching_clauses(form.scored, reader)?, None),
            Some(query) => match Self::clauses_beside(query, form.scored, reader)? {
                Some(found) => found,
                None => return Ok(None),
            },
        };
        let minimum = form.scored.minimum_should_match();
        let mut excluded = Vec::new();
        if !clauses.is_empty() {
            let left = filter.as_ref().map_or(u64::MAX, |f| f.docs.cost());
            for boolean_query in [Some(form.scored), form.around].into_iter().flatten() {
                let mut clauses_of = boolean_query.clauses().iter();
                if clauses_of.any(|clause| clause.occur == Occur::MustNot) {
                    let lead = most_matches(&clauses, minimum).min(left);
                    excluded.append(&mut boolean_query.excluded_matchers(reader, lead)?);
                }
            }
        }
        Ok(Some(Self {
            clauses,
            boost: form.boost,
            minimum,
            excluded,
            filter,
        }))
    }

    /// The `Must` and `Should` clauses that match something in `reader`, in
    /// the query's order, or none when no document can match the query.
    ///
    /// A `Should` clause that matches nothing adds nothing to any score:
    /// leaving it out changes no sum, since the sums start at +0.0 and
    /// adding +0.0 to one changes none of its bits.
    fn matching_clauses(
        boolean_query: &BooleanQuery,
        reader: &dyn LexicalIndexReader,
    ) -> Result<Vec<Clause>> {
        let mut found: Vec<(&BooleanClause, LeafMatcher)> =
            Vec::with_capacity(boolean_query.clauses().len());
        for clause in boolean_query.clauses() {
            if !matches!(clause.occur, Occur::Must | Occur::Should) {
                continue;
            }
            let matcher = LeafMatcher::from_box(clause.query.matcher(reader)?);
            if !matcher.is_exhausted() {
                found.push((clause, matcher));
            } else if clause.occur == Occur::Must {
                return Ok(Vec::new());
            }
        }
        // Fewer clauses left than a document must match: none matches.
        if found.len() < boolean_query.minimum_should_match() {
            return Ok(Vec::new());
        }
        found
            .into_iter()
            .map(|(clause, matcher)| {
                let scorer = LeafScorer::from_box(clause.query.scorer(reader)?);
                Ok(Clause::new(scorer, matcher, clause.occur == Occur::Must))
            })
            .collect()
    }

    /// The cached documents of `filter` in `reader`, and the `Should` clauses
    /// of `boolean_query` that match something there, in the query's order, all
    /// moved to the first document that the filter holds and a clause matches.
    /// Neither when there is none, and `None` when the set is not cached, or a
    /// clause is a phrase and the filter leaves at most half of the documents
    /// of the index or of the segment.
    ///
    /// The scorers are made once there is such a document: over many small
    /// segments, a filter that leaves few documents most often shares none
    /// with the clauses, and the scorers would cost more than the search.
    #[inline(never)]
    fn clauses_beside(
        filter: &dyn Query,
        boolean_query: &BooleanQuery,
        reader: &dyn LexicalIndexReader,
    ) -> Result<Option<Beside>> {
        // The Boolean's matcher checks a phrase's positions only in the
        // documents that the filter leaves. The phrase's own, moved from match
        // to match, checks them in the others too: no more than as many when
        // the filter leaves over half, of the index, as the first segment to
        // ask finds for all, and of this segment.
        let phrase = boolean_query
            .clauses()
            .iter()
            .any(|clause| clause.occur == Occur::Should && is_phrase(clause.query.as_any()));
        let on_miss = if phrase {
            OnMiss::LeaveFew
        } else {
            OnMiss::Leave
        };
        let Some(docs) = cached_filter_docs(filter, reader, on_miss)? else {
            return Ok(None);
        };
        // Without a document in the segment, no clause's term is looked up.
        if docs.cost() == 0 {
            return Ok(Some((Vec::new(), None)));
        }
        let of = docs.of();
        if phrase && docs.cost() <= of / 2 {
            return Ok(None);
        }
        let mut docs = docs.into_matcher();
        let mut found: Vec<(&BooleanClause, LeafMatcher)> =
            Vec::with_capacity(boolean_query.clauses().len());
        for clause in boolean_query.clauses() {
            if clause.occur == Occur::Should {
                let matcher = LeafMatcher::from_box(clause.query.matcher(reader)?);
                if !matcher.is_exhausted() {
                    found.push((clause, matcher));
                }
            }
        }
        loop {
            let doc = docs.doc_id();
            let mut next = u64::MAX;
            for (_, matcher) in &mut found {
                if !matcher.is_exhausted() && matcher.doc_id() < doc {
                    matcher.skip_to(doc)?;
                }
                if !matcher.is_exhausted() {
                    next = next.min(matcher.doc_id());
                }
            }
            if next == doc && doc != u64::MAX {
                break;
            }
            if next == u64::MAX || !docs.skip_to(next)? {
                return Ok(Some((Vec::new(), None)));
            }
        }
        let clauses: Result<Vec<Clause>> = found
            .into_iter()
            .map(|(clause, matcher)| {
                let scorer = LeafScorer::from_box(clause.query.scorer(reader)?);
                Ok(Clause::new(scorer, matcher, false))
            })
            .collect();
        Ok(Some((clauses?, Some(Box::new(Filter { docs, of })))))
    }

    /// Collect the query's competitive documents into `collector`, and
    /// return it once no document is left that can enter its top k, or once
    /// it needs no more.
    ///
    /// `deadline` (Issue #600) is checked about every [`CHECK_INTERVAL`]
    /// postings read, and the `MustNot` clauses are asked at most once about
    /// a document read. A search that allows partial results keeps what it
    /// collected when the deadline passes (Issue #1980).
    ///
    /// # Errors
    ///
    /// Returns a clause's error in moving its matcher or scoring a document
    /// (Issue #1918), a `MustNot` clause's in asking its matcher about one,
    /// and the deadline's, unless the search keeps partial results.
    pub fn run<C: Collector>(self, mut collector: C, deadline: Option<&Interrupt>) -> Result<C> {
        if self.clauses.is_empty() {
            return Ok(collector);
        }
        if self.filter.is_some() {
            return self.run_beside(collector, deadline);
        }
        let excluded = Exclusion::new(self.excluded, EveryDoc);
        let mut search = MaxScore::new(self.clauses, self.boost, self.minimum, excluded);
        // The counting runs in its own instance of the loops, so that a
        // disjunction that counts nothing runs the code it ran before. That
        // instance is called out of line, so that it does not change how
        // the other is inlined.
        if self.minimum > 1 {
            search.run_counting(&mut collector, deadline)?;
        } else {
            search.run::<C, false>(&mut collector, deadline)?;
        }
        // The scratch goes back for the next search on this thread only
        // after a search that ended between windows, as each does unless an
        // error stopped it, so that it is all zeros.
        SCRATCH.set(Some(search.scratch));
        Ok(collector)
    }

    /// [`Self::run`] beside a filter (Issue #2131), by the way that
    /// [`walks_the_filter`] chooses. Out of line, as the counting is, so that
    /// a search without a filter runs the code it ran before.
    #[inline(never)]
    fn run_beside<C: Collector>(self, mut collector: C, deadline: Option<&Interrupt>) -> Result<C> {
        let Some(filter) = self.filter else {
            return Ok(collector);
        };
        let Filter { docs, of } = *filter;
        debug_assert!(self.minimum <= 1, "a filter beside a counted disjunction");
        let walks = walks_the_filter(
            docs.cost(),
            of,
            collector.requested_top_k(),
            collector.total_hits_threshold(),
        );
        #[cfg(test)]
        WALKS.with_borrow_mut(|ran| ran.push(walks));
        if walks {
            let walk = Walk {
                clauses: self.clauses,
                boost: self.boost,
                excluded: self.excluded,
                filter: docs,
            };
            walk.run(&mut collector, deadline)?;
        } else {
            let excluded = Exclusion::new(self.excluded, docs);
            let mut search = MaxScore::new(self.clauses, self.boost, self.minimum, excluded);
            search.run::<C, false>(&mut collector, deadline)?;
            SCRATCH.set(Some(search.scratch));
        }
        Ok(collector)
    }
}

/// A search that visits the documents of a filter one by one and gives each
/// the scores of its clauses (Issue #2131), for a filter that leaves few: the
/// Boolean's own matcher does the same, with a call through a vtable for each
/// step and each clause.
struct Walk {
    /// The `Should` clauses, of which a document must match one.
    clauses: Vec<Clause>,
    /// The boost of the sum of the clauses' scores.
    boost: f32,
    /// The matchers of the `MustNot` clauses.
    excluded: Vec<Box<dyn Matcher>>,
    /// The filter's documents.
    filter: FilterDocsMatcher,
}

impl Walk {
    /// Collect the documents that score more than the collector's floor, until
    /// none can any more. The deadline is checked as
    /// [`MaxScore::interrupted`] does, by the documents visited.
    ///
    /// # Errors
    ///
    /// Returns a clause's error in moving its matcher or scoring a document,
    /// and the deadline's, unless the search keeps partial results.
    fn run<C: Collector>(mut self, collector: &mut C, deadline: Option<&Interrupt>) -> Result<()> {
        let mut visited = 0u64;
        loop {
            // The filter's next document that a clause may match.
            let next = self.clauses.iter().map(|c| c.doc).min();
            let next = next.unwrap_or(u64::MAX).max(self.filter.doc_id());
            if next == u64::MAX || !self.filter.skip_to(next)? {
                return Ok(());
            }
            let doc = self.filter.doc_id();
            if let Some(deadline) = deadline
                && visited.is_multiple_of(CHECK_INTERVAL)
                && let Err(err) = deadline.check_at(Site::Scan)
            {
                return deadline.keep_at_cut(err);
            }
            // Now and then, whether a document from here on can still enter the
            // top k. The blocks are not asked one by one: a filter that leaves
            // few documents has less than a few in most of them.
            if visited.is_multiple_of(BATCH as u64) {
                let floor = collector.min_competitive();
                if floor != f32::NEG_INFINITY
                    && highest_from(&self.clauses, doc, self.boost) <= floor
                {
                    return Ok(());
                }
            }
            visited += 1;
            // The sum of `BooleanScorer::score`: see [`MaxScore::finish`].
            let (mut sum, mut matches) = (0.0_f32, false);
            for clause in &mut self.clauses {
                if clause.doc < doc {
                    clause.advance(doc)?;
                }
                if clause.doc == doc {
                    let tf = clause.matcher.score_input()?;
                    sum += clause.scorer.score(doc, tf, None)?;
                    matches = true;
                }
            }
            if matches {
                let score = sum * self.boost;
                let floor = collector.min_competitive();
                if (floor == f32::NEG_INFINITY || score > floor)
                    && !any_matches(&mut self.excluded, doc)?
                {
                    collector.collect(doc, score)?;
                    if !collector.needs_more() {
                        return Ok(());
                    }
                }
            }
            self.filter.next()?;
        }
    }
}

#[cfg(test)]
thread_local! {
    /// The searches beside a filter that ran on this thread, in order: whether
    /// each visited the filter's documents, or looked for the top k in windows.
    pub(crate) static WALKS: std::cell::RefCell<Vec<bool>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

impl Clause {
    fn new(scorer: LeafScorer, matcher: LeafMatcher, must: bool) -> Self {
        let cost = matcher.cost().max(1) as f64;
        let mut clause = Clause {
            scorer,
            matcher,
            doc: 0,
            cost,
            bound: 0.0,
            must,
        };
        clause.read_doc();
        clause
    }
}

/// The most documents `clauses` can match together, by their costs, which a
/// `MustNot` clause is asked about at most: the cheapest `Must` clause's, or,
/// with `Should` clauses alone, of which a document must match `minimum`, the
/// sum of all but the `minimum - 1` costliest, as [`MinShouldMatchMatcher`]
/// counts its cost.
///
/// [`MinShouldMatchMatcher`]: crate::lexical::query::matcher::MinShouldMatchMatcher
fn most_matches(clauses: &[Clause], minimum: usize) -> u64 {
    let musts = clauses.iter().filter(|c| c.must);
    if let Some(cheapest) = musts.map(|c| c.matcher.cost()).min() {
        return cheapest;
    }
    let mut costs: Vec<u64> = clauses.iter().map(|c| c.matcher.cost()).collect();
    costs.sort_unstable();
    costs.truncate((costs.len() + 1).saturating_sub(minimum.max(1)));
    costs.iter().sum()
}

/// The documents that the `Filter` clause of a search leaves (Issue #2131). A
/// type parameter of the search, so that one without a filter does not ask.
trait Left {
    /// Whether some documents may be left out.
    const FILTERS: bool;

    /// The first document left from `target` on, `u64::MAX` when there is none.
    /// `target` is no lower than those before.
    fn next_left(&mut self, target: u64) -> Result<u64>;
}

/// What a search without a filter leaves.
struct EveryDoc;

impl Left for EveryDoc {
    const FILTERS: bool = false;

    #[inline(always)]
    fn next_left(&mut self, target: u64) -> Result<u64> {
        Ok(target)
    }
}

impl Left for FilterDocsMatcher {
    const FILTERS: bool = true;

    #[inline]
    fn next_left(&mut self, target: u64) -> Result<u64> {
        if self.doc_id() < target {
            self.skip_to(target)?;
        }
        Ok(self.doc_id())
    }
}

/// The `MustNot` clauses of a search and its filter, and what they answered so
/// far (Issues #2127 and #2131).
struct Exclusion<F> {
    /// The matchers of the clauses that match something.
    matchers: Vec<Box<dyn Matcher>>,
    /// What the filter leaves: it excludes the other documents.
    left: F,
    /// The documents they were asked about.
    asked: u64,
    /// The ones they excluded.
    excluded: u64,
}

impl<F: Left> Exclusion<F> {
    fn new(matchers: Vec<Box<dyn Matcher>>, left: F) -> Self {
        Exclusion {
            matchers,
            left,
            asked: 0,
            excluded: 0,
        }
    }

    /// Whether there is a clause to ask.
    #[inline]
    fn asks(&self) -> bool {
        F::FILTERS || !self.matchers.is_empty()
    }

    /// Whether more than half of the documents asked about were excluded, so
    /// that asking about the next ones before their non-essential clauses are
    /// read saves more than it costs.
    #[inline]
    fn excluded_most(&self) -> bool {
        self.excluded * 2 > self.asked
    }

    /// Whether a clause matches `doc`, or the filter does not, which is after
    /// the documents asked about before.
    #[inline]
    fn excludes(&mut self, doc: u64) -> Result<bool> {
        let excluded = self.left.next_left(doc)? != doc || any_matches(&mut self.matchers, doc)?;
        self.asked += 1;
        self.excluded += u64::from(excluded);
        Ok(excluded)
    }
}

/// A batch of postings read from one clause, and their scores.
struct Batch {
    docs: [u64; BATCH],
    tfs: [f32; BATCH],
    lengths: [f32; BATCH],
    scores: [f32; BATCH],
}

/// The buffers of a search, kept between the searches of a thread: a
/// fanned-out search runs one per segment, and an inner window's buffers
/// would cost more to clear than its search takes on a small segment.
///
/// Between two windows, `totals`, `bits` and `parts` are all zeros: a window
/// sets only the slots of the documents it finds, and takes each one back
/// as it hands its document on.
struct Scratch {
    batch: Box<Batch>,
    /// The sum of the essential scores of each document of the inner window,
    /// by its offset from the window's start, for the pruning.
    totals: Vec<f64>,
    /// The documents of the inner window, a bit by offset.
    bits: Vec<u64>,
    /// Each essential clause's score of each document of the inner window,
    /// at `offset * clauses + clause`; zero where the clause does not match.
    parts: Vec<f32>,
    /// The essential clauses each document of the inner window matches, by
    /// its offset, kept only under a `minimum_should_match` above 1.
    counts: Vec<u32>,
    /// The documents found in an inner window, ascending.
    found: Vec<u64>,
    /// Their sums for the pruning.
    found_totals: Vec<f64>,
    /// The clauses each one matches so far, kept only under a
    /// `minimum_should_match` above 1.
    found_counts: Vec<u32>,
    /// Where each one's row of scores starts in [`Self::found_parts`], or
    /// [`LONE`] for a document that only the clause read alone scored so
    /// far: its score is then its total, a single `f32` held exactly in
    /// `f64`.
    found_rows: Vec<usize>,
    /// Rows of scores by clause, as many as there are clauses each: a
    /// document's row is made when a second clause scores it, so that a
    /// clause read alone, the most common read once the top k is full,
    /// makes none, and moving a document moves the row's number only.
    found_parts: Vec<f32>,
}

/// The row of a document that has none (see [`Scratch::found_rows`]).
const LONE: usize = usize::MAX;

impl Scratch {
    fn new() -> Self {
        Scratch {
            batch: Box::new(Batch {
                docs: [0; BATCH],
                tfs: [0.0; BATCH],
                lengths: [0.0; BATCH],
                scores: [0.0; BATCH],
            }),
            totals: Vec::new(),
            bits: Vec::new(),
            parts: Vec::new(),
            counts: Vec::new(),
            found: Vec::new(),
            found_totals: Vec::new(),
            found_counts: Vec::new(),
            found_rows: Vec::new(),
            found_parts: Vec::new(),
        }
    }

    /// Make room for an inner window of `window` documents over `clauses`
    /// clauses, adding zeros.
    fn reserve(&mut self, window: usize, clauses: usize) {
        if self.totals.len() < window {
            self.totals.resize(window, 0.0);
            self.counts.resize(window, 0);
            self.bits.resize(window / 64, 0);
        }
        if self.parts.len() < window * clauses {
            self.parts.resize(window * clauses, 0.0);
        }
    }
}

/// The scratch of the thread's last search, all zeros where it must be.
/// Larger ones are dropped, so that a thread does not keep one for a query
/// of a thousand clauses.
const KEPT_SCRATCH_SCORES: usize = 1 << 17;

thread_local! {
    static SCRATCH: Cell<Option<Scratch>> = const { Cell::new(None) };
}

/// The highest score a document can get from clauses whose bounds sum
/// to `sum`, `terms` of those bounds above 0 (Issue #2047): no `f32`
/// sum of scores within the bounds, in any order, times the boost, can
/// exceed it, so a document cannot pass a floor at or above it.
///
/// Every score is at least 0 (a search checks that boosts are, and
/// BM25's IDF is positive), so a clause bounded by 0 adds `+0.0`, which
/// changes no bit of a sum. Rounding is monotone, so a sum of scores is
/// at most the same sum of their bounds:
///
/// - Up to two values, one addition rounds them the same in either
///   order: the bounds' sum rounded to `f32`. Their `f64` sum rounds to
///   the same `f32`: when it is not exact, the exponents differ by more
///   than 29 and the smaller value is below a 64th of the larger's
///   `f32` unit in the last place.
/// - From three on, each addition of non-negative values rounds up by
///   at most a relative `2^-24` (one whose result is subnormal is
///   exact), so the sum times `margin`, at least [`margin_for`] the
///   number of values, rounded to the nearest `f32`, is at least the
///   largest `f32` at or below that product, and so at least any `f32`
///   sum.
///
/// The boost multiplies the result in `f32`, as it multiplies a score.
/// Lucene's `MaxScoreBulkScorer` rounds the bound of its partition to a
/// `float` too, with no margin up to two values.
#[inline]
fn ceiling(sum: f64, terms: usize, margin: f64, boost: f32) -> f32 {
    let total = if terms <= 2 {
        sum as f32
    } else {
        (sum * margin) as f32
    };
    total * boost
}

/// The highest score of a document whose clauses' scores are at most
/// `bounds`, given in the clauses' order (Issue #2131). A score is the `f32`
/// sum of the clauses' scores in that order, times the boost, and rounding is
/// monotone, so the bounds summed the same way need no margin, however many
/// they are. A search of three or more clauses that each score a constant ends
/// by it once the top k hold documents that match them all, where [`ceiling`]
/// stays above the floor they set.
#[inline]
fn highest_score(bounds: impl Iterator<Item = f32>, boost: f32) -> f32 {
    bounds.fold(0.0_f32, |sum, bound| sum + bound) * boost
}

/// [`highest_score`] of the documents from `min` on.
fn highest_from(clauses: &[Clause], min: u64, boost: f32) -> f32 {
    let left = clauses.iter().filter(|c| c.doc != u64::MAX);
    highest_score(
        left.map(|c| c.scorer.block_max_score_at(c.doc.max(min))),
        boost,
    )
}

/// The factor that raises a sum of up to `n` scores or bounds above what
/// the same values summed in `f32` in any order, then times a boost, can
/// come to: `1 + (2n + 2) · ε`, with `ε` the `f32` epsilon, twice the
/// rounding unit. Each of the `n - 1` additions, the product with the
/// boost and a bound's own rounding are within a rounding unit of their
/// value; doubling covers them with room to spare.
fn margin_for(n: usize) -> f64 {
    1.0 + (2 * n + 2) as f64 * f64::from(f32::EPSILON)
}

/// The state of one search. `F` is what its filter leaves ([`Left`]), or
/// [`EveryDoc`].
struct MaxScore<F> {
    clauses: Vec<Clause>,
    /// The boost, which multiplies every sum of scores and of bounds.
    boost: f64,
    /// [`margin_for`] the number of clauses: it raises a sum of up to
    /// [`Self::clauses`] scores or bounds above any rounding of it.
    margin: f64,
    /// The clauses' indices: the first [`Self::split`] are non-essential,
    /// the rest essential.
    order: Vec<usize>,
    /// Room to sort [`Self::order`] in.
    scratch_order: Vec<usize>,
    /// `prefix[i]`: the bounds of the non-essential clauses `order[..=i]`,
    /// summed.
    prefix: Vec<f64>,
    /// How many clauses are non-essential.
    split: usize,
    /// The first position in `order` of the clauses a competitive document
    /// must match: with a single essential clause, the best non-essential
    /// ones, without which a document cannot pass the floor. The number of
    /// clauses when none is required.
    required: usize,
    /// The floor at which another partition has more non-essential clauses.
    next_floor: f64,
    /// The documents an inner window spans.
    window: usize,
    /// The clause the candidates without a row were read from.
    lone: usize,
    /// The `Must` clauses.
    musts: Vec<usize>,
    /// The `Must` clause of the lowest cost, when there is one: the only
    /// essential clause, whose documents are the candidates.
    lead: Option<usize>,
    /// The `Should` clauses a document must match: above 1, any
    /// `minimum - 1` clauses may be non-essential, since a document that
    /// only they match cannot match enough (Issue #2036), as Lucene's
    /// `WANDScorer` puts clauses in its tail.
    minimum: usize,
    /// The `MustNot` clauses, which no document collected matches, and what
    /// the filter leaves.
    exclusion: Exclusion<F>,
    /// The postings read, for the deadline.
    read: u64,
    /// The count of postings read at which to check the deadline next.
    next_check: u64,
    scratch: Scratch,
}

impl<F: Left> MaxScore<F> {
    /// [`Self::run`] with the clauses a document matches counted (Issue
    /// #2036), out of line: inlined, it would change how the instance that
    /// counts nothing is inlined, which then runs slower.
    #[inline(never)]
    fn run_counting<C: Collector>(
        &mut self,
        collector: &mut C,
        deadline: Option<&Interrupt>,
    ) -> Result<()> {
        self.run::<C, true>(collector, deadline)
    }

    fn new(clauses: Vec<Clause>, boost: f32, minimum: usize, exclusion: Exclusion<F>) -> Self {
        let n = clauses.len();
        let window = (WINDOW_SCORES / n).clamp(MIN_WINDOW, MAX_WINDOW) / 64 * 64;
        let mut scratch = SCRATCH
            .take()
            .filter(|s| s.parts.len() <= KEPT_SCRATCH_SCORES)
            .unwrap_or_else(Scratch::new);
        scratch.reserve(window, n);
        let musts: Vec<usize> = (0..n).filter(|&i| clauses[i].must).collect();
        let lead = musts
            .iter()
            .copied()
            .min_by(|&a, &b| clauses[a].cost.total_cmp(&clauses[b].cost).then(a.cmp(&b)));
        MaxScore {
            margin: margin_for(n),
            boost: f64::from(boost),
            order: (0..n).collect(),
            scratch_order: Vec::with_capacity(n),
            prefix: vec![0.0; n],
            split: 0,
            required: n,
            next_floor: f64::NEG_INFINITY,
            window,
            lone: 0,
            musts,
            lead,
            minimum,
            exclusion,
            read: 0,
            next_check: 0,
            clauses,
            scratch,
        }
    }

    /// An upper bound on any `f32` score whose clause scores sum to `sum`
    /// (see [`Self::margin`]). [`Self::finish`] compares a candidate's own
    /// scores with the bounds of the clauses left through it. A sum of
    /// bounds alone goes through [`Self::ceiling`], and every clause's
    /// through [`highest_score`].
    #[inline]
    fn upper(&self, sum: f64) -> f64 {
        sum * self.margin * self.boost
    }

    /// [`ceiling`] of a sum of bounds, under the query's boost. From three
    /// bounds above 0 on, the sum is raised by [`Self::margin`], made for
    /// every clause, which covers fewer too.
    #[inline]
    fn ceiling(&self, sum: f64, terms: usize) -> f32 {
        ceiling(sum, terms, self.margin, self.boost as f32)
    }

    /// Whether the deadline passed, checked about every [`CHECK_INTERVAL`]
    /// postings read and at the first.
    ///
    /// # Errors
    ///
    /// Returns the deadline's error, unless the search keeps partial
    /// results.
    fn interrupted(&mut self, deadline: Option<&Interrupt>) -> Result<bool> {
        let Some(deadline) = deadline else {
            return Ok(false);
        };
        if self.read < self.next_check {
            return Ok(false);
        }
        self.next_check = self.read.saturating_add(CHECK_INTERVAL);
        match deadline.check_at(Site::Scan) {
            Ok(()) => Ok(false),
            Err(err) => {
                deadline.keep_at_cut(err)?;
                Ok(true)
            }
        }
    }

    /// The end of an outer window from `min` on: the first block boundary
    /// of the essential clauses, but at least `min_size` documents on when
    /// there are several of them. `u64::MAX` when none has a boundary.
    fn window_end(&self, min: u64, min_size: u64) -> u64 {
        let lead = self.split.min(self.order.len() - 1);
        let mut end = u64::MAX;
        for &i in &self.order[lead..] {
            let c = &self.clauses[i];
            if c.doc != u64::MAX
                && let Some(boundary) = c.scorer.next_block_boundary(c.doc.max(min))
            {
                end = end.min(boundary);
            }
        }
        if self.order.len() - lead > 1 {
            end = end.max(min.saturating_add(min_size));
        }
        end
    }

    /// Bound each clause over the documents `min..end` it can still match.
    fn read_bounds(&mut self, min: u64, end: u64) {
        for c in &mut self.clauses {
            c.bound = if c.doc >= end {
                0.0
            } else {
                c.scorer.max_score_between(c.doc.max(min), end)
            };
        }
    }

    /// [`highest_score`] of the bounds read last.
    fn highest_in_window(&self) -> f32 {
        highest_score(self.clauses.iter().map(|c| c.bound), self.boost as f32)
    }

    /// Split the clauses into non-essential and essential ones by their
    /// bounds and the floor, and with `COUNT`, under a
    /// `minimum_should_match` above 1, by their number too: up to
    /// `minimum - 1` clauses are non-essential whatever their bounds.
    /// Returns whether a document of the window can pass the floor: whether
    /// a clause is essential.
    fn partition<const COUNT: bool>(&mut self, floor: f64) -> bool {
        if let Some(lead) = self.lead {
            return self.partition_required(lead, floor);
        }
        let n = self.clauses.len();
        self.scratch_order.clear();
        self.scratch_order.extend_from_slice(&self.order);
        let clauses = &self.clauses;
        // The clauses whose bound costs the least to rule out first, as in
        // Lucene; ties by the clauses' order, so that the partition does not
        // depend on the sort.
        self.scratch_order.sort_unstable_by(|&a, &b| {
            let key = |i: usize| f64::from(clauses[i].bound) / clauses[i].cost;
            key(a).total_cmp(&key(b)).then(a.cmp(&b))
        });
        self.split = 0;
        self.next_floor = f64::INFINITY;
        let mut sum = 0.0;
        // The non-essential clauses' bounds above 0.
        let mut terms = 0;
        let mut last = n;
        for at in 0..n {
            let i = self.scratch_order[at];
            let bound = self.clauses[i].bound;
            let with = sum + f64::from(bound);
            let with_terms = terms + usize::from(bound > 0.0);
            let ceiling = f64::from(self.ceiling(with, with_terms));
            if ceiling <= floor || (COUNT && self.split + 1 < self.minimum) {
                sum = with;
                terms = with_terms;
                self.order[self.split] = i;
                self.prefix[self.split] = with;
                self.split += 1;
            } else {
                last -= 1;
                self.order[last] = i;
                self.next_floor = self.next_floor.min(ceiling);
            }
        }
        self.required = n;
        // At most the ceiling of all the clauses, which had they all been
        // non-essential is not above the floor.
        let highest = f64::from(self.highest_in_window());
        if highest <= floor {
            return false;
        }
        self.next_floor = self.next_floor.min(highest);
        if self.split == n - 1 {
            // A document matches the one essential clause. The best of the
            // others are required as long as one without them cannot pass
            // the floor.
            // A document without `order[required - 1]` matches at most the
            // `n - 1` others.
            let mut with = f64::from(self.clauses[self.order[self.split]].bound);
            let mut required = n - 1;
            while required > 0 {
                let others = if required > 1 {
                    self.prefix[required - 2]
                } else {
                    0.0
                };
                if f64::from(self.ceiling(with + others, n - 1)) > floor {
                    break;
                }
                required -= 1;
                with += f64::from(self.clauses[self.order[required]].bound);
            }
            self.required = required;
        }
        true
    }

    /// The partition of a query with `Must` clauses (Issue #2034), as
    /// Lucene's `ReqOptSumScorer` splits one: the lead is the only essential
    /// clause, so that a candidate matches it. The other `Must` clauses are
    /// non-essential and required, added first, the cheapest first, as it
    /// drops the most candidates. The `Should` clauses are non-essential,
    /// ordered by bound over cost as in [`Self::partition`], and the best of
    /// them required as long as a document cannot pass the floor without
    /// them. Returns whether a document of the window can pass the floor.
    fn partition_required(&mut self, lead: usize, floor: f64) -> bool {
        let n = self.clauses.len();
        let clauses = &self.clauses;
        self.scratch_order.clear();
        self.scratch_order
            .extend((0..n).filter(|&i| !clauses[i].must));
        let shoulds = self.scratch_order.len();
        self.scratch_order.sort_unstable_by(|&a, &b| {
            let key = |i: usize| f64::from(clauses[i].bound) / clauses[i].cost;
            key(a).total_cmp(&key(b)).then(a.cmp(&b))
        });
        // `finish` adds the non-essential clauses from the last back: the
        // cheapest `Must` clause goes last.
        self.scratch_order
            .extend(self.musts.iter().copied().filter(|&i| i != lead));
        self.scratch_order[shoulds..]
            .sort_unstable_by(|&a, &b| clauses[b].cost.total_cmp(&clauses[a].cost).then(a.cmp(&b)));
        self.scratch_order.push(lead);
        let mut sum = 0.0;
        for at in 0..n - 1 {
            let i = self.scratch_order[at];
            sum += f64::from(self.clauses[i].bound);
            self.order[at] = i;
            self.prefix[at] = sum;
        }
        self.order[n - 1] = lead;
        self.split = n - 1;
        self.required = shoulds;
        let highest = f64::from(self.highest_in_window());
        self.next_floor = highest;
        if highest <= floor {
            return false;
        }
        let lead_bound = f64::from(self.clauses[lead].bound);
        // The `Must` clauses' bounds, then the best `Should` clauses' as
        // long as a document cannot pass the floor without them.
        let mut with = lead_bound;
        for &i in &self.order[shoulds..n - 1] {
            with += f64::from(self.clauses[i].bound);
        }
        let mut required = shoulds;
        while required > 0 {
            let others = if required > 1 {
                self.prefix[required - 2]
            } else {
                0.0
            };
            // A document without `order[required - 1]` matches at most the
            // `n - 1` others.
            let ceiling = f64::from(self.ceiling(with + others, n - 1));
            if ceiling > floor {
                // The floor at which the next one is required too.
                self.next_floor = self.next_floor.min(ceiling);
                break;
            }
            required -= 1;
            with += f64::from(self.clauses[self.order[required]].bound);
        }
        self.required = required;
        true
    }

    /// The first document from `min` on that every `Must` clause can still
    /// match, `u64::MAX` once one ran out: a clause's matcher is moved only
    /// past documents the search is done with, so a `Must` clause matches
    /// none before the one its matcher is on. `min` when there is no `Must`
    /// clause.
    fn past_musts(&self, min: u64) -> u64 {
        self.musts
            .iter()
            .map(|&i| self.clauses[i].doc)
            .fold(min, u64::max)
    }

    /// Make every clause essential: the collector has no floor.
    fn all_essential(&mut self) {
        self.split = 0;
        self.required = self.clauses.len();
        self.next_floor = f64::NEG_INFINITY;
    }

    /// Without a floor, under a `minimum_should_match` above 1: the
    /// `minimum - 1` clauses of the highest cost are non-essential, so that
    /// the `n - minimum + 1` cheapest are read, as Lucene's cost of such a
    /// disjunction counts them. Their bounds over the rest of the documents
    /// must be read first: a floor may appear within a window.
    fn count_partition(&mut self) {
        let n = self.clauses.len();
        let clauses = &self.clauses;
        self.scratch_order.clear();
        self.scratch_order.extend(0..n);
        self.scratch_order
            .sort_unstable_by(|&a, &b| clauses[b].cost.total_cmp(&clauses[a].cost).then(a.cmp(&b)));
        let split = self.minimum - 1;
        let mut sum = 0.0;
        for at in 0..n {
            let i = self.scratch_order[at];
            self.order[at] = i;
            if at < split {
                sum += f64::from(self.clauses[i].bound);
                self.prefix[at] = sum;
            }
        }
        self.split = split;
        self.required = n;
        self.next_floor = f64::NEG_INFINITY;
    }

    /// Read `clause`'s postings before `upto`, at most a batch of them, and
    /// score them into the batch. Returns how many.
    fn fill(&mut self, clause: usize, upto: u64) -> Result<usize> {
        let batch = &mut *self.scratch.batch;
        let c = &mut self.clauses[clause];
        let (n, _) = c
            .matcher
            .fill_until(upto, &mut batch.docs, &mut batch.tfs)?;
        c.read_doc();
        if n > 0 {
            c.scorer.score_batch(
                &batch.docs[..n],
                &batch.tfs[..n],
                &mut batch.lengths,
                &mut batch.scores,
            )?;
        }
        self.read += n as u64;
        Ok(n)
    }

    /// Read the essential clause `clause` alone up to `upto`, its documents
    /// the candidates: no other essential clause has a document before it.
    fn read_alone<const COUNT: bool>(&mut self, clause: usize, upto: u64) -> Result<()> {
        let n = self.fill(clause, upto)?;
        self.lone = clause;
        let s = &mut self.scratch;
        s.found.extend_from_slice(&s.batch.docs[..n]);
        s.found_totals
            .extend(s.batch.scores[..n].iter().map(|&score| f64::from(score)));
        s.found_rows.resize(s.found_rows.len() + n, LONE);
        if COUNT {
            s.found_counts.resize(s.found_counts.len() + n, 1);
        }
        Ok(())
    }

    /// Read the essential clauses' postings from `top` up to `to` into the
    /// inner window, and hand its documents on as candidates, ascending.
    fn read_window<const COUNT: bool>(&mut self, top: u64, to: u64) -> Result<()> {
        let n_clauses = self.clauses.len();
        debug_assert!(to - top <= self.window as u64, "a window too long");
        for at in self.split..self.order.len() {
            let clause = self.order[at];
            while self.clauses[clause].doc < to {
                let n = self.fill(clause, to)?;
                let s = &mut self.scratch;
                for (&doc, &score) in s.batch.docs[..n].iter().zip(&s.batch.scores[..n]) {
                    let i = (doc - top) as usize;
                    s.bits[i / 64] |= 1 << (i % 64);
                    s.totals[i] += f64::from(score);
                    s.parts[i * n_clauses + clause] = score;
                }
                if COUNT {
                    for &doc in &s.batch.docs[..n] {
                        s.counts[(doc - top) as usize] += 1;
                    }
                }
            }
        }
        let s = &mut self.scratch;
        let words = ((to - top) as usize).div_ceil(64);
        for w in 0..words {
            let mut left = std::mem::take(&mut s.bits[w]);
            while left != 0 {
                let i = w * 64 + left.trailing_zeros() as usize;
                left &= left - 1;
                s.found.push(top + i as u64);
                s.found_totals.push(std::mem::take(&mut s.totals[i]));
                if COUNT {
                    s.found_counts.push(std::mem::take(&mut s.counts[i]));
                }
                s.found_rows.push(s.found_parts.len());
                // Moved and cleared in one pass: a call to copy a few
                // scores costs more than the loop.
                let row = &mut s.parts[i * n_clauses..(i + 1) * n_clauses];
                s.found_parts.extend(row.iter_mut().map(std::mem::take));
            }
        }
        Ok(())
    }

    /// Add the non-essential clauses' scores to the candidates that can
    /// still pass the floor, and collect the ones that do. With `COUNT`,
    /// under a `minimum_should_match` above 1, a candidate must also still
    /// be able to match, and in the end match, that many clauses. With
    /// `EXCLUDE`, a candidate that a `MustNot` clause matches is dropped,
    /// asked about just before it would be collected, or, once most were
    /// excluded, before the first non-essential clause is read. Returns
    /// whether the collector needs more.
    fn finish<C: Collector, const COUNT: bool, const EXCLUDE: bool>(
        &mut self,
        collector: &mut C,
    ) -> Result<bool> {
        let n_clauses = self.clauses.len();
        let mut n = self.scratch.found.len();
        let ask_first = EXCLUDE && self.split > 0 && self.exclusion.excluded_most();
        for at in (0..self.split).rev() {
            if n == 0 {
                return Ok(true);
            }
            let floor = f64::from(collector.min_competitive());
            // Drop the candidates that cannot pass the floor even with all
            // the non-essential clauses still to add.
            let rest = self.prefix[at];
            // Under a `minimum_should_match` above 1, the clauses a
            // candidate must still match among the `at + 1` left.
            let needed = self.minimum.saturating_sub(at + 1) as u32;
            let mut kept = 0;
            for i in 0..n {
                if self.upper(self.scratch.found_totals[i] + rest) > floor
                    && (!COUNT || self.scratch.found_counts[i] >= needed)
                {
                    self.keep::<COUNT>(i, kept);
                    kept += 1;
                }
            }
            n = kept;
            if ask_first && at + 1 == self.split {
                n = self.drop_excluded::<COUNT>(n)?;
            }
            let clause = self.order[at];
            // A `Must` clause bounded at zero, as under a zero boost, still
            // drops the candidates it does not match, and a counted clause
            // still counts.
            if self.clauses[clause].bound == 0.0 && !self.clauses[clause].must && !COUNT {
                continue;
            }
            let below = if at > 0 { self.prefix[at - 1] } else { 0.0 };
            let required = at >= self.required;
            let mut kept = 0;
            for i in 0..n {
                let doc = self.scratch.found[i];
                let mut total = self.scratch.found_totals[i];
                if self.clauses[clause].doc < doc {
                    // Not moved to a document its block cannot lift enough.
                    let block = self.clauses[clause].scorer.current_block_max_score(doc);
                    if self.upper(total + f64::from(block) + below) <= floor {
                        continue;
                    }
                    self.clauses[clause].advance(doc)?;
                    self.read += 1;
                }
                let c = &mut self.clauses[clause];
                if c.doc == doc {
                    let tf = c.matcher.score_input()?;
                    let score = c.scorer.score(doc, tf, None)?;
                    total += f64::from(score);
                    let row = self.row(i);
                    self.scratch.found_parts[row + clause] = score;
                    if COUNT {
                        self.scratch.found_counts[i] += 1;
                    }
                } else if required {
                    continue;
                }
                self.scratch.found_totals[i] = total;
                self.keep::<COUNT>(i, kept);
                kept += 1;
            }
            n = kept;
        }
        let ask_last = EXCLUDE && !ask_first;
        let s = &mut self.scratch;
        let boost = self.boost as f32;
        let mut floor = collector.min_competitive();
        let minimum = self.minimum as u32;
        for i in 0..n {
            if COUNT && s.found_counts[i] < minimum {
                continue;
            }
            // The sum of `BooleanScorer::score`: in the clauses' order, from
            // +0.0, then times the boost. The clauses a document does not
            // match add +0.0, which changes no bit of a sum begun at +0.0.
            let mut score = match s.found_rows[i] {
                // One clause's score, from +0.0: the score itself.
                LONE => s.found_totals[i] as f32,
                row => {
                    let mut sum = 0.0_f32;
                    for &part in &s.found_parts[row..row + n_clauses] {
                        sum += part;
                    }
                    sum
                }
            };
            score *= boost;
            if floor == f32::NEG_INFINITY || score > floor {
                if ask_last && self.exclusion.excludes(s.found[i])? {
                    continue;
                }
                collector.collect(s.found[i], score)?;
                if !collector.needs_more() {
                    return Ok(false);
                }
                floor = collector.min_competitive();
            }
        }
        Ok(true)
    }

    /// [`Self::finish`] with `MustNot` clauses to ask (Issue #2127), out of
    /// line for the reason [`Self::run_counting`] is.
    #[inline(never)]
    fn finish_excluding<C: Collector, const COUNT: bool>(
        &mut self,
        collector: &mut C,
    ) -> Result<bool> {
        self.finish::<C, COUNT, true>(collector)
    }

    /// Drop the first `n` candidates that a `MustNot` clause matches, and
    /// return how many are left.
    fn drop_excluded<const COUNT: bool>(&mut self, n: usize) -> Result<usize> {
        let mut kept = 0;
        for i in 0..n {
            if !self.exclusion.excludes(self.scratch.found[i])? {
                self.keep::<COUNT>(i, kept);
                kept += 1;
            }
        }
        Ok(kept)
    }

    /// Move the candidate `from` to the slot `to`, at or before it.
    #[inline]
    fn keep<const COUNT: bool>(&mut self, from: usize, to: usize) {
        if from != to {
            let s = &mut self.scratch;
            s.found[to] = s.found[from];
            s.found_totals[to] = s.found_totals[from];
            s.found_rows[to] = s.found_rows[from];
            if COUNT {
                s.found_counts[to] = s.found_counts[from];
            }
        }
    }

    /// Where the candidate `i`'s row of scores starts, the row made for it
    /// now if it has none: then its total is the score of the clause read
    /// alone.
    #[inline]
    fn row(&mut self, i: usize) -> usize {
        let s = &mut self.scratch;
        if s.found_rows[i] == LONE {
            let start = s.found_parts.len();
            s.found_parts.resize(start + self.clauses.len(), 0.0);
            s.found_parts[start + self.lone] = s.found_totals[i] as f32;
            s.found_rows[i] = start;
        }
        s.found_rows[i]
    }

    /// Clear the candidates.
    fn clear_found(&mut self) {
        let s = &mut self.scratch;
        s.found.clear();
        s.found_totals.clear();
        s.found_rows.clear();
        s.found_parts.clear();
        s.found_counts.clear();
    }

    /// Move the essential clauses to `target`, those that are before it.
    fn advance_essential(&mut self, target: u64) -> Result<()> {
        for &i in &self.order[self.split..] {
            let c = &mut self.clauses[i];
            if c.doc < target {
                c.advance(target)?;
                self.read += 1;
            }
        }
        Ok(())
    }

    /// The search: outer windows, each split into essential and
    /// non-essential clauses, read in inner windows. Beside a filter, every
    /// window begins at a document of the filter, and `finish` drops the
    /// candidates that are none.
    fn run<C: Collector, const COUNT: bool>(
        &mut self,
        collector: &mut C,
        deadline: Option<&Interrupt>,
    ) -> Result<()> {
        let window = self.window as u64;
        let mut inner = FIRST_WINDOW.min(window);
        let mut min_size = 1u64;
        let mut windows = 0u64;
        let mut candidates = 0u64;

        let mut min = self.clauses.iter().map(|c| c.doc).min().unwrap_or(u64::MAX);
        loop {
            min = self.past_musts(min);
            if F::FILTERS {
                min = self.exclusion.left.next_left(min)?;
            }
            if min == u64::MAX {
                break;
            }
            if self.interrupted(deadline)? {
                return Ok(());
            }
            // An outer window counts as a posting read, so that a search that
            // skips windows checks the deadline too.
            self.read += 1;
            let floor = collector.min_competitive();
            let no_floor = floor == f32::NEG_INFINITY;
            let floor = f64::from(floor);
            let mut end = u64::MAX;
            if let (true, Some(lead)) = (no_floor, self.lead) {
                // The lead's documents are the candidates, given every other
                // clause's score. A floor may appear within the window: the
                // bounds over the rest of the documents then prune.
                let c = &mut self.clauses[lead];
                if c.doc < min {
                    c.advance(min)?;
                }
                self.read_bounds(min, u64::MAX);
                self.partition::<false>(f64::NEG_INFINITY);
                // Split again as soon as the collector has a floor.
                self.next_floor = f64::NEG_INFINITY;
            } else if no_floor && COUNT {
                self.read_bounds(min, u64::MAX);
                self.count_partition();
            } else if no_floor {
                self.all_essential();
            } else {
                inner = window;
                // Outer windows that yield few candidates grow, as in Lucene.
                if candidates < windows * CANDIDATES_PER_CLAUSE * self.clauses.len() as u64 {
                    min_size = (min_size * 2).min(MAX_WINDOW as u64);
                } else {
                    min_size = 1;
                }
                end = self.window_end(min, min_size);
                let competes = loop {
                    self.read_bounds(min, end);
                    if !self.partition::<COUNT>(floor) {
                        break false;
                    }
                    // Fewer clauses may be essential than the window was cut
                    // for: cut it at their boundaries, and bound it again.
                    let shorter = self.window_end(min, min_size);
                    if shorter >= end {
                        break true;
                    }
                    end = shorter;
                };
                if !competes {
                    // Nothing of this window passes the floor. When nothing
                    // after it can either, the search is over.
                    if f64::from(highest_from(&self.clauses, min, self.boost as f32)) <= floor {
                        return Ok(());
                    }
                    min = end.max(self.clauses.iter().map(|c| c.doc).min().unwrap_or(u64::MAX));
                    continue;
                }
                windows += 1;
                for at in self.split..self.order.len() {
                    let c = &mut self.clauses[self.order[at]];
                    if c.doc < min {
                        c.advance(min)?;
                    }
                }
            }

            loop {
                // The essential clause in front, and where the next one is.
                let (mut first, mut top, mut second) = (0, u64::MAX, u64::MAX);
                for &i in &self.order[self.split..] {
                    let doc = self.clauses[i].doc;
                    if doc < top {
                        (first, second, top) = (i, top, doc);
                    } else if doc < second {
                        second = doc;
                    }
                }
                min = top.min(end);
                if top >= end {
                    break;
                }
                if self.past_musts(top) == u64::MAX {
                    // A `Must` clause ran out: no candidate is left.
                    return Ok(());
                }
                if self.interrupted(deadline)? {
                    return Ok(());
                }
                if F::FILTERS {
                    let left = self.exclusion.left.next_left(top)?;
                    if left >= end {
                        min = end;
                        break;
                    }
                    if left > top {
                        self.advance_essential(left)?;
                        continue;
                    }
                }
                self.clear_found();
                if second - top >= window / 2 {
                    // The other essential clauses are far: read this one
                    // alone up to them.
                    self.read_alone::<COUNT>(first, end.min(second))?;
                } else {
                    self.read_window::<COUNT>(top, end.min(top.saturating_add(inner)))?;
                    if no_floor {
                        inner = (inner * 2).min(window);
                    }
                }
                candidates += self.scratch.found.len() as u64;
                let needs_more = if self.exclusion.asks() {
                    self.finish_excluding::<C, COUNT>(collector)?
                } else {
                    self.finish::<C, COUNT, false>(collector)?
                };
                if !needs_more {
                    return Ok(());
                }
                let floor = collector.min_competitive();
                if floor != f32::NEG_INFINITY && f64::from(floor) >= self.next_floor {
                    // The floor rose past a clause's threshold: split again
                    // from where the essential clauses are.
                    let next = self.order[self.split..]
                        .iter()
                        .map(|&i| self.clauses[i].doc)
                        .min()
                        .unwrap_or(u64::MAX);
                    min = next.min(end);
                    break;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexical::index::inverted::reader::InvertedIndexReader;
    use crate::lexical::query::boolean::BooleanQueryBuilder;
    use crate::lexical::query::collector::{CountCollector, TopDocsCollector};
    use crate::lexical::query::matcher::PreComputedMatcher;
    use crate::lexical::query::scorer::{BoundProbe, ConstantScorer, FailingScorer, Scorer};
    use crate::storage::memory::MemoryStorage;
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
    use std::sync::{Arc, Mutex};

    /// Eligibility: two or more `Should` leaves, with any
    /// `minimum_should_match` (Issue #2036), or one `Must` leaf with one or
    /// more `Should` leaves and no `minimum_should_match` (Issue #2034), and
    /// a boost that is not negative. The
    /// searcher's tests check the results on a real index.
    #[test]
    fn eligibility_takes_should_leaves_alone_or_with_must_leaves() {
        let either = |boost: f32| {
            BooleanQueryBuilder::new()
                .should(Box::new(TermQuery::new("text", "x")))
                .should(Box::new(TermQuery::new("text", "y")))
                .boost(boost)
                .build()
        };
        assert!(is_maxscore_eligible(&either(1.0)).is_some());
        assert!(is_maxscore_eligible(&either(0.0)).is_some());
        assert!(is_maxscore_eligible(&either(2.5)).is_some());
        // A negative boost turns the clauses' bounds into floors.
        assert!(is_maxscore_eligible(&either(-1.0)).is_none());
        assert!(is_maxscore_eligible(&either(f32::NAN)).is_none());

        let single = BooleanQueryBuilder::new()
            .should(Box::new(TermQuery::new("text", "x")))
            .build();
        assert!(is_maxscore_eligible(&single).is_none());

        let term = |t: &str| Box::new(TermQuery::new("text", t));
        let mixed = BooleanQueryBuilder::new()
            .must(term("x"))
            .should(term("y"))
            .build();
        assert!(is_maxscore_eligible(&mixed).is_some());
        let zero_boost = BooleanQueryBuilder::new()
            .should(term("x"))
            .must(term("y"))
            .boost(0.0)
            .build();
        assert!(is_maxscore_eligible(&zero_boost).is_some());
        // Two `Must` clauses are left to the Boolean's scorer, which runs
        // them faster.
        let two_musts = BooleanQueryBuilder::new()
            .should(term("x"))
            .must(term("y"))
            .must(term("z"))
            .build();
        assert!(is_maxscore_eligible(&two_musts).is_none());
        // A conjunction alone is left to the Boolean's scorer.
        let conjunction = BooleanQueryBuilder::new()
            .must(term("x"))
            .must(term("y"))
            .build();
        assert!(is_maxscore_eligible(&conjunction).is_none());
        let with = |extra: BooleanQueryBuilder| extra.must(term("x")).should(term("y")).build();
        assert!(
            is_maxscore_eligible(&with(BooleanQueryBuilder::new().filter(term("z")))).is_none()
        );
        assert!(is_maxscore_eligible(&with(BooleanQueryBuilder::new().boost(-1.0))).is_none());
        let must_msm = BooleanQueryBuilder::new()
            .must(term("x"))
            .should(term("y"))
            .should(term("z"))
            .minimum_should_match(1)
            .build();
        assert!(is_maxscore_eligible(&must_msm).is_none());
        let nested_must = BooleanQueryBuilder::new()
            .must(Box::new(either(1.0)))
            .should(term("z"))
            .build();
        assert!(is_maxscore_eligible(&nested_must).is_none());

        // Issue #2036: `Should` leaves alone, with any
        // `minimum_should_match`, even one above their number, which
        // matches nothing.
        for minimum in [1, 2, 3] {
            let msm = BooleanQueryBuilder::new()
                .should(Box::new(TermQuery::new("text", "x")))
                .should(Box::new(TermQuery::new("text", "y")))
                .minimum_should_match(minimum)
                .build();
            assert!(is_maxscore_eligible(&msm).is_some(), "minimum {minimum}");
        }

        let nested = BooleanQueryBuilder::new()
            .should(Box::new(TermQuery::new("text", "x")))
            .should(Box::new(either(1.0)))
            .build();
        assert!(is_maxscore_eligible(&nested).is_none());
    }

    /// Issue #2127: `MustNot` clauses of any kind leave eligible a query that
    /// is without them, and make a lone term eligible, as a `Should` or a
    /// `Must` clause, but not another lone leaf, whose scores have no bound by
    /// block. They make no other query eligible.
    #[test]
    fn eligibility_takes_must_not_clauses_of_any_kind() {
        let term = |t: &str| -> Box<dyn Query> { Box::new(TermQuery::new("text", t)) };
        let phrase = || -> Box<dyn Query> {
            let words = ["x", "y"].map(String::from).to_vec();
            Box::new(PhraseQuery::new("text", words))
        };
        let prefix = || -> Box<dyn Query> { Box::new(PrefixQuery::new("text", "x")) };
        let new = BooleanQueryBuilder::new;
        let nested = || -> Box<dyn Query> { Box::new(new().must(term("y")).build()) };
        // Each query without its `MustNot` clauses, and whether it is
        // eligible without them and with them.
        type Make<'a> = &'a dyn Fn() -> BooleanQueryBuilder;
        let either = || new().should(term("x")).should(term("y"));
        let queries: [(&str, Make, bool, bool); 14] = [
            ("x y", &either, true, true),
            ("(x y)~2", &|| either().minimum_should_match(2), true, true),
            (
                "+x y",
                &|| new().must(term("x")).should(term("y")),
                true,
                true,
            ),
            ("x", &|| new().should(term("x")), false, true),
            (
                "(x)~1",
                &|| new().should(term("x")).minimum_should_match(1),
                false,
                true,
            ),
            ("+x", &|| new().must(term("x")), false, true),
            (
                "(+x)~1",
                &|| new().must(term("x")).minimum_should_match(1),
                false,
                false,
            ),
            ("phrase", &|| new().should(phrase()), false, false),
            ("+prefix", &|| new().must(prefix()), false, false),
            ("nested", &|| new().should(nested()), false, false),
            (
                "+x +y",
                &|| new().must(term("x")).must(term("y")),
                false,
                false,
            ),
            ("x y #z", &|| either().filter(term("z")), false, false),
            ("(x y)^-1", &|| either().boost(-1.0), false, false),
            ("none", &|| new(), false, false),
        ];
        for (name, make, without, with) in queries {
            let eligible = |query: BooleanQuery| is_maxscore_eligible(&query).is_some();
            assert_eq!(eligible(make().build()), without, "{name}");
            for excluded in [term("z"), phrase(), prefix(), nested()] {
                let at = format!("{name}, without {}", excluded.description());
                let query = make().must_not(excluded).build();
                assert_eq!(eligible(query.clone()), with, "{at}");
                let mut twice = query;
                twice.add_clause(BooleanClause::new(term("w"), Occur::MustNot));
                assert_eq!(eligible(twice), with, "{at} and a term");
            }
        }
    }

    /// A `SynonymQuery` clause (#1257) is eligible, and although it has no
    /// block-max table by design, it joins the executor with a constant
    /// bound (#1283) rather than sending the query to the standard path.
    #[test]
    fn synonym_clause_joins_the_executor() {
        use crate::lexical::index::inverted::reader::{
            InvertedIndexReader, InvertedIndexReaderConfig,
        };
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
        use std::sync::Arc;

        let query = BooleanQueryBuilder::new()
            .should(Box::new(TermQuery::new("text", "x")))
            .should(Box::new(SynonymQuery::new(
                "text",
                vec!["y".to_string(), "z".to_string()],
            )))
            .build();
        assert!(is_maxscore_eligible(&query).is_some());

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let reader =
            InvertedIndexReader::new(vec![], storage, InvertedIndexReaderConfig::default())
                .unwrap();
        assert!(MaxScoreExecutor::new(plain(&query), &reader).is_ok());
    }

    /// Issue #2042: a prefix, wildcard, regexp or fuzzy query under
    /// `RewriteMethod::ConstantScore` is a leaf, as a `Should` clause, under
    /// a `minimum_should_match` or not, and as the `Must` clause. Under a
    /// scoring rewrite, the default of a fuzzy query, it is not.
    #[test]
    fn eligibility_takes_multi_term_leaves_that_score_by_a_constant() {
        use crate::lexical::query::multi_term::RewriteMethod;

        let multi_term = |kind: &str, method: RewriteMethod| -> Box<dyn Query> {
            match kind {
                "prefix" => Box::new(PrefixQuery::new("text", "x").with_rewrite_method(method)),
                "wildcard" => Box::new(
                    WildcardQuery::new("text", "x*y")
                        .unwrap()
                        .with_rewrite_method(method),
                ),
                "regexp" => Box::new(
                    RegexpQuery::new("text", "x.")
                        .unwrap()
                        .with_rewrite_method(method),
                ),
                _ => Box::new(FuzzyQuery::new("text", "xyz").with_rewrite_method(method)),
            }
        };
        let term = || Box::new(TermQuery::new("text", "t"));
        let shapes = |leaf: &dyn Fn() -> Box<dyn Query>| {
            [
                BooleanQueryBuilder::new()
                    .should(term())
                    .should(leaf())
                    .build(),
                BooleanQueryBuilder::new()
                    .should(leaf())
                    .should(leaf())
                    .should(term())
                    .minimum_should_match(2)
                    .build(),
                BooleanQueryBuilder::new()
                    .must(leaf())
                    .should(term())
                    .build(),
                BooleanQueryBuilder::new()
                    .must(term())
                    .should(leaf())
                    .build(),
            ]
        };
        for kind in ["prefix", "wildcard", "regexp", "fuzzy"] {
            for (i, query) in shapes(&|| multi_term(kind, RewriteMethod::ConstantScore))
                .iter()
                .enumerate()
            {
                assert!(
                    is_maxscore_eligible(query).is_some(),
                    "{kind}, constant score, shape {i}"
                );
            }
            for method in [
                RewriteMethod::TopTermsScoring { max_expansions: 50 },
                RewriteMethod::TopTermsBlended { max_expansions: 50 },
                RewriteMethod::BooleanQuery,
            ] {
                for (i, query) in shapes(&|| multi_term(kind, method)).iter().enumerate() {
                    assert!(
                        is_maxscore_eligible(query).is_none(),
                        "{kind}, {method:?}, shape {i}"
                    );
                }
            }
        }
        // A fuzzy query scores its terms by default.
        let fuzzy = BooleanQueryBuilder::new()
            .should(term())
            .should(Box::new(FuzzyQuery::new("text", "xyz")))
            .build();
        assert!(is_maxscore_eligible(&fuzzy).is_none());
    }

    /// A query of given documents, which gives its scorer once. One without
    /// a scorer, as an excluded clause is, panics when asked for it. It
    /// counts the matchers it makes, and keeps the documents its matchers are
    /// moved to, and the lead costs it is told, which it asks for by
    /// estimating what its index would match, as a geo query does. A broken
    /// one fails to make its matcher. One with a key can be cached, as a filter.
    #[derive(Debug, Clone)]
    struct Given {
        docs: Vec<u64>,
        broken: bool,
        key: Option<String>,
        scorer: Arc<Mutex<Option<Box<dyn Scorer>>>>,
        matchers: Arc<AtomicUsize>,
        moved: Arc<Mutex<Vec<u64>>>,
        leads: Arc<Mutex<Vec<u64>>>,
    }

    impl Given {
        fn new(docs: Vec<u64>, scorer: Option<Box<dyn Scorer>>) -> Self {
            Given {
                docs,
                broken: false,
                key: None,
                scorer: Arc::new(Mutex::new(scorer)),
                matchers: Arc::default(),
                moved: Arc::default(),
                leads: Arc::default(),
            }
        }

        /// A clause to exclude.
        fn excluded(docs: Vec<u64>) -> Self {
            Self::new(docs, None)
        }

        /// How many matchers it made.
        fn matchers(&self) -> usize {
            self.matchers.load(AtomicOrdering::Relaxed)
        }

        /// Whether it gave its scorer.
        fn scored(&self) -> bool {
            self.scorer.lock().unwrap().is_none()
        }

        /// The documents its matchers were moved to, in order.
        fn moved(&self) -> Vec<u64> {
            self.moved.lock().unwrap().clone()
        }

        /// The lead costs it was told.
        fn leads(&self) -> Vec<u64> {
            self.leads.lock().unwrap().clone()
        }
    }

    impl Query for Given {
        fn matcher(&self, _reader: &dyn LexicalIndexReader) -> Result<Box<dyn Matcher>> {
            self.matchers.fetch_add(1, AtomicOrdering::Relaxed);
            if self.broken {
                return Err(crate::error::LaurusError::index("a broken clause"));
            }
            Ok(Box::new(MovedMatcher {
                inner: PreComputedMatcher::new(self.docs.clone()),
                moved: Arc::clone(&self.moved),
            }))
        }

        fn scorer(&self, _reader: &dyn LexicalIndexReader) -> Result<Box<dyn Scorer>> {
            let scorer = self.scorer.lock().unwrap().take();
            Ok(scorer.expect("a clause's scorer, made once"))
        }

        fn cache_key(&self) -> Option<String> {
            self.key.clone()
        }

        fn index_cost_estimate(&self, _reader: &dyn LexicalIndexReader) -> Result<Option<u64>> {
            Ok(Some(self.docs.len() as u64))
        }

        fn doc_values_matcher_scorer(
            &self,
            _reader: &dyn LexicalIndexReader,
            lead_cost: u64,
            _index_estimate: u64,
        ) -> Result<Option<crate::lexical::query::MatcherScorer>> {
            self.leads.lock().unwrap().push(lead_cost);
            Ok(None)
        }

        fn boost(&self) -> f32 {
            1.0
        }

        fn set_boost(&mut self, _boost: f32) {}

        fn description(&self) -> String {
            "Given".to_string()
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

    /// The matcher of a [`Given`], which records where it is moved to.
    #[derive(Debug)]
    struct MovedMatcher {
        inner: PreComputedMatcher,
        moved: Arc<Mutex<Vec<u64>>>,
    }

    impl Matcher for MovedMatcher {
        fn doc_id(&self) -> u64 {
            self.inner.doc_id()
        }

        fn next(&mut self) -> Result<bool> {
            self.inner.next()
        }

        fn skip_to(&mut self, target: u64) -> Result<bool> {
            self.moved.lock().unwrap().push(target);
            self.inner.skip_to(target)
        }

        fn cost(&self) -> u64 {
            self.inner.cost()
        }

        fn is_exhausted(&self) -> bool {
            self.inner.is_exhausted()
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// The executor of a Boolean query of `clauses`, under a
    /// `minimum_should_match` of `minimum`, as a search makes it. The
    /// clauses read no index.
    fn executor_of(
        clauses: impl IntoIterator<Item = (Occur, Given)>,
        minimum: usize,
        boost: f32,
    ) -> MaxScoreExecutor {
        try_executor_of(clauses, minimum, boost).unwrap()
    }

    /// [`executor_of`], or a clause's error in making its matcher.
    fn try_executor_of(
        clauses: impl IntoIterator<Item = (Occur, Given)>,
        minimum: usize,
        boost: f32,
    ) -> Result<MaxScoreExecutor> {
        let mut query = BooleanQuery::new().with_minimum_should_match(minimum);
        for (occur, given) in clauses {
            query.add_clause(BooleanClause::new(Box::new(given), occur));
        }
        query.set_boost(boost);
        let storage = Arc::new(MemoryStorage::new(Default::default()));
        let reader = InvertedIndexReader::new(Vec::new(), storage, Default::default()).unwrap();
        Ok(MaxScoreExecutor::new(plain(&query), &reader)?.expect("no filter"))
    }

    /// What the executor runs of a query without a filter, also of one that
    /// [`is_maxscore_eligible`] leaves to the Boolean's scorer.
    fn plain(query: &BooleanQuery) -> Form<'_> {
        Form {
            scored: query,
            around: None,
            filter: None,
            boost: query.boost(),
        }
    }

    /// An executor over `Should` clauses of the given scorers and lists of
    /// doc ids.
    fn executor(clauses: Vec<(Box<dyn Scorer>, Vec<u64>)>, boost: f32) -> MaxScoreExecutor {
        let musts = vec![false; clauses.len()];
        executor_with_musts(clauses, &musts, boost)
    }

    /// [`executor`], under a `minimum_should_match` of `minimum`.
    fn executor_with_minimum(
        clauses: Vec<(Box<dyn Scorer>, Vec<u64>)>,
        minimum: usize,
        boost: f32,
    ) -> MaxScoreExecutor {
        let musts = vec![false; clauses.len()];
        executor_of(given(clauses, &musts), minimum, boost)
    }

    /// An executor over clauses of the given scorers and lists of doc ids,
    /// the ones `musts` marks `Must` clauses, the others `Should` clauses.
    fn executor_with_musts(
        clauses: Vec<(Box<dyn Scorer>, Vec<u64>)>,
        musts: &[bool],
        boost: f32,
    ) -> MaxScoreExecutor {
        executor_of(given(clauses, musts), 0, boost)
    }

    /// The clauses of [`executor_of`] of the given scorers and lists of doc
    /// ids, the ones `musts` marks `Must` clauses, the others `Should`
    /// clauses.
    fn given(clauses: Vec<(Box<dyn Scorer>, Vec<u64>)>, musts: &[bool]) -> Vec<(Occur, Given)> {
        clauses
            .into_iter()
            .zip(musts)
            .map(|((scorer, docs), &must)| {
                let occur = if must { Occur::Must } else { Occur::Should };
                (occur, Given::new(docs, Some(scorer)))
            })
            .collect()
    }

    /// An executor over one clause per list of doc ids, every clause scored
    /// by the same [`BoundProbe`], which records their bound lookups
    /// (Issue #1855).
    fn probe_executor(lists: &[Vec<u64>]) -> (MaxScoreExecutor, BoundProbe) {
        let probe = BoundProbe::default();
        let clauses = lists
            .iter()
            .map(|docs| (Box::new(probe.clone()) as Box<dyn Scorer>, docs.clone()))
            .collect();
        (executor(clauses, 1.0), probe)
    }

    /// The even doc ids up to 1,998, and 1 to 500: 1,250 documents, of
    /// which the 250 in both lists score 2 and the others 1. They span more
    /// than the first inner window, which reads [`FIRST_WINDOW`] documents.
    fn two_lists() -> Vec<Vec<u64>> {
        vec![(0..2000).step_by(2).collect(), (1..=500).collect()]
    }

    /// #1855: while the collector has no floor (it only counts, or counts
    /// an exact total), every clause is essential and every match is
    /// collected, with no bound looked up.
    #[test]
    fn no_bound_is_read_while_the_collector_has_no_floor() {
        let (executor, probe) = probe_executor(&two_lists());
        let count = executor.run(CountCollector::new(), None).unwrap();
        assert_eq!(count.total_hits(), 1250);
        assert_eq!(probe.reads(), Vec::<u64>::new(), "counting only");

        let (executor, probe) = probe_executor(&two_lists());
        let top = executor
            .run(
                TopDocsCollector::new(3).with_total_hits_threshold(Some(u64::MAX)),
                None,
            )
            .unwrap();
        assert_eq!(top.total_hits(), 1250);
        assert!(top.results().iter().all(|hit| hit.score == 2.0));
        assert_eq!(probe.reads(), Vec::<u64>::new(), "an exact total");
    }

    /// #1855: once the top 3 is full the bounds are looked up, and the
    /// search stops when they cannot beat it; none is looked up before. The
    /// top 3 fills in the first inner window, so the first bound read is
    /// for the documents after it.
    #[test]
    fn the_bounds_are_read_once_the_collector_has_a_floor() {
        let (executor, probe) = probe_executor(&two_lists());
        let top = executor.run(TopDocsCollector::new(3), None).unwrap();
        assert!(top.results().iter().all(|hit| hit.score == 2.0));
        assert!(top.total_hits() < 1250, "the search was not cut short");

        let reads = probe.reads();
        assert!(!reads.is_empty(), "no bound was looked up");
        assert!(
            reads.iter().all(|&doc_id| doc_id >= FIRST_WINDOW),
            "a bound was looked up before the top 3 was full: {reads:?}"
        );
    }

    /// A clause whose scorer fails makes the search fail, rather than
    /// leaving the clause out of the score (Issue #1918): read in the inner
    /// window, and moved to a candidate as a non-essential clause.
    #[test]
    fn a_clause_scorer_error_reaches_the_search() {
        let failing = |fail_at: u64, k: usize| {
            let run = executor(
                vec![
                    (Box::new(FailingScorer::new(u64::MAX)), vec![1, 3, 5, 7, 9]),
                    (Box::new(FailingScorer::new(fail_at)), vec![3, 4, 5, 8, 9]),
                ],
                1.0,
            )
            .run(TopDocsCollector::new(k), None);
            run.map(|top| top.results().len())
        };
        assert_eq!(failing(u64::MAX, 10).unwrap(), 7);
        for k in [1, 10] {
            match failing(8, k) {
                Ok(hits) => panic!("{hits} hits, not an error"),
                Err(error) => assert!(error.to_string().contains("scoring doc 8 fails"), "{error}"),
            }
        }
    }

    /// Issue #2034: with a `Must` clause, a clause whose scorer fails makes
    /// the search fail too: the lead, read alone, and a clause added to its
    /// candidates. And an expired deadline stops the search.
    #[test]
    fn with_must_clauses_a_clause_scorer_error_or_a_deadline_stops_the_search() {
        use std::time::Duration;

        let failing = |musts: &[bool], fail_at: u64, k: usize| {
            let run = executor_with_musts(
                vec![
                    (Box::new(FailingScorer::new(u64::MAX)), vec![1, 3, 5, 7, 9]),
                    (Box::new(FailingScorer::new(fail_at)), vec![3, 4, 5, 8, 9]),
                ],
                musts,
                1.0,
            )
            .run(TopDocsCollector::new(k), None);
            run.map(|top| top.results().len())
        };
        // The `Must` clause 0 leads, the failing clause 1 is added to its
        // candidates; then the failing clause 1 leads.
        for musts in [[true, false], [false, true]] {
            assert_eq!(failing(&musts, u64::MAX, 10).unwrap(), 5, "{musts:?}");
            for k in [1, 10] {
                match failing(&musts, 9, k) {
                    Ok(hits) => panic!("{musts:?}: {hits} hits, not an error"),
                    Err(error) => {
                        assert!(error.to_string().contains("scoring doc 9 fails"), "{error}")
                    }
                }
            }
        }

        let lists = two_lists();
        let probe = BoundProbe::default();
        let expired = Interrupt::after(Duration::ZERO, "a limit");
        let clauses = lists
            .iter()
            .map(|docs| (Box::new(probe.clone()) as Box<dyn Scorer>, docs.clone()))
            .collect();
        match executor_with_musts(clauses, &[true, false], 1.0)
            .run(TopDocsCollector::new(3), Some(&expired))
        {
            Ok(top) => panic!("{} hits, not an error", top.results().len()),
            Err(error) => assert!(
                matches!(error, crate::error::LaurusError::DeadlineExceeded(_)),
                "{error:?}"
            ),
        }
    }

    /// The size of the blocks of a [`TableScorer`].
    const TABLE_BLOCK: usize = 4;

    /// A clause of a case for the comparison with an exhaustive search.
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
        /// clause without a block-max table.
        blocked: bool,
    }

    impl TableScorer {
        /// The index in `docs` of the first document at or after `doc_id`.
        fn at(&self, doc_id: u64) -> usize {
            self.docs.partition_point(|&d| d < doc_id)
        }

        /// The block of the first document at or after `doc_id`, if any.
        fn block(&self, doc_id: u64) -> Option<usize> {
            let i = self.at(doc_id);
            (i < self.docs.len()).then_some(i / TABLE_BLOCK)
        }

        /// The highest score of the documents `from..to`.
        fn max_from(&self, from: usize, to: usize) -> f32 {
            self.scores[from..to].iter().copied().fold(0.0, f32::max)
        }

        /// The end of block `b` in `docs`.
        fn block_end(&self, b: usize) -> usize {
            ((b + 1) * TABLE_BLOCK).min(self.docs.len())
        }
    }

    impl Scorer for TableScorer {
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
            self.block(doc_id)
                .map_or(0.0, |b| self.max_from(b * TABLE_BLOCK, self.block_end(b)))
        }

        fn next_block_boundary(&self, doc_id: u64) -> Option<u64> {
            if !self.blocked {
                return None;
            }
            Some(
                self.block(doc_id)
                    .map_or(u64::MAX, |b| self.docs[self.block_end(b) - 1] + 1),
            )
        }

        /// The highest score of the blocks the range reaches into.
        fn max_score_between(&self, from: u64, to: u64) -> f32 {
            if !self.blocked {
                return self.max_score();
            }
            let Some(first) = self.block(from) else {
                return 0.0;
            };
            let last = match self.at(to) {
                0 => return 0.0,
                end => (end - 1) / TABLE_BLOCK,
            };
            if last < first {
                return 0.0;
            }
            self.max_from(first * TABLE_BLOCK, self.block_end(last))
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
        /// - Most cases have 2 to 8 clauses. One in ten has 33 to 64, so that
        ///   the inner window is shorter than its longest (Issue #2024).
        /// - The doc ids are spread 1, 7 or 64 apart, so that some cases span
        ///   several inner windows and leave gaps one clause reads alone.
        /// - One case in four scores from three values, which makes many
        ///   ties; the others' values make sums that round differently by
        ///   their order.
        /// - One case in four has a clause on most documents, far longer than
        ///   the others.
        /// - One clause in sixteen matches nothing, so it has run out before
        ///   the search starts, and one in five has no blocks.
        fn case(&mut self) -> Vec<TableScorer> {
            const DOCS: u64 = 400;
            let clauses = if self.below(10) == 0 {
                33 + self.below(32)
            } else {
                2 + self.below(7)
            };
            let spread = [1, 7, 64][self.below(3) as usize];
            let ties = self.below(4) == 0;
            let long = self.below(4) == 0;
            let shared: Vec<u64> = (0..DOCS).filter(|_| self.below(6) == 0).collect();
            (0..clauses)
                .map(|clause| {
                    let docs: Vec<u64> = if self.below(16) == 0 {
                        Vec::new()
                    } else if long && clause == 0 {
                        (0..DOCS).filter(|_| self.below(8) != 0).collect()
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
                    let docs: Vec<u64> = docs.into_iter().map(|d| d * spread).collect();
                    let scores = docs
                        .iter()
                        .map(|_| {
                            if ties {
                                0.5 * (1 + self.below(3)) as f32
                            } else {
                                0.05 + self.below(10_000) as f32 / 7_919.0
                            }
                        })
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

    /// An executor over the clauses of a case, all `Should` clauses.
    fn table_executor(case: &[TableScorer], boost: f32) -> MaxScoreExecutor {
        table_executor_with_musts(case, &vec![false; case.len()], boost)
    }

    /// An executor over the clauses of a case, the ones `musts` marks
    /// `Must` clauses.
    fn table_executor_with_musts(
        case: &[TableScorer],
        musts: &[bool],
        boost: f32,
    ) -> MaxScoreExecutor {
        executor_with_musts(table_clauses(case), musts, boost)
    }

    /// The scorers and the lists of doc ids of the clauses of a case.
    fn table_clauses(case: &[TableScorer]) -> Vec<(Box<dyn Scorer>, Vec<u64>)> {
        case.iter()
            .map(|clause| {
                let scorer: Box<dyn Scorer> = Box::new(clause.clone());
                (scorer, clause.docs.clone())
            })
            .collect()
    }

    /// An exhaustive search of a case, all `Should` clauses.
    fn exhaustive<C: Collector>(case: &[TableScorer], boost: f32, collector: C) -> C {
        exhaustive_with_musts(case, &vec![false; case.len()], boost, collector)
    }

    /// The documents of a case that every clause `musts` marks matches,
    /// ascending.
    fn matching_docs(case: &[TableScorer], musts: &[bool]) -> Vec<u64> {
        let mut docs: Vec<u64> = case.iter().flat_map(|c| c.docs.clone()).collect();
        docs.sort_unstable();
        docs.dedup();
        docs.retain(|doc| {
            case.iter()
                .zip(musts)
                .all(|(c, &must)| !must || c.docs.binary_search(doc).is_ok())
        });
        docs
    }

    /// An exhaustive search of a case, as `BooleanScorer` scores it: each
    /// document that every `Must` clause matches, its clauses' scores added
    /// in their order from +0.0, times the boost, collected in doc id order.
    fn exhaustive_with_musts<C: Collector>(
        case: &[TableScorer],
        musts: &[bool],
        boost: f32,
        mut collector: C,
    ) -> C {
        for doc in matching_docs(case, musts) {
            let mut score = 0.0_f32;
            for clause in case {
                if let Ok(i) = clause.docs.binary_search(&doc) {
                    score += clause.scores[i];
                }
            }
            collector.collect(doc, score * boost).unwrap();
        }
        collector
    }

    /// Issue #2024: the executor returns what an exhaustive search returns:
    /// the same documents, in the same order, with the same scores to the
    /// bit, whatever the clauses, the boost and the collector, which ranges
    /// from a top 1 that prunes at once to a top 1,000 that keeps every
    /// match. An exact total equals the exhaustive one; a pruned total
    /// counts at least what the collector counts before it prunes.
    #[test]
    fn the_top_k_and_scores_equal_an_exhaustive_search() {
        let mut cases = Cases(2024);
        let mut shared_by_three = 0;
        let mut pruned = 0;
        let mut long = 0;
        let mut empty = 0;
        let mut unblocked = 0;
        let mut tied = 0;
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
            let boost = [1.0, 0.7, 2.5][n % 3];
            for k in [1, 5, 20, 1_000] {
                for threshold in [None, Some(30), Some(u64::MAX)] {
                    let collector =
                        || TopDocsCollector::new(k).with_total_hits_threshold(threshold);
                    let expected = exhaustive(&case, boost, collector());
                    let actual = table_executor(&case, boost).run(collector(), None).unwrap();
                    let hits = |c: &TopDocsCollector| -> Vec<(u64, u32)> {
                        c.results()
                            .iter()
                            .map(|h| (h.doc_id, h.score.to_bits()))
                            .collect()
                    };
                    let at = format!("case {n}, top {k}, threshold {threshold:?}");
                    let want = hits(&expected);
                    assert_eq!(hits(&actual), want, "hits of {at}");
                    let counted_first = (k as u64).max(threshold.unwrap_or(0)).min(matches);
                    if threshold == Some(u64::MAX) {
                        assert_eq!(actual.total_hits(), matches, "total of {at}");
                    } else {
                        assert!(actual.total_hits() >= counted_first, "total of {at}");
                    }
                    if actual.total_hits() < matches {
                        pruned += 1;
                    }
                    if want.windows(2).any(|w| w[0].1 == w[1].1) {
                        tied += 1;
                    }
                }
            }
        }
        // The cases do what they are for: many documents of three clauses or
        // more, searches that skip matches, cases of more than 32 clauses,
        // clauses that match nothing or have no blocks, and ties in the top
        // k.
        assert!(
            shared_by_three > 10_000,
            "{shared_by_three} documents of 3 clauses"
        );
        assert!(pruned > 1_000, "{pruned} pruned searches");
        assert!(long >= 10, "{long} cases of more than 32 clauses");
        assert!(empty >= 50, "{empty} clauses that match nothing");
        assert!(unblocked >= 200, "{unblocked} clauses without blocks");
        assert!(tied >= 200, "{tied} top k with ties");
    }

    /// Issue #2034: with `Must` clauses, the executor returns what an
    /// exhaustive search returns: the documents every `Must` clause
    /// matches, in the same order, with the same scores to the bit. Each
    /// case of [`Cases::case`] makes one to three of its clauses `Must`
    /// clauses and keeps a `Should` one. One `Must` clause in eight scores
    /// zero everywhere, as a leaf boosted by zero does, so that its bound is
    /// zero; the cases' own clauses already include `Must` clauses that
    /// match nothing, have no blocks or end before the others.
    #[test]
    fn with_must_clauses_the_top_k_and_scores_equal_an_exhaustive_search() {
        let mut cases = Cases(2034);
        let mut matched = 0;
        let mut several = 0;
        let mut zero = 0;
        let mut empty = 0;
        let mut ran_out = 0;
        let mut pruned = 0;
        let mut tied = 0;
        for n in 0..300 {
            let mut case = cases.case();
            let clauses = case.len();
            let wanted = 1 + cases.below(3.min(clauses as u64 - 1)) as usize;
            let mut musts = vec![false; clauses];
            while musts.iter().filter(|&&m| m).count() < wanted {
                musts[cases.below(clauses as u64) as usize] = true;
            }
            for (clause, _) in case.iter_mut().zip(&musts).filter(|(_, m)| **m) {
                if cases.below(8) == 0 {
                    clause.scores.iter_mut().for_each(|s| *s = 0.0);
                    zero += 1;
                }
            }
            several += usize::from(wanted > 1);
            let last = |c: &TableScorer| c.docs.last().copied();
            let end = case.iter().filter_map(last).max();
            for (clause, _) in case.iter().zip(&musts).filter(|(_, m)| **m) {
                match last(clause) {
                    None => empty += 1,
                    Some(doc) if Some(doc) < end => ran_out += 1,
                    Some(_) => {}
                }
            }
            let matches = matching_docs(&case, &musts).len() as u64;
            matched += matches;
            let boost = [1.0, 0.7, 2.5][n % 3];
            for k in [1, 5, 20, 1_000] {
                for threshold in [None, Some(30), Some(u64::MAX)] {
                    let collector =
                        || TopDocsCollector::new(k).with_total_hits_threshold(threshold);
                    let expected = exhaustive_with_musts(&case, &musts, boost, collector());
                    let actual = table_executor_with_musts(&case, &musts, boost)
                        .run(collector(), None)
                        .unwrap();
                    let hits = |c: &TopDocsCollector| -> Vec<(u64, u32)> {
                        c.results()
                            .iter()
                            .map(|h| (h.doc_id, h.score.to_bits()))
                            .collect()
                    };
                    let at = format!("case {n}, musts {musts:?}, top {k}, threshold {threshold:?}");
                    let want = hits(&expected);
                    assert_eq!(hits(&actual), want, "hits of {at}");
                    let counted_first = (k as u64).max(threshold.unwrap_or(0)).min(matches);
                    if threshold == Some(u64::MAX) {
                        assert_eq!(actual.total_hits(), matches, "total of {at}");
                    } else {
                        assert!(actual.total_hits() >= counted_first, "total of {at}");
                    }
                    if actual.total_hits() < matches {
                        pruned += 1;
                    }
                    if want.windows(2).any(|w| w[0].1 == w[1].1) {
                        tied += 1;
                    }
                }
            }
        }
        // The cases do what they are for: many documents that every `Must`
        // clause matches, cases of several `Must` clauses, `Must` clauses
        // that score zero, match nothing or end before the others, searches
        // that skip matches, and ties in the top k.
        assert!(matched > 10_000, "{matched} documents of every Must clause");
        assert!(several >= 100, "{several} cases of several Must clauses");
        assert!(zero >= 40, "{zero} Must clauses that score zero");
        assert!(empty >= 15, "{empty} Must clauses that match nothing");
        assert!(ran_out >= 250, "{ran_out} Must clauses that end first");
        assert!(pruned > 700, "{pruned} pruned searches");
        assert!(tied >= 400, "{tied} top k with ties");
    }

    /// An executor over the clauses of a case, all `Should` clauses, of
    /// which a document must match `minimum` (Issue #2036).
    fn counted_executor(case: &[TableScorer], minimum: usize, boost: f32) -> MaxScoreExecutor {
        executor_with_minimum(table_clauses(case), minimum, boost)
    }

    /// An exhaustive search of a case, all `Should` clauses, of which a
    /// document must match `minimum`, as `BooleanScorer` scores the
    /// documents `MinShouldMatchMatcher` matches: its clauses' scores added
    /// in their order from +0.0, times the boost, in doc id order.
    fn counted_exhaustive<C: Collector>(
        case: &[TableScorer],
        minimum: usize,
        boost: f32,
        mut collector: C,
    ) -> C {
        for doc in matching_docs(case, &vec![false; case.len()]) {
            let mut score = 0.0_f32;
            let mut matched = 0;
            for clause in case {
                if let Ok(i) = clause.docs.binary_search(&doc) {
                    score += clause.scores[i];
                    matched += 1;
                }
            }
            if matched >= minimum {
                collector.collect(doc, score * boost).unwrap();
            }
        }
        collector
    }

    /// Issue #2036: with a `minimum_should_match` of 2 up to one above the
    /// number of clauses, the executor returns what an exhaustive search
    /// returns: the documents that match that many clauses, in the same
    /// order, with the same scores to the bit. One clause in eight scores
    /// zero everywhere, as a leaf boosted by zero does, so that its bound is
    /// zero and it is non-essential first; it still counts. The cases' own
    /// clauses already include clauses that match nothing, have no blocks or
    /// end before the others.
    #[test]
    fn with_a_minimum_should_match_the_top_k_and_scores_equal_an_exhaustive_search() {
        let mut cases = Cases(2036);
        let mut matched = 0;
        let mut zero = 0;
        let mut all = 0;
        let mut above = 0;
        let mut pruned = 0;
        let mut tied = 0;
        for n in 0..300 {
            let mut case = cases.case();
            let clauses = case.len();
            for clause in case.iter_mut() {
                if cases.below(8) == 0 {
                    clause.scores.iter_mut().for_each(|s| *s = 0.0);
                    zero += 1;
                }
            }
            // From 2 up to one above the number of clauses, a few values per
            // case.
            let mut minimums = vec![2, clauses, clauses + 1];
            minimums.push(2 + cases.below(clauses as u64) as usize);
            minimums.sort_unstable();
            minimums.dedup();
            let boost = [1.0, 0.7, 2.5][n % 3];
            for minimum in minimums {
                all += usize::from(minimum == clauses);
                above += usize::from(minimum > clauses);
                let matches = counted_exhaustive(
                    &case,
                    minimum,
                    boost,
                    TopDocsCollector::new(1).with_total_hits_threshold(Some(u64::MAX)),
                )
                .total_hits();
                matched += matches;
                for k in [1, 5, 20, 1_000] {
                    for threshold in [None, Some(30), Some(u64::MAX)] {
                        let collector =
                            || TopDocsCollector::new(k).with_total_hits_threshold(threshold);
                        let expected = counted_exhaustive(&case, minimum, boost, collector());
                        let actual = counted_executor(&case, minimum, boost)
                            .run(collector(), None)
                            .unwrap();
                        let hits = |c: &TopDocsCollector| -> Vec<(u64, u32)> {
                            c.results()
                                .iter()
                                .map(|h| (h.doc_id, h.score.to_bits()))
                                .collect()
                        };
                        let at = format!(
                            "case {n}, {clauses} clauses, minimum {minimum}, top {k}, \
                             threshold {threshold:?}"
                        );
                        let want = hits(&expected);
                        assert_eq!(hits(&actual), want, "hits of {at}");
                        let counted_first = (k as u64).max(threshold.unwrap_or(0)).min(matches);
                        if threshold == Some(u64::MAX) {
                            assert_eq!(actual.total_hits(), matches, "total of {at}");
                        } else {
                            assert!(actual.total_hits() >= counted_first, "total of {at}");
                        }
                        if actual.total_hits() < matches {
                            pruned += 1;
                        }
                        if want.windows(2).any(|w| w[0].1 == w[1].1) {
                            tied += 1;
                        }
                    }
                }
            }
        }
        // The cases do what they are for: many documents of enough clauses,
        // clauses that score zero, a minimum of every clause and one above
        // it, searches that skip matches, and ties in the top k.
        assert!(matched > 10_000, "{matched} documents of enough clauses");
        assert!(zero >= 100, "{zero} clauses that score zero");
        assert!(all >= 250, "{all} minimums of every clause");
        assert!(above >= 250, "{above} minimums above the clauses");
        assert!(pruned > 1_000, "{pruned} pruned searches");
        assert!(tied >= 300, "{tied} top k with ties");
    }

    /// A [`TableScorer`] that counts the documents it scores, and keeps the
    /// documents that the windows it was bounded over start at.
    #[derive(Debug)]
    struct CountingScorer {
        inner: TableScorer,
        scored: Arc<AtomicUsize>,
        starts: Arc<Mutex<Vec<u64>>>,
    }

    impl Scorer for CountingScorer {
        fn score(&self, doc_id: u64, term_freq: f32, field_length: Option<f32>) -> Result<f32> {
            self.scored.fetch_add(1, AtomicOrdering::Relaxed);
            self.inner.score(doc_id, term_freq, field_length)
        }

        fn boost(&self) -> f32 {
            self.inner.boost()
        }

        fn set_boost(&mut self, boost: f32) {
            self.inner.set_boost(boost);
        }

        fn max_score(&self) -> f32 {
            self.inner.max_score()
        }

        fn block_max_score_at(&self, doc_id: u64) -> f32 {
            self.inner.block_max_score_at(doc_id)
        }

        fn current_block_max_score(&self, doc_id: u64) -> f32 {
            self.inner.current_block_max_score(doc_id)
        }

        fn next_block_boundary(&self, doc_id: u64) -> Option<u64> {
            self.inner.next_block_boundary(doc_id)
        }

        fn max_score_between(&self, from: u64, to: u64) -> f32 {
            self.starts.lock().unwrap().push(from);
            self.inner.max_score_between(from, to)
        }

        fn name(&self) -> &'static str {
            "CountingScorer"
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// Issue #2036: under a `minimum_should_match` of 3 over 3 clauses, the
    /// first clause, on 40,000 documents, is read only on the 400 that the
    /// other two hold, with or without a floor: `minimum - 1` clauses are
    /// non-essential whatever their bounds. Its bound, 10, is above any
    /// score of a match (1.2), so that the bounds alone would make it the
    /// only essential clause once the top 1 has a floor, and every clause
    /// is essential without one. The 400 candidates are more than one read
    /// of a clause takes, so that the floor comes while they are read.
    #[test]
    fn a_minimum_should_match_leaves_its_costliest_clauses_non_essential() {
        let rare: Vec<u64> = (0..40_000).step_by(100).collect();
        let first = TableScorer {
            scores: (0..40_000u64)
                .map(|d| if d.is_multiple_of(100) { 1.0 } else { 10.0 })
                .collect(),
            docs: (0..40_000).collect(),
            blocked: false,
        };
        let low = TableScorer {
            scores: vec![0.1; rare.len()],
            docs: rare.clone(),
            blocked: false,
        };
        let case = [first, low.clone(), low];
        for threshold in [None, Some(u64::MAX)] {
            let scored = Arc::new(AtomicUsize::new(0));
            let clauses = case
                .iter()
                .enumerate()
                .map(|(i, clause)| {
                    let scorer: Box<dyn Scorer> = if i == 0 {
                        Box::new(CountingScorer {
                            inner: clause.clone(),
                            scored: Arc::clone(&scored),
                            starts: Arc::default(),
                        })
                    } else {
                        Box::new(clause.clone())
                    };
                    (scorer, clause.docs.clone())
                })
                .collect();
            let executor = executor_with_minimum(clauses, 3, 1.0);
            let collector = || TopDocsCollector::new(1).with_total_hits_threshold(threshold);
            let actual = executor.run(collector(), None).unwrap();
            let expected = counted_exhaustive(&case, 3, 1.0, collector());
            let hits = |c: &TopDocsCollector| -> Vec<(u64, u32)> {
                c.results()
                    .iter()
                    .map(|h| (h.doc_id, h.score.to_bits()))
                    .collect()
            };
            assert_eq!(hits(&actual), hits(&expected), "threshold {threshold:?}");
            let scored = scored.load(AtomicOrdering::Relaxed);
            assert!(
                scored <= rare.len(),
                "threshold {threshold:?}: the first clause scored {scored} documents"
            );
        }
    }

    /// Issue #2036: without a floor, under a `minimum_should_match` of 3
    /// over 3 clauses, a candidate that the second costliest clause does
    /// not hold is dropped before the costliest is read: it can no longer
    /// match 3. The rare clause holds every 200th of 4,000 documents, the
    /// second every 400th and two more in every 200, so that the costliest
    /// clause is read on the 10 documents they share only, not on the 20 the
    /// rare one holds.
    #[test]
    fn a_candidate_that_cannot_match_the_minimum_is_dropped_before_the_rest_is_read() {
        let every = |step: usize| -> Vec<u64> { (0..4_000).step_by(step).collect() };
        let table = |docs: Vec<u64>| TableScorer {
            scores: vec![0.5; docs.len()],
            docs,
            blocked: true,
        };
        // The second clause holds more documents than the rare one, so that
        // it is non-essential with the first.
        let second: Vec<u64> = (0..4_000u64)
            .filter(|d| d.is_multiple_of(400) || d % 200 == 7 || d % 200 == 9)
            .collect();
        let case = [table(every(1)), table(second), table(every(200))];
        let shared = 10;
        for (k, threshold) in [(1, Some(u64::MAX)), (1_000_000, None)] {
            let scored = Arc::new(AtomicUsize::new(0));
            let clauses = case
                .iter()
                .enumerate()
                .map(|(i, clause)| {
                    let scorer: Box<dyn Scorer> = if i == 0 {
                        Box::new(CountingScorer {
                            inner: clause.clone(),
                            scored: Arc::clone(&scored),
                            starts: Arc::default(),
                        })
                    } else {
                        Box::new(clause.clone())
                    };
                    (scorer, clause.docs.clone())
                })
                .collect();
            let executor = executor_with_minimum(clauses, 3, 1.0);
            let collector = || TopDocsCollector::new(k).with_total_hits_threshold(threshold);
            let actual = executor.run(collector(), None).unwrap();
            let expected = counted_exhaustive(&case, 3, 1.0, collector());
            assert_eq!(actual.total_hits(), shared as u64, "top {k}");
            assert_eq!(expected.total_hits(), shared as u64, "top {k}");
            let scored = scored.load(AtomicOrdering::Relaxed);
            assert!(
                scored <= shared,
                "top {k}: the costliest clause scored {scored} documents"
            );
        }
    }

    /// Issue #2036: in a segment where fewer clauses match anything than a
    /// document must match, the executor collects nothing, though a document
    /// matches every clause that does, as `BooleanQuery::build_matcher`
    /// gives such a segment no matcher. It does not split such clauses at
    /// all: a minimum far above them would leave more non-essential clauses
    /// than there are.
    #[test]
    fn too_few_clauses_with_matches_collect_nothing() {
        let some = TableScorer {
            docs: vec![1, 2, 3],
            scores: vec![1.0; 3],
            blocked: true,
        };
        let none = TableScorer {
            docs: Vec::new(),
            scores: Vec::new(),
            blocked: true,
        };
        let case = [some.clone(), some, none];
        let threshold = Some(u64::MAX);
        let collector = || TopDocsCollector::new(10).with_total_hits_threshold(threshold);
        let two = counted_executor(&case, 2, 1.0)
            .run(collector(), None)
            .unwrap();
        assert_eq!(two.total_hits(), 3, "two of the three clauses");
        let three = counted_executor(&case, 3, 1.0)
            .run(collector(), None)
            .unwrap();
        assert_eq!(three.total_hits(), 0, "three of the three clauses");
        assert!(three.results().is_empty());
        let ten = counted_executor(&case, 10, 1.0)
            .run(collector(), None)
            .unwrap();
        assert_eq!(ten.total_hits(), 0, "ten of the three clauses");
    }

    /// Issue #2024: the pruning raises sums of bounds by more than the
    /// rounding of an `f32` sum can add ([`MaxScore::margin`]). Document
    /// 10,000 scores 2^24 and 1.5 four times: each `f32` addition rounds up
    /// by 0.5, so the sum is 16,777,224, though its exact sum, and its
    /// clauses' bounds', is 16,777,222, the score of document 0, which the
    /// top 1 holds by then. Compared without the margin, the bounds could not
    /// pass that floor and the better document would be lost.
    #[test]
    fn the_margin_keeps_a_document_its_rounding_lifts() {
        let unblocked = |docs: Vec<u64>, scores: Vec<f32>| TableScorer {
            docs,
            scores,
            blocked: false,
        };
        let far = 10_000;
        let mut case = vec![unblocked(vec![far], vec![16_777_216.0])];
        for _ in 0..4 {
            case.push(unblocked(vec![far], vec![1.5]));
        }
        case.push(unblocked(vec![0], vec![16_777_222.0]));
        let rounded = [1.5_f32; 4]
            .iter()
            .fold(16_777_216.0_f32, |sum, &s| sum + s);
        assert_eq!(rounded, 16_777_224.0, "the f32 sum rounds up");

        let collector = || TopDocsCollector::new(1);
        let expected = exhaustive(&case, 1.0, collector());
        let actual = table_executor(&case, 1.0).run(collector(), None).unwrap();
        let hits = |c: &TopDocsCollector| -> Vec<(u64, f32)> {
            c.results().iter().map(|h| (h.doc_id, h.score)).collect()
        };
        assert_eq!(hits(&expected), vec![(far, 16_777_224.0)]);
        assert_eq!(hits(&actual), hits(&expected));
    }

    /// Issue #2034: a `Should` clause is required only while a candidate
    /// cannot pass the floor without it, counting every `Must` clause's
    /// bound, not only the lead's. `a` leads (it ties `b` on cost and comes
    /// first) and scores 1 on documents 0 to 127 and 200 to 203; `b` scores
    /// 10 on document 0, 12 on document 200 and 0.1 on the others; `c`
    /// scores 1 on documents 0 and 201 only. The first batch of `a` fills
    /// the top 1 with document 0 (12); from document 200 on, the floor is
    /// 12, and document 200 scores 13 without `c`: with `a`'s bound alone,
    /// `c` would be required and document 200 lost.
    #[test]
    fn a_should_clause_is_required_by_every_must_clause_bound() {
        let docs: Vec<u64> = (0..128).chain(200..204).collect();
        let scored = |f: &dyn Fn(u64) -> f32| docs.iter().map(|&d| f(d)).collect();
        let blocked = |docs: Vec<u64>, scores: Vec<f32>| TableScorer {
            docs,
            scores,
            blocked: true,
        };
        let a = blocked(docs.clone(), scored(&|_| 1.0));
        let b = blocked(
            docs.clone(),
            scored(&|d| match d {
                0 => 10.0,
                200 => 12.0,
                _ => 0.1,
            }),
        );
        let c = blocked(vec![0, 201], vec![1.0, 1.0]);
        let case = [a, b, c];
        let musts = [true, true, false];
        let collector = || TopDocsCollector::new(1);
        let expected = exhaustive_with_musts(&case, &musts, 1.0, collector());
        let actual = table_executor_with_musts(&case, &musts, 1.0)
            .run(collector(), None)
            .unwrap();
        let hits = |c: &TopDocsCollector| -> Vec<(u64, f32)> {
            c.results().iter().map(|h| (h.doc_id, h.score)).collect()
        };
        assert_eq!(hits(&expected), vec![(200, 13.0)]);
        assert_eq!(hits(&actual), hits(&expected));
    }

    /// Issue #2024: an expired deadline stops the search at its first check,
    /// with an error, or with what it collected when the search keeps
    /// partial results.
    #[test]
    fn a_deadline_stops_the_search() {
        use std::time::Duration;

        let (executor, _) = probe_executor(&two_lists());
        let expired = Interrupt::after(Duration::ZERO, "a limit");
        match executor.run(TopDocsCollector::new(3), Some(&expired)) {
            Ok(top) => panic!("{} hits, not an error", top.results().len()),
            Err(error) => assert!(
                matches!(error, crate::error::LaurusError::DeadlineExceeded(_)),
                "{error:?}"
            ),
        }

        let (executor, _) = probe_executor(&two_lists());
        let partial = Interrupt::never()
            .partial_results_after(Duration::ZERO, "a partial limit")
            .for_partial_results();
        let top = executor
            .run(TopDocsCollector::new(3), Some(&partial))
            .unwrap();
        assert!(top.results().is_empty(), "cut at its first check");
    }

    /// An executor over the clauses of a case, the ones `musts` marks `Must`
    /// clauses, of which a document must match `minimum` `Should` clauses,
    /// the ones `constant` marks scored by a [`ConstantScorer`] of their
    /// score, as a multi-term query that scores by a constant is (Issue
    /// #2042), and the others by their [`TableScorer`].
    fn constant_executor(
        case: &[TableScorer],
        constant: &[bool],
        musts: &[bool],
        minimum: usize,
        boost: f32,
    ) -> MaxScoreExecutor {
        let clauses = case
            .iter()
            .zip(constant)
            .map(|(clause, &constant)| {
                let scorer: Box<dyn Scorer> = if constant {
                    let score = clause.scores.first().copied().unwrap_or(1.0);
                    Box::new(ConstantScorer::with_boost(1.0, score))
                } else {
                    Box::new(clause.clone())
                };
                (scorer, clause.docs.clone())
            })
            .collect();
        executor_of(given(clauses, musts), minimum, boost)
    }

    /// Issue #2042: with clauses that score by a constant, scored by a real
    /// [`ConstantScorer`], which the executor keeps as
    /// [`LeafScorer::Constant`], the executor returns what an exhaustive
    /// search returns, to the bit: `Should` clauses alone, under a
    /// `minimum_should_match` of 2 or not, and one `Must` clause with them,
    /// which is a constant clause in about half the cases. In each case a
    /// third of the clauses, and at least one, score a constant of 0, 0.3,
    /// 0.5, 1 or 2.5 on every document they hold, as a prefix boosted by it
    /// does; 0.5 and 1 tie with the scores of the cases of ties.
    #[test]
    fn with_constant_clauses_the_top_k_and_scores_equal_an_exhaustive_search() {
        let mut cases = Cases(2042);
        let mut constants = 0;
        let mut constant_musts = 0;
        let mut pruned = 0;
        let mut tied = 0;
        for n in 0..200 {
            let mut case = cases.case();
            let clauses = case.len();
            let mut constant: Vec<bool> = (0..clauses).map(|_| cases.below(3) == 0).collect();
            constant[cases.below(clauses as u64) as usize] = true;
            for (clause, _) in case.iter_mut().zip(&constant).filter(|(_, c)| **c) {
                let score = [0.0, 0.3, 0.5, 1.0, 2.5][cases.below(5) as usize];
                clause.scores.iter_mut().for_each(|s| *s = score);
                clause.blocked = false;
                constants += 1;
            }
            let must = if cases.below(2) == 0 {
                constant.iter().position(|&c| c).unwrap()
            } else {
                cases.below(clauses as u64) as usize
            };
            constant_musts += usize::from(constant[must]);
            let mut one_must = vec![false; clauses];
            one_must[must] = true;
            let shoulds = vec![false; clauses];
            let boost = [1.0, 0.0, 2.5][n % 3];
            for (musts, minimum) in [(&shoulds, 0), (&shoulds, 2), (&one_must, 0)] {
                let matches = if minimum > 0 {
                    counted_exhaustive(
                        &case,
                        minimum,
                        boost,
                        TopDocsCollector::new(1).with_total_hits_threshold(Some(u64::MAX)),
                    )
                    .total_hits()
                } else {
                    matching_docs(&case, musts).len() as u64
                };
                for k in [1, 5, 20, 1_000] {
                    for threshold in [None, Some(30), Some(u64::MAX)] {
                        let collector =
                            || TopDocsCollector::new(k).with_total_hits_threshold(threshold);
                        let expected = if minimum > 0 {
                            counted_exhaustive(&case, minimum, boost, collector())
                        } else {
                            exhaustive_with_musts(&case, musts, boost, collector())
                        };
                        let executor = constant_executor(&case, &constant, musts, minimum, boost);
                        // The executor holds the clauses that match something.
                        let held = case
                            .iter()
                            .zip(&constant)
                            .filter(|(c, _)| !c.docs.is_empty());
                        for (clause, (_, &constant)) in executor.clauses.iter().zip(held) {
                            assert_eq!(
                                matches!(clause.scorer, LeafScorer::Constant(_)),
                                constant,
                                "case {n}: the scorer of a clause"
                            );
                        }
                        let actual = executor.run(collector(), None).unwrap();
                        let hits = |c: &TopDocsCollector| -> Vec<(u64, u32)> {
                            c.results()
                                .iter()
                                .map(|h| (h.doc_id, h.score.to_bits()))
                                .collect()
                        };
                        let at = format!(
                            "case {n}, constant {constant:?}, musts {musts:?}, minimum \
                             {minimum}, top {k}, threshold {threshold:?}"
                        );
                        let want = hits(&expected);
                        assert_eq!(hits(&actual), want, "hits of {at}");
                        if threshold == Some(u64::MAX) {
                            assert_eq!(actual.total_hits(), matches, "total of {at}");
                        }
                        if actual.total_hits() < matches {
                            pruned += 1;
                        }
                        if want.windows(2).any(|w| w[0].1 == w[1].1) {
                            tied += 1;
                        }
                    }
                }
            }
        }
        // The cases do what they are for: many constant clauses, constant
        // `Must` clauses, searches that skip matches, and ties in the top k.
        assert!(constants >= 300, "{constants} constant clauses");
        assert!(
            constant_musts >= 80,
            "{constant_musts} constant Must clauses"
        );
        assert!(pruned > 1_000, "{pruned} pruned searches");
        assert!(tied >= 1_000, "{tied} top k with ties");
    }

    /// Issue #2042: once the top 3 has a floor above the bound of a clause
    /// that scores 0.1 on each of 40,000 documents, as a prefix boosted by
    /// 0.1 does, that clause is read only on the documents of the other, a
    /// rare one that scores 1 on 400. The 400 candidates are more than one
    /// read of a clause takes, so that the floor comes while they are read;
    /// without a floor, the constant clause is read on every document.
    #[test]
    fn a_constant_clause_under_the_floor_is_read_only_on_the_other_candidates() {
        let rare: Vec<u64> = (0..40_000).step_by(100).collect();
        let constant = TableScorer {
            scores: vec![0.1; 40_000],
            docs: (0..40_000).collect(),
            blocked: false,
        };
        let term = TableScorer {
            scores: vec![1.0; rare.len()],
            docs: rare.clone(),
            blocked: false,
        };
        let case = [constant, term];
        for threshold in [None, Some(u64::MAX)] {
            let scored = Arc::new(AtomicUsize::new(0));
            let clauses = case
                .iter()
                .enumerate()
                .map(|(i, clause)| {
                    let scorer: Box<dyn Scorer> = if i == 0 {
                        Box::new(CountingScorer {
                            inner: clause.clone(),
                            scored: Arc::clone(&scored),
                            starts: Arc::default(),
                        })
                    } else {
                        Box::new(clause.clone())
                    };
                    (scorer, clause.docs.clone())
                })
                .collect();
            let collector = || TopDocsCollector::new(3).with_total_hits_threshold(threshold);
            let actual = executor(clauses, 1.0).run(collector(), None).unwrap();
            let expected = exhaustive(&case, 1.0, collector());
            let hits = |c: &TopDocsCollector| -> Vec<(u64, u32)> {
                c.results()
                    .iter()
                    .map(|h| (h.doc_id, h.score.to_bits()))
                    .collect()
            };
            assert_eq!(hits(&actual), hits(&expected), "threshold {threshold:?}");
            let scored = scored.load(AtomicOrdering::Relaxed);
            if threshold.is_none() {
                assert!(
                    scored <= rare.len() + FIRST_WINDOW as usize,
                    "the constant clause scored {scored} documents under a floor"
                );
            } else {
                assert_eq!(scored, 40_000, "an exact total reads every document");
            }
        }
    }

    /// Issue #2047: no `f32` sum of scores, added in any order and times
    /// the boost, exceeds [`ceiling`] of their `f64` sum and the
    /// number of them above 0, which is the score itself for up to two:
    /// sets of 1 to 40 values over 40 binary orders of magnitude, an eighth
    /// of them 0, each added in 8 orders, and `2^24` with four times `1.5`,
    /// whose `f32` sum rounds up to `2^24 + 8` from `2^24` on, though the
    /// exact one, `2^24 + 6`, is a `f32`, and pairs over 30 octaves apart,
    /// whose `f64` sum is not exact.
    #[test]
    fn the_ceiling_bounds_every_f32_sum_of_scores_within_the_bounds() {
        let mut cases = Cases(2047);
        let mut sets = vec![
            vec![16_777_216.0_f32, 1.5, 1.5, 1.5, 1.5],
            vec![1.0, 3.0e-10],
            vec![7.0e-11, 5.0],
        ];
        for _ in 0..2_000 {
            let len = 1 + cases.below(40) as usize;
            let set = (0..len)
                .map(|_| {
                    if cases.below(8) == 0 {
                        return 0.0;
                    }
                    let exponent = (cases.below(40) + 107) as u32;
                    let mantissa = cases.below(1 << 23) as u32;
                    f32::from_bits((exponent << 23) | mantissa)
                })
                .collect();
            sets.push(set);
        }
        let (mut lifted, mut wide_pairs) = (0, 0);
        for boost in [1.0_f32, 0.7, 2.5, 0.0] {
            for set in &sets {
                let sum: f64 = set.iter().map(|&v| f64::from(v)).sum();
                let terms = set.iter().filter(|&&v| v > 0.0).count();
                let ceiling = ceiling(sum, terms, margin_for(terms), boost);
                let mut order = set.clone();
                for round in 0..8 {
                    if round > 0 {
                        for i in (1..order.len()).rev() {
                            order.swap(i, cases.below(i as u64 + 1) as usize);
                        }
                    }
                    let score = order.iter().fold(0.0_f32, |s, &v| s + v) * boost;
                    assert!(
                        score <= ceiling,
                        "{order:?} times {boost} scores {score}, above {ceiling}"
                    );
                    if terms <= 2 {
                        assert_eq!(score, ceiling, "{order:?} times {boost}");
                    }
                    if boost == 1.0 && score > sum as f32 {
                        lifted += 1;
                    }
                }
                if let [a, b] = set[..]
                    && a > 0.0
                    && b > 0.0
                    && (a.log2() - b.log2()).abs() > 30.0
                {
                    wide_pairs += 1;
                }
            }
        }
        // The sets do what they are for: sums that round above their exact
        // value, and pairs whose `f64` sum is not exact.
        assert!(lifted >= 100, "{lifted} sums rounded above the exact one");
        assert!(wide_pairs >= 8, "{wide_pairs} pairs 30 octaves apart");
    }

    /// Issue #2047: a clause whose bound can only tie the floor is not read.
    /// A constant clause scores 1 on 40,000 documents, as a prefix does, and
    /// a rare one 1 on three of them: the top 10 holds the rare documents
    /// and seven that only the constant clause matches, so the floor is
    /// the constant clause's bound, which lifts no document past it. The
    /// constant clause is then read only on the rare documents, and the
    /// search ends once the rare clause ran out, before the documents after
    /// it are bounded; with an exact total, every document is read. Both
    /// clauses bound blocks of documents too, as terms do, or neither does,
    /// as a prefix does not.
    #[test]
    fn a_clause_that_can_only_tie_the_floor_is_not_read() {
        let rare = vec![5_000, 12_000, 20_000];
        for blocked in [false, true] {
            let constant = TableScorer {
                scores: vec![1.0; 40_000],
                docs: (0..40_000).collect(),
                blocked,
            };
            let term = TableScorer {
                scores: vec![1.0; rare.len()],
                docs: rare.clone(),
                blocked,
            };
            let case = [constant, term];
            for (boost, threshold) in [1.0, 2.5]
                .into_iter()
                .flat_map(|boost| [None, Some(u64::MAX)].map(|t| (boost, t)))
            {
                let scored = Arc::new(AtomicUsize::new(0));
                let starts: Arc<Mutex<Vec<u64>>> = Arc::default();
                let clauses = case
                    .iter()
                    .enumerate()
                    .map(|(i, clause)| {
                        let scorer: Box<dyn Scorer> = if i == 0 {
                            Box::new(CountingScorer {
                                inner: clause.clone(),
                                scored: Arc::clone(&scored),
                                starts: Arc::clone(&starts),
                            })
                        } else {
                            Box::new(clause.clone())
                        };
                        (scorer, clause.docs.clone())
                    })
                    .collect();
                let collector = || TopDocsCollector::new(10).with_total_hits_threshold(threshold);
                let actual = executor(clauses, boost).run(collector(), None).unwrap();
                let expected = exhaustive(&case, boost, collector());
                let hits = |c: &TopDocsCollector| -> Vec<(u64, u32)> {
                    c.results()
                        .iter()
                        .map(|h| (h.doc_id, h.score.to_bits()))
                        .collect()
                };
                let at = format!("blocked {blocked}, boost {boost}, threshold {threshold:?}");
                assert_eq!(hits(&actual), hits(&expected), "{at}");
                let scored = scored.load(AtomicOrdering::Relaxed);
                let furthest = starts.lock().unwrap().iter().copied().max().unwrap_or(0);
                if threshold.is_none() {
                    assert!(
                        scored <= rare.len() + FIRST_WINDOW as usize,
                        "{at}: the constant clause scored {scored} documents at the floor"
                    );
                    assert!(
                        furthest < 20_000 + MAX_WINDOW as u64,
                        "{at}: a window from document {furthest} was bounded"
                    );
                } else {
                    assert_eq!(scored, 40_000, "{at}: an exact total reads every document");
                }
            }
        }
    }

    /// Issue #2047: the search ends once no clause left can lift a document
    /// past the floor, though they have documents left. Two clauses score 1
    /// on the same 40,000 documents and bound blocks of them, as terms do:
    /// the top 10 holds documents that score 2, which no document after
    /// them can pass, so the search ends after the first window rather than
    /// bounding the clauses window by window to their end.
    #[test]
    fn the_search_ends_once_no_clause_left_can_pass_the_floor() {
        let both = TableScorer {
            scores: vec![1.0; 40_000],
            docs: (0..40_000).collect(),
            blocked: true,
        };
        let case = [both.clone(), both];
        for boost in [1.0, 2.5] {
            let scored = Arc::new(AtomicUsize::new(0));
            let starts: Arc<Mutex<Vec<u64>>> = Arc::default();
            let clauses = case
                .iter()
                .map(|clause| {
                    let scorer: Box<dyn Scorer> = Box::new(CountingScorer {
                        inner: clause.clone(),
                        scored: Arc::clone(&scored),
                        starts: Arc::clone(&starts),
                    });
                    (scorer, clause.docs.clone())
                })
                .collect();
            let collector = || TopDocsCollector::new(10);
            let actual = executor(clauses, boost).run(collector(), None).unwrap();
            let expected = exhaustive(&case, boost, collector());
            let hits = |c: &TopDocsCollector| -> Vec<(u64, u32)> {
                c.results()
                    .iter()
                    .map(|h| (h.doc_id, h.score.to_bits()))
                    .collect()
            };
            assert_eq!(hits(&actual), hits(&expected), "boost {boost}");
            let scored = scored.load(AtomicOrdering::Relaxed);
            let furthest = starts.lock().unwrap().iter().copied().max().unwrap_or(0);
            assert!(
                scored <= 2 * FIRST_WINDOW as usize,
                "boost {boost}: {scored} documents scored"
            );
            assert!(
                furthest <= FIRST_WINDOW + MAX_WINDOW as u64,
                "boost {boost}: a window from document {furthest} was bounded"
            );
        }
    }

    /// Issue #2131: [`highest_score`] of some bounds is the score of a document
    /// that reaches them all, and no lower than that of one that stays below
    /// some, or matches fewer of the clauses, however many there are: 2,000
    /// sets of 1 to 12 bounds over 12 binary orders of magnitude, with 8 sets
    /// of scores within each.
    #[test]
    fn the_highest_score_is_reached_and_not_passed() {
        let mut cases = Cases(2131);
        let mut under_the_ceiling = 0;
        for round in 0..2_000 {
            let boost = [1.0_f32, 0.7, 2.5, 0.0][round % 4];
            let score_of = |scores: &[f32]| scores.iter().fold(0.0_f32, |s, &v| s + v) * boost;
            let bounds: Vec<f32> = (0..1 + cases.below(12))
                .map(|_| {
                    let exponent = (cases.below(12) + 120) as u32;
                    f32::from_bits((exponent << 23) | cases.below(1 << 23) as u32)
                })
                .collect();
            let highest = highest_score(bounds.iter().copied(), boost);
            assert_eq!(highest, score_of(&bounds), "{bounds:?} times {boost}");
            for _ in 0..8 {
                let within = |&bound: &f32| match cases.below(3) {
                    0 => 0.0,
                    1 => bound,
                    _ => bound * (cases.below(1_000) as f32 / 1_000.0),
                };
                let scores: Vec<f32> = bounds.iter().map(within).collect();
                let score = score_of(&scores);
                assert!(score <= highest, "{scores:?} of {bounds:?} times {boost}");
            }
            let sum = bounds.iter().map(|&v| f64::from(v)).sum();
            let ceiling = ceiling(sum, bounds.len(), margin_for(bounds.len()), boost);
            assert!(highest <= ceiling, "{bounds:?} times {boost}");
            under_the_ceiling += usize::from(highest < ceiling);
        }
        assert!(under_the_ceiling >= 1_000, "{under_the_ceiling}");
    }

    /// Issue #2131: a search of clauses that each score a constant, as prefixes
    /// do, ends once the top k hold documents that match them all, however many
    /// they are. All match 40,000 documents but for the first 1,000 of them, which
    /// only the first clause matches, or all but the last: those set a floor that
    /// the next ones raise to the highest score. The clauses stand alone, with a
    /// `Must` clause among them, under a `minimum_should_match`, and beside a
    /// filter, walked or in windows, and bound blocks or not.
    #[test]
    fn a_search_of_constant_clauses_ends_once_the_top_k_match_them_all() {
        const FROM: u64 = 1_000;
        for (n, first, blocked) in [(2, 1), (3, 1), (3, 2), (4, 3), (7, 1)]
            .into_iter()
            .flat_map(|(n, first)| [(n, first, false), (n, first, true)])
        {
            for (boost, form) in [1.0_f32, 0.7].into_iter().flat_map(|boost| {
                ["should", "must", "minimum", "windows", "walk"].map(|f| (boost, f))
            }) {
                let scored = Arc::new(AtomicUsize::new(0));
                let starts: Arc<Mutex<Vec<u64>>> = Arc::default();
                let clauses = (0..n).map(|i| {
                    let docs: Vec<u64> = (if i < first { 0 } else { FROM }..40_000).collect();
                    let inner = TableScorer {
                        scores: vec![0.1 * (i + 1) as f32; docs.len()],
                        docs: docs.clone(),
                        blocked,
                    };
                    let scorer: Box<dyn Scorer> = Box::new(CountingScorer {
                        inner,
                        scored: Arc::clone(&scored),
                        starts: Arc::clone(&starts),
                    });
                    (scorer, docs)
                });
                let clauses = clauses.collect();
                let mut musts = vec![false; n];
                musts[0] = form == "must";
                let clauses = given(clauses, &musts);
                let all: Vec<u64> = (0..40_000).collect();
                let executor = match form {
                    "minimum" => executor_of(clauses, 2, boost),
                    "windows" | "walk" => {
                        executor_beside(&all, form == "walk", clauses, boost).unwrap()
                    }
                    _ => executor_of(clauses, 0, boost),
                };
                let top = executor.run(TopDocsCollector::new(10), None).unwrap();
                let sum = (0..n).fold(0.0_f32, |sum, i| sum + 0.1 * (i + 1) as f32);
                let expected: Vec<(u64, u32)> = (FROM..FROM + 10)
                    .map(|doc| (doc, (sum * boost).to_bits()))
                    .collect();
                let at = format!(
                    "{form}, {first} of {n} clauses first, blocked {blocked}, boost {boost}"
                );
                assert_eq!(hit_bits(&top), expected, "{at}");
                let scored = scored.load(AtomicOrdering::Relaxed);
                let most = n * (FROM as usize + 2 * MAX_WINDOW);
                assert!(scored <= most, "{at}: {scored} scores");
                let furthest = starts.lock().unwrap().iter().copied().max().unwrap_or(0);
                assert!(
                    furthest <= FROM + 2 * MAX_WINDOW as u64,
                    "{at}: a window from document {furthest} was bounded"
                );
            }
        }
    }

    // ---- `MustNot` clauses, Issue #2127 -----------------------------------

    /// An exhaustive search of a case, the clauses `musts` marks `Must`
    /// clauses, of which a document must match `minimum`, without the
    /// documents of `excluded`, as `BooleanScorer` scores it (see
    /// [`exhaustive_with_musts`]).
    fn exhaustive_without<C: Collector>(
        case: &[TableScorer],
        musts: &[bool],
        minimum: usize,
        excluded: &HashSet<u64>,
        boost: f32,
        mut collector: C,
    ) -> C {
        for doc in matching_docs(case, musts) {
            let mut score = 0.0_f32;
            let mut matched = 0;
            for clause in case {
                if let Ok(i) = clause.docs.binary_search(&doc) {
                    score += clause.scores[i];
                    matched += 1;
                }
            }
            if matched >= minimum && !excluded.contains(&doc) {
                collector.collect(doc, score * boost).unwrap();
            }
        }
        collector
    }

    /// The hits of a search: doc ids and the bits of their scores.
    fn hit_bits(collector: &TopDocsCollector) -> Vec<(u64, u32)> {
        collector
            .results()
            .iter()
            .map(|hit| (hit.doc_id, hit.score.to_bits()))
            .collect()
    }

    /// Issue #2127: with one to three `MustNot` clauses, the executor returns
    /// what an exhaustive search returns: the documents that no `MustNot`
    /// clause matches, in the same order, with the same scores to the bit,
    /// over `Should` clauses alone, under a `minimum_should_match` of 2 or
    /// not, over one `Must` clause with them, and over a lone clause of
    /// either kind. The clauses exclude from none to all of the matches, and
    /// documents that nothing matches too; some match nothing.
    #[test]
    fn with_must_not_clauses_the_top_k_and_scores_equal_an_exhaustive_search() {
        let mut cases = Cases(2127);
        let mut lone = 0;
        let mut required = 0;
        let mut counted = 0;
        let mut dropped = 0;
        let mut none_left = 0;
        let mut pruned = 0;
        let mut tied = 0;
        for n in 0..240 {
            let mut case = cases.case();
            if cases.below(4) == 0 {
                case.truncate(1);
                lone += 1;
            }
            let mut musts = vec![false; case.len()];
            let mut minimum = 0;
            match cases.below(3) {
                0 => {
                    musts[cases.below(case.len() as u64) as usize] = true;
                    required += 1;
                }
                1 if case.len() > 1 => {
                    minimum = 2;
                    counted += 1;
                }
                _ => {}
            }
            // Of eight documents, how many are excluded.
            let share = [0, 1, 4, 7, 8][n % 5];
            let matching = matching_docs(&case, &musts);
            let mut lists = vec![Vec::new(); 1 + cases.below(3) as usize];
            let end = matching.last().map_or(0, |&doc| doc + 200);
            for doc in 0..end {
                let matches = matching.binary_search(&doc).is_ok();
                if cases.below(8) < if matches { share } else { 1 } {
                    let list = cases.below(lists.len() as u64) as usize;
                    lists[list].push(doc);
                    if cases.below(4) == 0 && list > 0 {
                        lists[0].push(doc);
                    }
                }
            }
            let excluded: HashSet<u64> = lists.iter().flatten().copied().collect();
            let boost = [1.0, 0.7, 2.5][n % 3];
            let count_all = || TopDocsCollector::new(1).with_total_hits_threshold(Some(u64::MAX));
            let of = |excluded: &HashSet<u64>| {
                exhaustive_without(&case, &musts, minimum, excluded, boost, count_all())
                    .total_hits()
            };
            let (matches, all) = (of(&excluded), of(&HashSet::new()));
            dropped += all - matches;
            none_left += usize::from(all > 0 && matches == 0);
            for k in [1, 5, 20, 1_000] {
                for threshold in [None, Some(30), Some(u64::MAX)] {
                    let collector =
                        || TopDocsCollector::new(k).with_total_hits_threshold(threshold);
                    let expected =
                        exhaustive_without(&case, &musts, minimum, &excluded, boost, collector());
                    let clauses =
                        given(table_clauses(&case), &musts)
                            .into_iter()
                            .chain(lists.iter().map(|docs| {
                                let given = Given::excluded(docs.clone());
                                (Occur::MustNot, given)
                            }));
                    let actual = executor_of(clauses, minimum, boost)
                        .run(collector(), None)
                        .unwrap();
                    let at = format!(
                        "case {n}, musts {musts:?}, minimum {minimum}, {share} of 8 excluded, \
                         top {k}, threshold {threshold:?}"
                    );
                    let want = hit_bits(&expected);
                    assert_eq!(hit_bits(&actual), want, "hits of {at}");
                    let counted_first = (k as u64).max(threshold.unwrap_or(0)).min(matches);
                    if threshold == Some(u64::MAX) {
                        assert_eq!(actual.total_hits(), matches, "total of {at}");
                    } else {
                        assert!(actual.total_hits() >= counted_first, "total of {at}");
                    }
                    pruned += usize::from(actual.total_hits() < matches);
                    tied += usize::from(want.windows(2).any(|w| w[0].1 == w[1].1));
                }
            }
        }
        // The cases do what they are for: lone clauses, `Must` clauses,
        // counted ones, many documents excluded, searches with every match
        // excluded, searches that skip matches, and ties in the top k.
        assert!(lone >= 40, "{lone} lone clauses");
        assert!(required >= 50, "{required} Must clauses");
        assert!(counted >= 40, "{counted} counted cases");
        assert!(dropped > 10_000, "{dropped} matches excluded");
        assert!(none_left >= 30, "{none_left} cases with no match left");
        assert!(pruned > 300, "{pruned} pruned searches");
        assert!(tied >= 200, "{tied} top k with ties");
    }

    /// The clauses of the tests of when a `MustNot` clause is asked: one on
    /// every 40th of 40,000 documents that scores `score` of the document's
    /// index, and one on the same documents that scores 0.1, which counts
    /// the documents it scores, and is non-essential once there is a floor.
    fn asked_about(score: impl Fn(usize) -> f32) -> (Vec<TableScorer>, Arc<AtomicUsize>) {
        let docs: Vec<u64> = (0..40_000).step_by(40).collect();
        let table = |scores: Vec<f32>| TableScorer {
            docs: docs.clone(),
            scores,
            blocked: false,
        };
        let case = vec![
            table((0..docs.len()).map(score).collect()),
            table(vec![0.1; docs.len()]),
        ];
        (case, Arc::default())
    }

    /// The top `k` of [`asked_about`]'s clauses without `excluded`.
    fn ask(
        case: &[TableScorer],
        scored: &Arc<AtomicUsize>,
        excluded: &Given,
        k: usize,
    ) -> TopDocsCollector {
        let counting = CountingScorer {
            inner: case[1].clone(),
            scored: Arc::clone(scored),
            starts: Arc::default(),
        };
        let should = |clause: &TableScorer, scorer: Box<dyn Scorer>| {
            let given = Given::new(clause.docs.clone(), Some(scorer));
            (Occur::Should, given)
        };
        let clauses = [
            should(&case[0], Box::new(case[0].clone())),
            should(&case[1], Box::new(counting)),
            (Occur::MustNot, excluded.clone()),
        ];
        executor_of(clauses, 0, 1.0)
            .run(TopDocsCollector::new(k), None)
            .unwrap()
    }

    /// Issue #2127: a `MustNot` clause is asked only about a document whose
    /// score enters the top k, though the bounds let the others pass: here,
    /// every document scores 1.1, but the last, which scores 2.1 and keeps
    /// the search going. The excluded documents are the odd ones, so that
    /// each document asked about but the first, 0, moves the clause to it.
    #[test]
    fn a_must_not_clause_is_asked_last_about_documents_that_enter_the_top_k() {
        let (case, scored) = asked_about(|i| if i == 999 { 2.0 } else { 1.0 });
        let excluded = Given::excluded((1..40_000).step_by(2).collect());
        let top = ask(&case, &scored, &excluded, 10);
        let mut expected: Vec<u64> = (1..10).map(|i| i * 40).collect();
        expected.push(39_960);
        assert_eq!(excluded.moved(), expected, "the documents asked about");
        assert_eq!(top.results()[0].doc_id, 39_960);
        assert_eq!(
            scored.load(AtomicOrdering::Relaxed),
            1_000,
            "every candidate got as far as the non-essential clause"
        );
    }

    /// Issue #2127: once most of the documents asked about were excluded, the
    /// `MustNot` clause is asked before the non-essential clause is read,
    /// which then scores few of the candidates. Each document scores more
    /// than the ones before it, so that each enters the top 1, and 19 of 20
    /// are excluded; with none excluded, the non-essential clause scores
    /// every candidate.
    #[test]
    fn a_must_not_clause_that_excludes_most_documents_is_asked_first() {
        let (case, _) = asked_about(|i| 1.0 + i as f32 * 0.01);
        let most = case[0].docs.iter().enumerate().filter(|(i, _)| i % 20 != 0);
        let most: Vec<u64> = most.map(|(_, &doc)| doc).collect();
        let odd: Vec<u64> = (1..40_000).step_by(2).collect();
        for (docs, best) in [(most, 980 * 40), (odd, 999 * 40)] {
            let scored = Arc::new(AtomicUsize::new(0));
            let excluded = Given::excluded(docs.clone());
            let top = ask(&case, &scored, &excluded, 1);
            let without = docs.iter().copied().collect();
            let musts = [false; 2];
            let collector = TopDocsCollector::new(1);
            let expected = exhaustive_without(&case, &musts, 0, &without, 1.0, collector);
            assert_eq!(hit_bits(&top), hit_bits(&expected));
            assert_eq!(top.results()[0].doc_id, best);
            let scored = scored.load(AtomicOrdering::Relaxed);
            if best == 999 * 40 {
                assert_eq!(scored, 1_000, "none excluded");
            } else {
                // The first windows, before the first answers, and the ones
                // left.
                assert!(
                    scored <= FIRST_WINDOW as usize / 40 + 1 + BATCH + 50,
                    "most excluded: {scored} documents scored"
                );
            }
        }
    }

    /// Issue #2127: a candidate is asked about once, however many
    /// non-essential clauses are read after it, and not at all when the
    /// bounds drop it, once the `MustNot` clause is asked first too. Here
    /// every other document scores too little for the top 1, and each of the
    /// others more than the ones before it, with 19 of 20 of those excluded.
    #[test]
    fn a_must_not_clause_is_asked_once_about_a_candidate_the_bounds_let_pass() {
        let (case, _) = asked_about(|i| {
            if i % 2 == 0 {
                10.0 + i as f32 * 0.01
            } else {
                1.0
            }
        });
        let scored = [&case[0], &case[1], &case[1]].map(|clause| {
            let scorer: Box<dyn Scorer> = Box::new(clause.clone());
            (Occur::Should, Given::new(clause.docs.clone(), Some(scorer)))
        });
        let evens = (0..1_000).step_by(2);
        let excluded = evens.filter(|i| i % 40 != 0).map(|i| i * 40).collect();
        let excluded = (Occur::MustNot, Given::excluded(excluded));
        let executor = executor_of(scored.into_iter().chain([excluded]), 0, 1.0);
        let exclusion = Exclusion::new(executor.excluded, EveryDoc);
        let (clauses, boost) = (executor.clauses, executor.boost);
        let mut search = MaxScore::new(clauses, boost, executor.minimum, exclusion);
        let mut top = TopDocsCollector::new(1);
        search.run::<_, false>(&mut top, None).unwrap();
        assert_eq!(top.results()[0].doc_id, 960 * 40);
        let Exclusion {
            asked, excluded, ..
        } = search.exclusion;
        assert_eq!((asked, excluded), (500, 475));
    }

    /// Issue #2127: the documents asked about are mostly excluded from more
    /// than half of them on: not before any was asked about, nor at half.
    #[test]
    fn most_documents_are_excluded_from_more_than_half_on() {
        let excluded = PreComputedMatcher::new(vec![1, 3, 4]);
        let mut exclusion = Exclusion::new(vec![Box::new(excluded)], EveryDoc);
        assert!(!exclusion.excluded_most(), "none asked about");
        let mut most = Vec::new();
        for doc in 0..6 {
            assert_eq!(
                exclusion.excludes(doc).unwrap(),
                matches!(doc, 1 | 3 | 4),
                "doc {doc}"
            );
            most.push(exclusion.excluded_most());
        }
        // 0 of 1, 1 of 2, 1 of 3, 2 of 4, 3 of 5, 3 of 6.
        assert_eq!(most, [false, false, false, false, true, false]);
    }

    /// Issue #2127: a `MustNot` clause that cannot make its matcher makes
    /// the executor fail, rather than exclude nothing.
    #[test]
    fn a_must_not_clause_without_a_matcher_makes_no_executor() {
        for broken in [false, true] {
            let should = Given::new(vec![1, 2], Some(Box::new(ConstantScorer::new(1.0))));
            let must_not = Given {
                broken,
                ..Given::excluded(vec![1])
            };
            let clauses = [(Occur::Should, should), (Occur::MustNot, must_not)];
            match try_executor_of(clauses, 0, 1.0) {
                Ok(_) => assert!(!broken, "an executor without the broken clause"),
                Err(error) => {
                    assert!(broken, "{error}");
                    assert!(error.to_string().contains("a broken clause"), "{error}");
                }
            }
        }
    }

    /// Issue #2127: where no document can match, because a `Must` clause or
    /// all the clauses but fewer than the `minimum_should_match` match
    /// nothing, no clause makes a scorer, and no `MustNot` clause a matcher.
    /// Where one can, each clause that matches something makes a scorer, and
    /// the `MustNot` clause its matcher, told the most documents the clauses
    /// match: the `Must` clause's, or all but the `minimum - 1` costliest
    /// `Should` clauses'.
    #[test]
    fn a_must_not_clause_is_made_only_where_a_document_can_match() {
        use Occur::{Must, MustNot, Should};
        type Case<'a> = (&'a str, usize, &'a [(Occur, u64)], Option<u64>);
        // Each scored clause with the number of documents it matches, and
        // the lead cost the `MustNot` clause is told, or `None` when it is
        // not made.
        let cases: [Case; 9] = [
            (
                "shoulds",
                0,
                &[(Should, 5), (Should, 3), (Should, 9)],
                Some(17),
            ),
            ("a lone should", 0, &[(Should, 5)], Some(5)),
            (
                "two of three",
                2,
                &[(Should, 5), (Should, 3), (Should, 9)],
                Some(8),
            ),
            (
                "three of three",
                3,
                &[(Should, 5), (Should, 3), (Should, 9)],
                Some(3),
            ),
            ("an empty should", 0, &[(Should, 0), (Should, 3)], Some(3)),
            ("a must", 0, &[(Should, 3), (Must, 5)], Some(5)),
            ("an empty must", 0, &[(Should, 3), (Must, 0)], None),
            ("empty shoulds", 0, &[(Should, 0), (Should, 0)], None),
            ("two of one", 2, &[(Should, 5), (Should, 0)], None),
        ];
        for (name, minimum, scored, lead) in cases {
            let clauses: Vec<(Occur, Given)> = scored
                .iter()
                .map(|&(occur, docs)| {
                    let scorer = Box::new(ConstantScorer::new(1.0));
                    (occur, Given::new((0..docs).collect(), Some(scorer)))
                })
                .collect();
            let excluded = Given::excluded(vec![1]);
            let all = clauses.iter().cloned().chain([(MustNot, excluded.clone())]);
            let top = executor_of(all, minimum, 1.0)
                .run(TopDocsCollector::new(100), None)
                .unwrap();
            assert_eq!(top.total_hits() > 0, lead.is_some(), "{name}: hits");
            for (i, (_, clause)) in clauses.iter().enumerate() {
                let matches = !clause.docs.is_empty();
                assert_eq!(
                    clause.scored(),
                    matches && lead.is_some(),
                    "{name}: whether clause {i} made its scorer"
                );
            }
            assert_eq!(
                excluded.matchers(),
                usize::from(lead.is_some()),
                "{name}: the excluded clause's matchers"
            );
            assert_eq!(
                excluded.leads(),
                lead.into_iter().collect::<Vec<_>>(),
                "{name}: the lead cost the excluded clause is told"
            );
        }
    }

    /// Issue #2127: a deadline stops a search with a `MustNot` clause.
    #[test]
    fn a_deadline_stops_a_search_with_a_must_not_clause() {
        use std::time::Duration;

        let clause = || {
            let docs: Vec<u64> = (0..2_000).collect();
            Given::new(docs, Some(Box::new(ConstantScorer::new(1.0))))
        };
        let excluded = Given::excluded((0..1_999).collect());
        let clauses = [
            (Occur::Should, clause()),
            (Occur::Should, clause()),
            (Occur::MustNot, excluded),
        ];
        let expired = Interrupt::after(Duration::ZERO, "a limit");
        match executor_of(clauses, 0, 1.0).run(TopDocsCollector::new(3), Some(&expired)) {
            Ok(top) => panic!("{} hits, not an error", top.results().len()),
            Err(error) => assert!(
                matches!(error, crate::error::LaurusError::DeadlineExceeded(_)),
                "{error:?}"
            ),
        }
    }

    // ---- Beside a filter, Issue #2131 --------------------------------------

    /// Issue #2131: `Should` leaves alone, of which a document must match one,
    /// are eligible beside one `Filter` clause, and as the only scored clause
    /// of another Boolean, with `MustNot` clauses in either. The scores of two
    /// Booleans take one boost: two would round otherwise than their product.
    #[test]
    fn eligibility_takes_should_leaves_beside_a_filter() {
        let term = |t: &str| -> Box<dyn Query> { Box::new(TermQuery::new("text", t)) };
        let new = BooleanQueryBuilder::new;
        let either = || new().should(term("x")).should(term("y"));
        let around = |inner: BooleanQueryBuilder| new().must(Box::new(inner.build()));
        // The query, and whether its form has a Boolean around the scored one
        // and a filter, and the boost, or `None` when it is not eligible.
        type Expected = Option<(bool, bool, f32)>;
        let cases: Vec<(&str, BooleanQueryBuilder, Expected)> = vec![
            (
                "+(x y) #f",
                around(either()).filter(term("f")),
                Some((true, true, 1.0)),
            ),
            (
                "+(x y -z) #f",
                around(either().must_not(term("z"))).filter(term("f")),
                Some((true, true, 1.0)),
            ),
            (
                "+(x y) #f -z",
                around(either()).filter(term("f")).must_not(term("z")),
                Some((true, true, 1.0)),
            ),
            (
                "+(x y)~1 #f",
                around(either().minimum_should_match(1)).filter(term("f")),
                Some((true, true, 1.0)),
            ),
            (
                "+(x y)^2.5 #f",
                around(either().boost(2.5)).filter(term("f")),
                Some((true, true, 2.5)),
            ),
            (
                "(+(x y) #f)^0.5",
                around(either()).filter(term("f")).boost(0.5),
                Some((true, true, 0.5)),
            ),
            (
                "x y #f ~1",
                either().filter(term("f")).minimum_should_match(1),
                Some((false, true, 1.0)),
            ),
            ("+(x y)", around(either()), Some((true, false, 1.0))),
            (
                "+(x y) -z",
                around(either()).must_not(term("z")),
                Some((true, false, 1.0)),
            ),
            (
                "+(x y)~2 -z",
                around(either().minimum_should_match(2)).must_not(term("z")),
                Some((true, false, 1.0)),
            ),
            // Optional beside a filter.
            ("x y #f", either().filter(term("f")), None),
            (
                "x y #f ~2",
                either().filter(term("f")).minimum_should_match(2),
                None,
            ),
            (
                "+(x y)~2 #f",
                around(either().minimum_should_match(2)).filter(term("f")),
                None,
            ),
            (
                "(+(x y)^2.5 #f)^0.5",
                around(either().boost(2.5)).filter(term("f")).boost(0.5),
                None,
            ),
            (
                "(+(x y)^2.5)^0.5",
                around(either().boost(2.5)).boost(0.5),
                None,
            ),
            (
                "+(x y)^-1 #f",
                around(either().boost(-1.0)).filter(term("f")),
                None,
            ),
            (
                "(+(x y) #f)^-1",
                around(either()).filter(term("f")).boost(-1.0),
                None,
            ),
            (
                "+(x y)^NaN #f",
                around(either().boost(f32::NAN)).filter(term("f")),
                None,
            ),
            (
                "+(x y) #f #g",
                around(either()).filter(term("f")).filter(term("g")),
                None,
            ),
            ("+(x y #f)", around(either().filter(term("f"))), None),
            (
                "+(x y #f) #g",
                around(either().filter(term("f"))).filter(term("g")),
                None,
            ),
            ("+x #f", new().must(term("x")).filter(term("f")), None),
            (
                "+x y #f",
                new().must(term("x")).should(term("y")).filter(term("f")),
                None,
            ),
            (
                "+(+x y) #f",
                around(new().must(term("x")).should(term("y"))).filter(term("f")),
                None,
            ),
            (
                "+(+x y) -z",
                around(new().must(term("x")).should(term("y"))).must_not(term("z")),
                None,
            ),
            (
                "+(x) #f",
                around(new().should(term("x"))).filter(term("f")),
                None,
            ),
            (
                "+(x -y) #f",
                around(new().should(term("x")).must_not(term("y"))).filter(term("f")),
                None,
            ),
            (
                "+(x y) +z #f",
                around(either()).must(term("z")).filter(term("f")),
                None,
            ),
            (
                "+(x y) z #f",
                around(either()).should(term("z")).filter(term("f")),
                None,
            ),
            (
                "+(x y) #f ~1",
                around(either()).filter(term("f")).minimum_should_match(1),
                None,
            ),
            (
                "+(+(x y)) #f",
                around(around(either())).filter(term("f")),
                None,
            ),
            (
                "(x y) #f",
                new().should(Box::new(either().build())).filter(term("f")),
                None,
            ),
        ];
        for (name, query, expected) in cases {
            let query = query.build();
            let form = is_maxscore_eligible(&query);
            let found = form.map(|form| (form.around.is_some(), form.filter.is_some(), form.boost));
            assert_eq!(found, expected, "{name}");
            if let Some(form) = form {
                let scored = form.scored.clauses().iter();
                let shoulds = scored.filter(|clause| clause.occur == Occur::Should);
                assert_eq!(shoulds.count(), 2, "{name}: the scored clauses");
            }
        }
    }

    /// Issue #2131: the rule by which a search beside a filter visits the
    /// filter's documents, at its edges: 8 times the root of the documents
    /// times `k`, or times an eighth of the matches it counts when that is
    /// more, and half of the documents at most.
    #[test]
    fn a_filter_is_walked_when_it_leaves_few_documents() {
        const ALL: Option<u64> = Some(u64::MAX);
        // The documents, `k`, the matches counted, and the most documents
        // left that are walked.
        for (docs, k, counted, most) in [
            (1_000_000, Some(10), None, 25_298),
            (1_000_000, Some(10), Some(80), 25_298),
            (1_000_000, Some(10), Some(1_000), 89_442),
            (1_000_000, Some(1_000), Some(1_000), 252_982),
            (1_000_000, Some(10_000), None, 500_000),
            (1_000_000, Some(10), ALL, 500_000),
            (1_000_000, None, None, 500_000),
            (1_000, Some(10), None, 500),
            (1, Some(10), None, 0),
        ] {
            let walks = |left| walks_the_filter(left, docs, k, counted);
            assert_eq!(
                (walks(most), walks(most + 1)),
                (true, false),
                "{docs} documents, k {k:?}, counted {counted:?}"
            );
        }
    }

    /// The executor of `clauses` beside a filter that holds the documents
    /// `left`, and is cached, as a search makes it. It walks the filter's
    /// documents or looks for the top k in windows, as `walks` tells.
    fn executor_beside(
        left: &[u64],
        walks: bool,
        clauses: impl IntoIterator<Item = (Occur, Given)>,
        boost: f32,
    ) -> Result<MaxScoreExecutor> {
        let mut query = BooleanQuery::new();
        for (occur, given) in clauses {
            query.add_clause(BooleanClause::new(Box::new(given), occur));
        }
        query.set_boost(boost);
        let mut filter = Given::excluded(left.to_vec());
        filter.key = Some("left".to_string());
        let storage = Arc::new(MemoryStorage::new(Default::default()));
        let reader = InvertedIndexReader::new(Vec::new(), storage, Default::default()).unwrap();
        let form = Form {
            filter: Some(&filter),
            ..plain(&query)
        };
        assert!(
            MaxScoreExecutor::new(form, &reader)?.is_none(),
            "a set that is not cached is not computed"
        );
        assert_eq!(filter.matchers(), 0);
        reader.cached_matching_doc_ids(&filter, None, OnMiss::Compute)?;
        let mut executor = MaxScoreExecutor::new(form, &reader)?.expect("a cached set");
        assert_eq!(filter.matchers(), 1);
        if let Some(filter) = &mut executor.filter {
            // An index of no segment has no documents of its own.
            filter.of = if walks { 1 << 40 } else { left.len() as u64 };
        }
        Ok(executor)
    }

    /// The searches beside a filter that `f` ran: whether each walked it.
    fn walks_of<T>(f: impl FnOnce() -> T) -> (T, Vec<bool>) {
        WALKS.take();
        let result = f();
        (result, WALKS.take())
    }

    /// Issue #2131: beside a filter, the executor returns what an exhaustive
    /// search of the documents that the filter leaves returns, with the same
    /// scores to the bit, both when it visits them one by one and when it
    /// looks for the top k in windows, with `MustNot` clauses and without. The
    /// filter leaves from none to all of the matches, and documents that
    /// nothing matches too. An exact total counts every match left.
    #[test]
    fn beside_a_filter_the_top_k_and_scores_equal_an_exhaustive_search() {
        let mut cases = Cases(2131);
        let (mut dropped, mut none_left, mut excluding) = (0, 0, 0);
        let (mut pruned, mut tied) = ([0; 2], 0);
        for n in 0..200 {
            let case = cases.case();
            let musts = vec![false; case.len()];
            // Of eight documents, how many the filter leaves.
            let share = [0, 1, 4, 7, 8][n % 5];
            let matching = matching_docs(&case, &musts);
            let end = matching.last().map_or(0, |&doc| doc + 200);
            let (mut left, mut without) = (Vec::new(), Vec::new());
            let excludes = cases.below(3) == 0;
            for doc in 0..end {
                let matches = matching.binary_search(&doc).is_ok();
                if cases.below(8) < if matches { share } else { 4 } {
                    left.push(doc);
                }
                if excludes && cases.below(4) == 0 {
                    without.push(doc);
                }
            }
            excluding += usize::from(excludes);
            let mut excluded: HashSet<u64> = (0..end).collect();
            for doc in &left {
                excluded.remove(doc);
            }
            excluded.extend(&without);
            let boost = [1.0, 0.7, 2.5][n % 3];
            let count_all = || TopDocsCollector::new(1).with_total_hits_threshold(Some(u64::MAX));
            let of = |excluded: &HashSet<u64>| {
                exhaustive_without(&case, &musts, 0, excluded, boost, count_all()).total_hits()
            };
            let (matches, all) = (of(&excluded), of(&HashSet::new()));
            dropped += all - matches;
            none_left += usize::from(all > 0 && matches == 0);
            for k in [1, 5, 20, 1_000] {
                for threshold in [None, Some(30), Some(u64::MAX)] {
                    let collector =
                        || TopDocsCollector::new(k).with_total_hits_threshold(threshold);
                    let expected =
                        exhaustive_without(&case, &musts, 0, &excluded, boost, collector());
                    let want = hit_bits(&expected);
                    tied += usize::from(want.windows(2).any(|w| w[0].1 == w[1].1));
                    for walks in [true, false] {
                        let mut clauses = given(table_clauses(&case), &musts);
                        if excludes {
                            clauses.push((Occur::MustNot, Given::excluded(without.clone())));
                        }
                        let executor = executor_beside(&left, walks, clauses, boost).unwrap();
                        let runs = !executor.clauses.is_empty();
                        let (actual, ran) = walks_of(|| executor.run(collector(), None).unwrap());
                        // With `k` or a total without bound, half of the
                        // documents at most are walked: here, few of `1 << 40`.
                        let at = format!(
                            "case {n}, {share} of 8 left, {} excluded, walks {walks}, top {k}, \
                             threshold {threshold:?}",
                            without.len()
                        );
                        assert_eq!(ran, vec![walks; usize::from(runs)], "{at}");
                        assert!(runs || matches == 0, "{at}: nothing ran");
                        assert_eq!(hit_bits(&actual), want, "hits of {at}");
                        let counted_first = (k as u64).max(threshold.unwrap_or(0)).min(matches);
                        if threshold == Some(u64::MAX) {
                            assert_eq!(actual.total_hits(), matches, "total of {at}");
                        } else {
                            assert!(actual.total_hits() >= counted_first, "total of {at}");
                        }
                        pruned[usize::from(walks)] += usize::from(actual.total_hits() < matches);
                    }
                }
            }
        }
        // The cases do what they are for.
        assert!(dropped > 10_000, "{dropped} matches left out");
        assert!(none_left >= 20, "{none_left} cases with no match left");
        assert!(excluding >= 40, "{excluding} cases with a MustNot clause");
        assert!(
            pruned.iter().all(|&n| n > 200),
            "{pruned:?} pruned searches"
        );
        assert!(tied >= 150, "{tied} top k with ties");
    }

    /// Issue #2131: a walk asks a `MustNot` clause only about a document whose
    /// score enters the top k, and collects no other, though the bounds let
    /// them all pass. The documents, scores and exclusions are those of
    /// [`a_must_not_clause_is_asked_last_about_documents_that_enter_the_top_k`].
    #[test]
    fn a_walk_asks_a_must_not_clause_only_about_documents_that_enter_the_top_k() {
        let (case, _) = asked_about(|i| if i == 999 { 2.0 } else { 1.0 });
        let excluded = Given::excluded((1..40_000).step_by(2).collect());
        let mut clauses = given(table_clauses(&case), &[false; 2]);
        clauses.push((Occur::MustNot, excluded.clone()));
        let left: Vec<u64> = (0..40_000).collect();
        let executor = executor_beside(&left, true, clauses, 1.0).unwrap();
        let (top, ran) = walks_of(|| executor.run(TopDocsCollector::new(10), None).unwrap());
        assert_eq!(ran, [true]);
        let mut expected: Vec<u64> = (1..10).map(|i| i * 40).collect();
        expected.push(39_960);
        assert_eq!(excluded.moved(), expected, "the documents asked about");
        assert_eq!(top.total_hits(), 11, "the documents collected");
        assert_eq!(top.results()[0].doc_id, 39_960);
    }

    /// [`asked_about`]'s clauses beside a filter of the documents `left`: the
    /// top `k`, and how many documents the second clause scored.
    fn ask_beside(
        case: &[TableScorer],
        left: &[u64],
        walks: bool,
        k: usize,
    ) -> (TopDocsCollector, usize) {
        let scored = Arc::new(AtomicUsize::new(0));
        let counting = CountingScorer {
            inner: case[1].clone(),
            scored: Arc::clone(&scored),
            starts: Arc::default(),
        };
        let should = |clause: &TableScorer, scorer: Box<dyn Scorer>| {
            let given = Given::new(clause.docs.clone(), Some(scorer));
            (Occur::Should, given)
        };
        let clauses = [
            should(&case[0], Box::new(case[0].clone())),
            should(&case[1], Box::new(counting)),
        ];
        let executor = executor_beside(left, walks, clauses, 1.0).unwrap();
        let (top, ran) = walks_of(|| executor.run(TopDocsCollector::new(k), None).unwrap());
        assert_eq!(ran, [walks]);
        (top, scored.load(AtomicOrdering::Relaxed))
    }

    /// Issue #2131: a search beside a filter reads few of the documents that
    /// the filter leaves out. Walking, it scores the ones left alone. In
    /// windows, it skips to the next one left, both to begin an outer window
    /// and an inner one: here, two stretches of the documents are left, 30,000
    /// apart, or 2,000 apart, within an outer window.
    #[test]
    fn a_search_beside_a_filter_skips_the_documents_left_out() {
        let (case, _) = asked_about(|_| 1.0);
        let far = 30_000..30_400;
        let near = 2_400..2_800;
        for second in [far, near] {
            let left: Vec<u64> = (0..400).chain(second.clone()).collect();
            let expected: Vec<u64> = (0..left.len() as u64)
                .map(|at| left[at as usize])
                .filter(|doc| doc.is_multiple_of(40))
                .collect();
            let (top, scored) = ask_beside(&case, &left, true, 100);
            let docs: Vec<u64> = top.results().iter().map(|hit| hit.doc_id).collect();
            assert_eq!(docs, expected, "{second:?}: walked");
            assert_eq!(scored, 20, "{second:?}: the documents left");
            let (top, scored) = ask_beside(&case, &left, false, 100);
            let docs: Vec<u64> = top.results().iter().map(|hit| hit.doc_id).collect();
            assert_eq!(docs, expected, "{second:?}: in windows");
            // The windows that the stretches begin in, of 1,000 documents.
            // They read the documents left out in them too.
            let most = 2 * FIRST_WINDOW as usize / 40 + 2 * BATCH;
            assert!(
                (21..=most).contains(&scored),
                "{second:?}: {scored} documents scored"
            );
        }
    }

    /// Issue #2131: once there is a floor, a search beside a filter looks up no
    /// bound over the documents between two stretches of those left. Every
    /// document scores 1.1, but one of the last ones left, which scores 2.1 and
    /// keeps the search going.
    #[test]
    fn a_search_beside_a_filter_bounds_no_window_without_a_document_left() {
        let (mut case, _) = asked_about(|i| if i == 755 { 2.0 } else { 1.0 });
        // The outer windows end where the blocks do.
        case.iter_mut().for_each(|clause| clause.blocked = true);
        let left: Vec<u64> = (0..400).chain(30_000..30_400).collect();
        let starts: Arc<Mutex<Vec<u64>>> = Arc::default();
        let counting = CountingScorer {
            inner: case[0].clone(),
            scored: Arc::default(),
            starts: Arc::clone(&starts),
        };
        let should = |clause: &TableScorer, scorer: Box<dyn Scorer>| {
            let given = Given::new(clause.docs.clone(), Some(scorer));
            (Occur::Should, given)
        };
        let clauses = [
            should(&case[0], Box::new(counting)),
            should(&case[1], Box::new(case[1].clone())),
        ];
        let executor = executor_beside(&left, false, clauses, 1.0).unwrap();
        let top = executor.run(TopDocsCollector::new(5), None).unwrap();
        let docs: Vec<u64> = top.results().iter().map(|hit| hit.doc_id).collect();
        assert_eq!(docs, [30_200, 0, 40, 80, 120]);
        let starts = starts.lock().unwrap();
        let (before, after) = (400..30_000, 30_000..30_400);
        assert!(starts.iter().any(|doc| after.contains(doc)), "{starts:?}");
        assert!(!starts.iter().any(|doc| before.contains(doc)), "{starts:?}");
    }

    /// Issue #2131: a clause whose scorer or matcher fails, a `MustNot` clause
    /// whose matcher does, and an expired deadline stop a search beside a
    /// filter, either way it runs. Cut later, a search that allows partial
    /// results keeps what it collected.
    #[test]
    fn an_error_or_a_deadline_stops_a_search_beside_a_filter() {
        use crate::engine::interrupt::{CancelFlag, test_hooks};
        use std::time::Duration;

        let all: Vec<u64> = (0..3 * CHECK_INTERVAL).collect();
        for walks in [true, false] {
            let scored = |fail_at: u64| {
                let failing = FailingScorer::new(fail_at);
                (
                    Occur::Should,
                    Given::new(all.clone(), Some(Box::new(failing))),
                )
            };
            let run = |fail_at: u64, deadline: Option<&Interrupt>| {
                let clauses = [scored(u64::MAX), scored(fail_at)];
                let executor = executor_beside(&all, walks, clauses, 1.0).unwrap();
                let collector = TopDocsCollector::new(3).with_total_hits_threshold(Some(u64::MAX));
                executor.run(collector, deadline)
            };
            assert_eq!(run(u64::MAX, None).unwrap().total_hits(), all.len() as u64);
            match run(800, None) {
                Ok(top) => panic!("walks {walks}: {} hits", top.total_hits()),
                Err(error) => {
                    let error = error.to_string();
                    assert!(error.contains("scoring doc 800 fails"), "{error}");
                }
            }

            let hour = Duration::from_secs(3_600);
            let flag = CancelFlag::new();
            let limited = Interrupt::after(hour, "a limit").cancelled_by(&flag);
            let armed = test_hooks::expire(&flag, Site::Scan, 2);
            match run(u64::MAX, Some(&limited)) {
                Ok(top) => panic!("walks {walks}: {} hits", top.total_hits()),
                Err(error) => assert!(
                    matches!(error, crate::error::LaurusError::DeadlineExceeded(_)),
                    "{error:?}"
                ),
            }
            drop(armed);
            let _armed = test_hooks::expire(&flag, Site::Scan, 2);
            let partial = limited.for_partial_results();
            let top = run(u64::MAX, Some(&partial)).unwrap();
            let hits = top.total_hits();
            assert!(
                hits > 0 && hits <= CHECK_INTERVAL + FIRST_WINDOW,
                "walks {walks}: {hits} hits before the cut"
            );
        }
    }

    /// Issue #2131: where the filter and the clauses share no document, no
    /// clause makes a scorer, and no `MustNot` clause a matcher; where the
    /// filter holds none, no clause makes a matcher either. Where they share
    /// one, the `MustNot` clause is told the most documents that the search can
    /// ask it about: what the clauses match, or what the filter leaves.
    #[test]
    fn beside_a_filter_scorers_are_made_only_where_a_document_can_match() {
        type Case<'a> = (&'a str, &'a [u64], Option<u64>);
        // The clauses match 0, 10, 20 and 5, 15, 25. The filter's documents,
        // and the lead cost the `MustNot` clause is told, or `None` when it is
        // not made.
        let cases: [Case; 6] = [
            ("none", &[], None),
            ("before, between and after", &[1, 7, 16, 40], None),
            ("the first of a clause", &[0], Some(1)),
            ("the last of a clause", &[1, 16, 25], Some(3)),
            ("a few", &[3, 10, 11, 12, 13], Some(5)),
            (
                "more than the clauses",
                &[0, 1, 2, 3, 4, 5, 6, 7, 8],
                Some(6),
            ),
        ];
        for (name, left, lead) in cases {
            let clause = |docs: [u64; 3]| {
                let scorer = Box::new(ConstantScorer::new(1.0));
                (Occur::Should, Given::new(docs.to_vec(), Some(scorer)))
            };
            let clauses = [clause([0, 10, 20]), clause([5, 15, 25])];
            let excluded = Given::excluded(vec![100]);
            let all = clauses.iter().cloned();
            let all = all.chain([(Occur::MustNot, excluded.clone())]);
            let executor = executor_beside(left, true, all, 1.0).unwrap();
            let top = executor.run(TopDocsCollector::new(100), None).unwrap();
            assert_eq!(top.total_hits() > 0, lead.is_some(), "{name}: hits");
            for (i, (_, clause)) in clauses.iter().enumerate() {
                assert_eq!(clause.scored(), lead.is_some(), "{name}: scorer {i}");
                let looked_up = usize::from(!left.is_empty());
                assert_eq!(clause.matchers(), looked_up, "{name}: matcher {i}");
            }
            assert_eq!(excluded.matchers(), usize::from(lead.is_some()), "{name}");
            assert_eq!(
                excluded.leads(),
                lead.into_iter().collect::<Vec<_>>(),
                "{name}"
            );
        }
    }
}
