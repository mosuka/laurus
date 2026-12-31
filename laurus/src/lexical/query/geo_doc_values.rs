//! A geo query's check of the documents a conjunction's lead gives it, from
//! its field's DocValues instead of its BKD tree (Issue #1951).
//!
//! A geo query walks its field's BKD tree and finds all its matches when its
//! matcher is made, whatever leads the conjunction it is in. When a more
//! selective clause leads, the conjunction asks the geo clause only about
//! that clause's documents, and checking each one's points from DocValues
//! costs less than the walk. As Lucene's `IndexOrDocValuesQuery` does, the
//! query compares the lead's cost with its index's estimate and picks one of
//! the two ([`doc_values_pay`]); either way, it finds the same documents and
//! gives them the same scores.

use std::fmt::Debug;
use std::sync::Arc;

use crate::error::Result;
use crate::lexical::index::structures::bkd_tree::BKDTree;
use crate::lexical::index::structures::visitor::CellRelation;
use crate::lexical::query::MatcherScorer;
use crate::lexical::query::matcher::Matcher;
use crate::lexical::query::scorer::Scorer;
use crate::lexical::reader::{LexicalIndexReader, PointDocValues};

/// The [`Matcher::match_cost`] of a check from DocValues: a lookup per
/// segment in its column of points (Issue #1954) and the geometry of the
/// document's points. Below a phrase's,
/// which reads positions, so a conjunction checks the geo clause first.
const DOC_VALUES_MATCH_COST: f32 = 64.0;

/// Whether checking the documents of a lead of `lead_cost` from DocValues
/// costs less than the index's walk of about `index_estimate` points: the
/// lead has fewer than `candidates_per_point` (a numerator and a
/// denominator, [`PointCheck::CANDIDATES_PER_INDEX_POINT`]) documents per
/// point. A clause that no other leads, of a lead of `u64::MAX`, keeps the
/// index.
pub(crate) fn doc_values_pay(
    lead_cost: u64,
    index_estimate: u64,
    candidates_per_point: (u64, u64),
) -> bool {
    let (numerator, denominator) = candidates_per_point;
    lead_cost.saturating_mul(denominator) < index_estimate.saturating_mul(numerator)
}

/// A geo query's test of a document's points, with the arithmetic of its
/// walk of the tree, so that both find the same matches with the same
/// scores.
pub(crate) trait PointCheck: Send + Sync + Debug + 'static {
    /// How many of a lead's documents this check takes in the time its
    /// query's walk of the tree takes per point of its estimate, as a
    /// numerator and a denominator (Issue #1951): the check pays when the
    /// lead has fewer documents than this many per point.
    ///
    /// The check costs about the same per document whatever the shape, a
    /// lookup in the column that misses the cache once the lead's documents
    /// outgrow it (150 to 280 ns for a lead of 333,000 documents of
    /// 1,000,000), while the walk's cost per estimated point is the
    /// shape's own. Each check's value comes from counting a term AND its
    /// query on 1,000,000 documents in one and in ten segments, growing the
    /// shape until the check stopped paying, and from the lead of the
    /// larger term, whose lookups miss the cache as a search's do. They
    /// were measured with the `doc_id -> value` map; the compact column of
    /// Issue #1954 looks a document up at least as fast, so they stay on
    /// the walk's side. Lucene's
    /// `IndexOrDocValuesQuery` takes doc values only when the lead is under
    /// an eighth of the index's cost, from its own relative costs: 1/8 in
    /// these units.
    const CANDIDATES_PER_INDEX_POINT: (u64, u64);

    /// The dimensions of the points it tests, and of its query's tree: 2,
    /// latitude and longitude, or 3, ECEF coordinates. The columns are made
    /// for these dimensions, and the check is taken only where every
    /// segment's column holds as many points as its tree
    /// ([`PointDocValues::hold_the_trees_points`]).
    const DIMENSIONS: usize;

    /// The rank of the best of a document's points that match, its distance
    /// for a query that scores by distance, or `None` when none matches.
    /// `points` holds their coordinates, [`DIMENSIONS`](Self::DIMENSIONS)
    /// per point, from the column of the document's segment (Issue #1954).
    /// The best is the smallest by `total_cmp`, as the walk keeps the
    /// closest match of a document.
    fn best_rank(&self, points: &[f64]) -> Option<f64>;

    /// The score of a document whose best matching point ranks `rank`.
    fn score(&self, rank: f64) -> f32;
}

/// `reader`'s tree of `field`, for an estimate of the points a walk of it
/// visits, or `None` when the field has no DocValues, which a check needs,
/// or no tree.
pub(crate) fn estimate_tree(
    reader: &dyn LexicalIndexReader,
    field: &str,
) -> Result<Option<Arc<dyn BKDTree>>> {
    if !reader.has_doc_values(field)? {
        return Ok(None);
    }
    reader.get_bkd_tree(field)
}

/// About how many points one walk of `reader`'s tree of `field` matches,
/// relating cells of `dimensions` dimensions as `relate` does, or `None` as
/// [`estimate_tree`] gives no tree, or [`estimate_in_dimensions`] no
/// estimate.
pub(crate) fn related_estimate(
    reader: &dyn LexicalIndexReader,
    field: &str,
    dimensions: usize,
    relate: &dyn Fn(&[f64], &[f64]) -> CellRelation,
) -> Result<Option<u64>> {
    match estimate_tree(reader, field)? {
        Some(tree) => estimate_in_dimensions(tree.as_ref(), dimensions, relate),
        None => Ok(None),
    }
}

/// About how many points `tree` holds in the cells `relate` takes in, or
/// `None` when the tree cannot tell or a cell has other than `dimensions`
/// dimensions, as the tree of a numeric field, or of the other kind of geo
/// points, given a geo query does: `relate` never sees a cell it would
/// index past, and the query walks the tree, as it did before.
pub(crate) fn estimate_in_dimensions(
    tree: &dyn BKDTree,
    dimensions: usize,
    relate: &dyn Fn(&[f64], &[f64]) -> CellRelation,
) -> Result<Option<u64>> {
    let other_dimensions = std::cell::Cell::new(false);
    let estimate = tree.estimate_point_count(&|min, max| {
        if min.len() == dimensions && max.len() == dimensions {
            relate(min, max)
        } else {
            other_dimensions.set(true);
            CellRelation::Outside
        }
    })?;
    Ok(estimate.filter(|_| !other_dimensions.get()))
}

/// The matcher and scorer of a geo query on `field` that check the
/// documents they are asked about with the [`PointCheck`] `check` makes:
/// when checking a lead of `lead_cost` from DocValues pays against the
/// index's `index_estimate` at the check's
/// [`PointCheck::CANDIDATES_PER_INDEX_POINT`], and `reader`'s columns of
/// `field` hold the same points of the check's
/// [`DIMENSIONS`](PointCheck::DIMENSIONS) as its trees. `max_score` bounds
/// the check's scores, before `boost`. `None` otherwise: the query walks
/// its tree.
pub(crate) fn checked_from_doc_values<C: PointCheck>(
    reader: &dyn LexicalIndexReader,
    field: &str,
    lead_cost: u64,
    index_estimate: u64,
    boost: f32,
    max_score: f32,
    check: impl FnOnce() -> C,
) -> Result<Option<MatcherScorer>> {
    if !doc_values_pay(lead_cost, index_estimate, C::CANDIDATES_PER_INDEX_POINT) {
        return Ok(None);
    }
    let Some(values) = reader.point_doc_values(field, C::DIMENSIONS)? else {
        return Ok(None);
    };
    if !values.hold_the_trees_points() {
        return Ok(None);
    }
    Ok(Some(doc_values_matcher_scorer(
        values,
        check(),
        boost,
        max_score,
    )))
}

/// The smaller of `best` and `rank` by `total_cmp`, `best` on a tie: the
/// rank a walk keeps for a document, which sorts its matches by doc id
/// and rank and keeps the first.
pub(crate) fn closer(best: Option<f64>, rank: f64) -> Option<f64> {
    Some(match best {
        Some(best) if best.total_cmp(&rank).is_le() => best,
        _ => rank,
    })
}

/// The two-phase matcher and the scorer of a geo query that checks the
/// documents it is asked about with `check`, from `values` (Issue #1951).
///
/// `max_score` bounds the scores `check` gives, before `boost`.
pub(crate) fn doc_values_matcher_scorer<C: PointCheck>(
    values: PointDocValues,
    check: C,
    boost: f32,
    max_score: f32,
) -> (Box<dyn Matcher>, Box<dyn Scorer>) {
    #[cfg(test)]
    test_hooks::record_matcher_made();
    (
        Box::new(DocValuesPointMatcher::new(values, check)),
        Box::new(DocValuesPointScorer { boost, max_score }),
    )
}

/// A two-phase matcher that checks its documents from DocValues (Issue
/// #1951).
///
/// Its approximation is every id from the smallest to the largest its
/// segments can hold, and its cost is the number of those ids. A
/// conjunction leads with a clause that is not two-phase, and among
/// two-phase clauses with the cheapest, so this matcher leads only beside
/// two-phase clauses that cost at least as many, where walking its ids one
/// at a time costs no more than theirs. [`matches`](Matcher::matches) tests the
/// document's live values with the query's [`PointCheck`] and keeps the
/// score it gives for [`score_input`](Matcher::score_input).
///
/// [`next`](Matcher::next) and [`skip_to`](Matcher::skip_to) check id after
/// id. Conjunctions and the Boolean scorer move it by its approximation and
/// never call them.
#[derive(Debug)]
struct DocValuesPointMatcher<C> {
    values: PointDocValues,
    check: C,
    /// The approximation's document, `u64::MAX` once past `last`.
    doc: u64,
    /// The largest id the segments can hold, below `u64::MAX`.
    last: u64,
    cost: u64,
    /// The current document's score when it matches, once `matches` has
    /// checked it.
    checked: Option<Option<f32>>,
}

impl<C: PointCheck> DocValuesPointMatcher<C> {
    /// A matcher on the first id `values` can hold, not checked.
    fn new(values: PointDocValues, check: C) -> Self {
        let (doc, last, cost) = match values.id_span() {
            Some((first, last)) => {
                let last = last.min(u64::MAX - 1);
                if first > last {
                    (u64::MAX, 0, 0)
                } else {
                    (first, last, (last - first).saturating_add(1))
                }
            }
            None => (u64::MAX, 0, 0),
        };
        DocValuesPointMatcher {
            values,
            check,
            doc,
            last,
            cost,
            checked: None,
        }
    }

    /// Move the approximation to `doc`, or past the end, and return where it
    /// is.
    fn move_to(&mut self, doc: u64) -> u64 {
        self.checked = None;
        self.doc = if doc > self.last { u64::MAX } else { doc };
        self.doc
    }
}

impl<C: PointCheck> Matcher for DocValuesPointMatcher<C> {
    fn doc_id(&self) -> u64 {
        self.doc
    }

    fn next(&mut self) -> Result<bool> {
        loop {
            if self.approximate_next()? == u64::MAX {
                return Ok(false);
            }
            if self.matches()? {
                return Ok(true);
            }
        }
    }

    fn skip_to(&mut self, target: u64) -> Result<bool> {
        if self.approximate_advance(target)? == u64::MAX {
            return Ok(false);
        }
        if self.matches()? {
            return Ok(true);
        }
        self.next()
    }

    fn cost(&self) -> u64 {
        self.cost
    }

    fn is_exhausted(&self) -> bool {
        self.doc == u64::MAX
    }

    fn score_input(&mut self) -> Result<f32> {
        Ok(match self.checked {
            Some(Some(score)) => score,
            _ => 0.0,
        })
    }

    fn is_two_phase(&self) -> bool {
        true
    }

    fn approximate_next(&mut self) -> Result<u64> {
        if self.doc == u64::MAX {
            return Ok(u64::MAX);
        }
        Ok(self.move_to(self.doc + 1))
    }

    fn approximate_advance(&mut self, target: u64) -> Result<u64> {
        if self.doc >= target {
            return Ok(self.doc);
        }
        Ok(self.move_to(target))
    }

    fn approximation_on_doc(&mut self) -> Result<bool> {
        Ok(self.doc != u64::MAX)
    }

    fn matches(&mut self) -> Result<bool> {
        if self.doc == u64::MAX {
            return Ok(false);
        }
        if self.checked.is_none() {
            #[cfg(test)]
            test_hooks::record_document_checked();
            let check = &self.check;
            let mut best: Option<f64> = None;
            self.values.for_each_live_points(self.doc, |points| {
                if let Some(rank) = check.best_rank(points) {
                    best = Some(match best {
                        Some(best) if best.total_cmp(&rank).is_le() => best,
                        _ => rank,
                    });
                }
            });
            self.checked = Some(best.map(|rank| check.score(rank)));
        }
        Ok(matches!(self.checked, Some(Some(_))))
    }

    fn match_cost(&self) -> f32 {
        DOC_VALUES_MATCH_COST
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// The scorer of a [`DocValuesPointMatcher`]: the score its `matches` gave,
/// passed as the frequency, times the boost, the arithmetic of the geo
/// query's own scorer.
#[derive(Debug)]
struct DocValuesPointScorer {
    boost: f32,
    /// The largest score the check gives, before the boost.
    max_score: f32,
}

impl Scorer for DocValuesPointScorer {
    fn score(&self, _doc_id: u64, term_freq: f32, _field_length: Option<f32>) -> Result<f32> {
        Ok(term_freq * self.boost)
    }

    fn boost(&self) -> f32 {
        self.boost
    }

    fn set_boost(&mut self, boost: f32) {
        self.boost = boost;
    }

    fn max_score(&self) -> f32 {
        self.max_score * self.boost
    }

    fn name(&self) -> &'static str {
        "DocValuesPoint"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Counts the matchers made and the documents checked from DocValues on
/// this thread, for the tests of which path a geo query takes (Issue #1951).
#[cfg(test)]
pub(crate) mod test_hooks {
    use std::cell::Cell;

    thread_local! {
        static MATCHERS_MADE: Cell<usize> = const { Cell::new(0) };
        static DOCUMENTS_CHECKED: Cell<usize> = const { Cell::new(0) };
    }

    /// Count one matcher made by `doc_values_matcher_scorer`.
    pub(super) fn record_matcher_made() {
        MATCHERS_MADE.with(|count| count.set(count.get() + 1));
    }

    /// Matchers made from DocValues on this thread so far.
    pub(crate) fn matchers_made() -> usize {
        MATCHERS_MADE.with(Cell::get)
    }

    /// Count one document checked from DocValues.
    pub(super) fn record_document_checked() {
        DOCUMENTS_CHECKED.with(|count| count.set(count.get() + 1));
    }

    /// Documents checked from DocValues on this thread so far.
    pub(crate) fn documents_checked() -> usize {
        DOCUMENTS_CHECKED.with(Cell::get)
    }
}

/// The helpers of the tests of the geo and geo3d queries' checks from
/// DocValues (Issue #1951): a store of a point field `location` and a text
/// field `body`, its readers, the comparison of a check with its query's
/// walk of the tree, and the counts of walks, estimates and checks.
#[cfg(test)]
pub(crate) mod test_support {
    use std::sync::Arc;

    use super::test_hooks::{documents_checked, matchers_made};
    use crate::data::{DataValue, Document};
    use crate::error::Result;
    use crate::lexical::core::field::{FieldOption, TextOption};
    use crate::lexical::index::inverted::per_segment_view::{PerSegmentReaderView, SegmentViews};
    use crate::lexical::index::inverted::reader::InvertedIndexReader;
    use crate::lexical::index::structures::aabb::AABB;
    use crate::lexical::index::structures::bkd_tree::test_hooks::{estimates, walks};
    use crate::lexical::index::structures::visitor::{CellRelation, IntersectVisitor};
    use crate::lexical::query::boolean::{BooleanClause, Occur};
    use crate::lexical::query::constant_score::ConstantScoreQuery;
    use crate::lexical::query::graph_phrase::test_support::Lcg;
    use crate::lexical::query::graph_phrase::tests::two_phase_moves_disagree;
    use crate::lexical::query::matcher::Matcher;
    use crate::lexical::query::scorer::Scorer;
    use crate::lexical::query::term::TermQuery;
    use crate::lexical::query::{BooleanQuery, ClauseMatcher, Query};
    use crate::lexical::reader::LexicalIndexReader;
    use crate::lexical::{LexicalIndexConfig, LexicalSearchRequest, LexicalStore};
    use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

    /// What a batch of [`new_store`] does to a document.
    pub(crate) enum Op {
        /// Put `id` with the words of the text and, if any, a location.
        Put(u64, String, Option<DataValue>),
        /// Delete `id`.
        Delete(u64),
    }

    /// A store of `location`, a field of `option`, and `body`, a text
    /// field, with each batch committed as a segment of its own.
    pub(crate) fn new_store(option: FieldOption, batches: Vec<Vec<Op>>) -> LexicalStore {
        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = LexicalIndexConfig::builder()
            .add_field("location", option)
            .add_field("body", FieldOption::Text(TextOption::default()))
            .build();
        let store = LexicalStore::new(storage, config).unwrap();
        for batch in batches {
            for op in batch {
                match op {
                    Op::Put(id, body, location) => {
                        let mut doc = Document::builder().add_text("body", body);
                        if let Some(location) = location {
                            doc = doc.add_field("location", location);
                        }
                        store.upsert_document(id, doc.build()).unwrap();
                    }
                    Op::Delete(id) => store.delete_document_by_internal_id(id).unwrap(),
                }
            }
            store.commit().unwrap();
        }
        store
    }

    /// The store's reader, and a view of each of its segments.
    pub(crate) fn readers(
        store: &LexicalStore,
    ) -> (Arc<dyn LexicalIndexReader>, Vec<PerSegmentReaderView>) {
        let reader = store.reader_for_tests().unwrap();
        let views = SegmentViews::new(&reader);
        let segments = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap()
            .segment_readers()
            .iter()
            .enumerate()
            .map(|(position, segment)| views.view(position, segment))
            .collect();
        (reader, segments)
    }

    /// A random number in `[0, 1)`.
    pub(crate) fn uniform(rng: &mut Lcg) -> f64 {
        rng.below(1 << 30) as f64 / (1_u64 << 30) as f64
    }

    /// The words of a random text: "every", and "rare" in about 1 in 40,
    /// "mid" in 1 in 6 and "common" in 1 in 2.
    pub(crate) fn random_body(rng: &mut Lcg) -> String {
        let mut words = vec!["every"];
        for (word, one_in) in [("rare", 40), ("mid", 6), ("common", 2)] {
            if rng.below(one_in) == 0 {
                words.push(word);
            }
        }
        words.join(" ")
    }

    /// `segments` batches of `per_segment` new ids each, with random texts
    /// and locations `location` makes; from the second on, each also puts
    /// three earlier ids again, with new texts and locations, and deletes
    /// two.
    pub(crate) fn random_batches(
        rng: &mut Lcg,
        segments: u64,
        per_segment: u64,
        location: fn(&mut Lcg) -> Option<DataValue>,
    ) -> Vec<Vec<Op>> {
        (0..segments)
            .map(|segment| {
                let mut batch: Vec<Op> = (segment * per_segment..(segment + 1) * per_segment)
                    .map(|id| Op::Put(id, random_body(rng), location(rng)))
                    .collect();
                if segment > 0 {
                    for _ in 0..3 {
                        let id = rng.below(segment * per_segment);
                        batch.push(Op::Put(id, random_body(rng), location(rng)));
                    }
                    for _ in 0..2 {
                        batch.push(Op::Delete(rng.below(segment * per_segment)));
                    }
                }
                batch
            })
            .collect()
    }

    /// The whole reader and each segment's view, by name.
    pub(crate) fn targets<'a>(
        reader: &'a dyn LexicalIndexReader,
        views: &'a [PerSegmentReaderView],
    ) -> Vec<(String, &'a dyn LexicalIndexReader)> {
        let mut targets: Vec<(String, &dyn LexicalIndexReader)> =
            vec![("the reader".to_string(), reader)];
        for (i, view) in views.iter().enumerate() {
            targets.push((format!("segment {i}"), view));
        }
        targets
    }

    /// The matches of `query`'s walk of the tree on `target`, in doc id
    /// order, each with the frequency 1 and its score at a boost of 1: the
    /// frequency and the weight its check from DocValues reports.
    pub(crate) fn walk_reference(
        query: &dyn Query,
        target: &dyn LexicalIndexReader,
    ) -> Vec<(u64, u32, f32)> {
        let mut unboosted = query.clone_box();
        unboosted.set_boost(1.0);
        let (mut walk, scorer) = unboosted.matcher_scorer(target).unwrap();
        let mut reference = Vec::new();
        while !walk.is_exhausted() && walk.doc_id() != u64::MAX {
            let doc = walk.doc_id();
            let score = scorer
                .score(doc, walk.score_input().unwrap(), None)
                .unwrap();
            reference.push((doc, 1, score));
            if !walk.next().unwrap() {
                break;
            }
        }
        reference
    }

    /// Push to `wrong`, under `label`, what `query`'s check from DocValues
    /// on `target` gets wrong against its walk of the tree: random
    /// two-phase moves land on the walk's matches, with their scores at a
    /// boost of 1 as their weights; and asked about every id below `ids` in
    /// turn, the check matches exactly them, with the bits of the walk's
    /// scores at `query`'s boost. Returns the walk's matches and the ids
    /// scored.
    pub(crate) fn check_against_walk(
        label: &str,
        query: &dyn Query,
        target: &dyn LexicalIndexReader,
        ids: u64,
        rng: &mut Lcg,
        wrong: &mut Vec<String>,
    ) -> (usize, usize) {
        let reference = walk_reference(query, target);
        let (_, walk_scorer) = query.matcher_scorer(target).unwrap();
        let check = || {
            query
                .doc_values_matcher_scorer(target, 0, u64::MAX)
                .unwrap()
                .expect("the field has DocValues")
        };
        for _ in 0..3 {
            let (mut matcher, _) = check();
            if let Err(fault) =
                two_phase_moves_disagree(matcher.as_mut(), &reference, Some(&|_: u64| true), rng)
            {
                wrong.push(format!("{label}: {fault}"));
            }
        }

        let mut scored = 0;
        let (mut matcher, scorer) = check();
        for id in 0..ids {
            let doc = matcher.approximate_advance(id).unwrap();
            if doc != id {
                // Before the first id or past the last its segments can hold.
                if reference.iter().any(|found| found.0 >= id && found.0 < doc) {
                    wrong.push(format!("{label}: advanced from {id} to {doc}"));
                }
                if doc == u64::MAX {
                    break;
                }
                continue;
            }
            let found = matcher.matches().unwrap();
            let want = reference.iter().any(|found| found.0 == id);
            if found != want {
                wrong.push(format!("{label}: {id} matches {found}, want {want}"));
            } else if found {
                scored += 1;
                let got = scorer
                    .score(id, matcher.score_input().unwrap(), None)
                    .unwrap();
                let want = walk_scorer.score(id, 1.0, None).unwrap();
                if got.to_bits() != want.to_bits() {
                    wrong.push(format!("{label}: {id} scores {got}, want {want}"));
                }
            }
        }
        (reference.len(), scored)
    }

    /// A geo query that keeps its walk of the tree: it forwards every
    /// method but `index_cost_estimate` and `doc_values_matcher_scorer`,
    /// whose defaults leave it on its index.
    #[derive(Debug)]
    pub(crate) struct IndexOnly(pub(crate) Box<dyn Query>);

    impl Clone for IndexOnly {
        fn clone(&self) -> Self {
            IndexOnly(self.0.clone_box())
        }
    }

    impl Query for IndexOnly {
        fn field(&self) -> Option<&str> {
            self.0.field()
        }

        fn matcher(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Matcher>> {
            self.0.matcher(reader)
        }

        fn scorer(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Scorer>> {
            self.0.scorer(reader)
        }

        fn matcher_scorer(
            &self,
            reader: &dyn LexicalIndexReader,
        ) -> Result<(Box<dyn Matcher>, Box<dyn Scorer>)> {
            self.0.matcher_scorer(reader)
        }

        fn clause_matcher(
            &self,
            reader: &dyn LexicalIndexReader,
            two_phase: bool,
        ) -> Result<ClauseMatcher> {
            self.0.clause_matcher(reader, two_phase)
        }

        fn boost(&self) -> f32 {
            self.0.boost()
        }

        fn set_boost(&mut self, boost: f32) {
            self.0.set_boost(boost);
        }

        fn clone_box(&self) -> Box<dyn Query> {
            Box::new(self.clone())
        }

        fn description(&self) -> String {
            self.0.description()
        }

        fn is_empty(&self, reader: &dyn LexicalIndexReader) -> Result<bool> {
            self.0.is_empty(reader)
        }

        fn cost(&self, reader: &dyn LexicalIndexReader) -> Result<u64> {
            self.0.cost(reader)
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn cache_key(&self) -> Option<String> {
            self.0.cache_key()
        }
    }

    /// A maker of random geo queries.
    pub(crate) type MakeShape = fn(&mut Lcg) -> Box<dyn Query>;

    /// Which geo clauses a query of [`random_boolean`] holds.
    #[derive(Debug, Default, Clone, Copy)]
    pub(crate) struct GeoClauses {
        /// Any geo clause.
        pub(crate) any: bool,
        /// Geo clauses, all of them `MustNot` clauses: a check from
        /// DocValues is an excluded clause's.
        pub(crate) only_excluded: bool,
        /// Geo clauses, all of them in a `ConstantScoreQuery` and none a
        /// `MustNot` clause: a check from DocValues is a wrapped clause's.
        pub(crate) only_wrapped: bool,
    }

    /// A random boolean query of one to four clauses, each a term of `body`
    /// or a geo query `shape` makes, a third of these in a
    /// `ConstantScoreQuery` of a boost of 0, 1 or 2.5, and each `Must`,
    /// `Should`, `Filter` or `MustNot`, a quarter of them with a
    /// `minimum_should_match` of 1; and the same with each geo query in
    /// [`IndexOnly`], inside the `ConstantScoreQuery` if any. Which geo
    /// clauses it holds is the third.
    pub(crate) fn random_boolean(
        rng: &mut Lcg,
        shape: MakeShape,
    ) -> (BooleanQuery, BooleanQuery, GeoClauses) {
        let msm = if rng.below(4) == 0 { 1 } else { 0 };
        let mut query = BooleanQuery::new().with_minimum_should_match(msm);
        let mut oracle = BooleanQuery::new().with_minimum_should_match(msm);
        let (mut geo_clauses, mut excluded, mut wrapped) = (0, 0, 0);
        for _ in 0..1 + rng.below(4) {
            let occur = [
                Occur::Must,
                Occur::Must,
                Occur::Should,
                Occur::Filter,
                Occur::MustNot,
            ][rng.below(5) as usize];
            let boost = [1.0, 0.5, 2.0][rng.below(3) as usize];
            let (clause, same): (Box<dyn Query>, Box<dyn Query>) = if rng.below(2) == 0 {
                let word = ["rare", "mid", "common", "every"][rng.below(4) as usize];
                let term = TermQuery::new("body", word).with_boost(boost);
                (Box::new(term.clone()), Box::new(term))
            } else {
                geo_clauses += 1;
                excluded += usize::from(occur == Occur::MustNot);
                let mut clause = shape(rng);
                clause.set_boost(boost);
                let same = Box::new(IndexOnly(clause.clone_box()));
                if rng.below(3) == 0 {
                    wrapped += usize::from(occur != Occur::MustNot);
                    let score = [0.0, 1.0, 2.5][rng.below(3) as usize];
                    (
                        Box::new(ConstantScoreQuery::new(clause).with_boost(score)),
                        Box::new(ConstantScoreQuery::new(same).with_boost(score)),
                    )
                } else {
                    (clause, same)
                }
            };
            query.add_clause(BooleanClause::new(clause, occur));
            oracle.add_clause(BooleanClause::new(same, occur));
        }
        let geo = GeoClauses {
            any: geo_clauses > 0,
            only_excluded: geo_clauses > 0 && excluded == geo_clauses,
            only_wrapped: geo_clauses > 0 && wrapped == geo_clauses,
        };
        (query, oracle, geo)
    }

    /// `word` of `body` as a `Must` clause and `shape` as a `MustNot` one,
    /// `shape` in [`IndexOnly`] for `index_only`.
    pub(crate) fn term_and_not(word: &str, shape: &dyn Query, index_only: bool) -> BooleanQuery {
        let mut query = BooleanQuery::new();
        query.add_must(Box::new(TermQuery::new("body", word)));
        query.add_must_not(maybe_index_only(shape, index_only));
        query
    }

    /// `shape`, in [`IndexOnly`] for `index_only`.
    fn maybe_index_only(shape: &dyn Query, index_only: bool) -> Box<dyn Query> {
        if index_only {
            Box::new(IndexOnly(shape.clone_box()))
        } else {
            shape.clone_box()
        }
    }

    /// Issue #1951: on `store`, a store of a few rare documents (10, with
    /// "rare") and many common ones (1,500, with "common"), a geo clause of
    /// each of `large` shapes, which hold most of the points (and some of
    /// the rare documents, which it excludes), checks the
    /// documents of its lead from DocValues where a `MustNot` clause
    /// excludes it after a rare term, and where a `ConstantScoreQuery`
    /// wraps it beside one, walking no tree, counted or searched, with the
    /// results and score bits of its walk, and so it does excluded from a
    /// rare `Should` term, after a rare and a common term (led by the
    /// rarer), after a common term and a rare `Should` term under a
    /// `minimum_should_match` of 1 (led by the `Should` term), and within a
    /// nested conjunction or exclusion; excluded after
    /// a term no
    /// document holds, it neither walks nor estimates nor checks; excluded
    /// alone, with every live document as its lead, it finds what its walk
    /// finds; and a geo clause
    /// of each of `small` shapes, which hold a few points, excluded after a
    /// common term, keeps its walk.
    pub(crate) fn check_excluded_and_wrapped_clauses(
        store: &LexicalStore,
        large: Vec<(&'static str, Box<dyn Query>)>,
        small: Vec<(&'static str, Box<dyn Query>)>,
    ) {
        let rare = count(store, &TermQuery::new("body", "rare"));
        for (name, shape) in &large {
            let query = term_and_not("rare", shape.as_ref(), false);
            let oracle = term_and_not("rare", shape.as_ref(), true);
            let (got, [walked, estimated, made, checked]) = counted(|| count(store, &query));
            assert_eq!(walked, 0, "{name} excluded: walks of a count");
            assert!(
                estimated >= 1 && made >= 1 && (1..=10).contains(&checked),
                "{name} excluded: {estimated} estimates, {made} made, {checked} checked"
            );
            let want = count(store, &oracle);
            assert!(
                got == want && want < rare,
                "{name} excluded: counts {got}, want {want} of {rare}"
            );
            let (got, [walked, ..]) = counted(|| top_hits(store, &query, 10));
            assert_eq!(walked, 0, "{name} excluded: walks of a search");
            assert_eq!(got, top_hits(store, &oracle, 10), "{name} excluded");

            let should = |index_only: bool| {
                let mut query = BooleanQuery::new();
                query.add_should(Box::new(TermQuery::new("body", "rare")));
                query.add_must_not(maybe_index_only(shape.as_ref(), index_only));
                query
            };
            let (got, [walked, _, made, _]) = counted(|| count(store, &should(false)));
            assert_eq!(
                (walked, made >= 1),
                (0, true),
                "{name} excluded from a Should term: walks, and whether a check was made"
            );
            assert_eq!(
                got,
                count(store, &should(true)),
                "{name} excluded from a Should term"
            );

            // Led by the rarest required clause, not by the sum of their
            // costs, and nested: within a conjunction, and as the clause a
            // conjunction excludes.
            let rare_and_every = |index_only: bool| {
                let mut query = term_and_not("rare", shape.as_ref(), index_only);
                query.add_must(Box::new(TermQuery::new("body", "every")));
                query
            };
            let nested = |index_only: bool| {
                let mut query = BooleanQuery::new();
                query.add_must(Box::new(term_and_not("rare", shape.as_ref(), index_only)));
                query.add_must(Box::new(TermQuery::new("body", "every")));
                query
            };
            let excluding_nested = |index_only: bool| {
                let mut query = BooleanQuery::new();
                query.add_must(Box::new(TermQuery::new("body", "every")));
                query.add_must_not(Box::new(term_and_not("rare", shape.as_ref(), index_only)));
                query
            };
            let should_match = |index_only: bool| {
                let mut query = BooleanQuery::new().with_minimum_should_match(1);
                query.add_must(Box::new(TermQuery::new("body", "every")));
                query.add_should(Box::new(TermQuery::new("body", "rare")));
                query.add_must_not(maybe_index_only(shape.as_ref(), index_only));
                query
            };
            let cases: [(&str, &dyn Fn(bool) -> BooleanQuery); 4] = [
                ("after rare AND every", &rare_and_every),
                (
                    "after every AND a rare Should term it must match",
                    &should_match,
                ),
                ("in a nested conjunction", &nested),
                ("in a nested exclusion", &excluding_nested),
            ];
            for (what, make) in cases {
                let query = make(false);
                let (got, [walked, _, made, _]) = counted(|| count(store, &query));
                assert_eq!(
                    (walked, made >= 1),
                    (0, true),
                    "{name} excluded {what}: walks, and whether a check was made"
                );
                let oracle = make(true);
                assert_eq!(got, count(store, &oracle), "{name} excluded {what}: counts");
                assert_eq!(
                    top_hits(store, &query, 10),
                    top_hits(store, &oracle, 10),
                    "{name} excluded {what}: top hits"
                );
            }

            let reader = store.reader_for_tests().unwrap();
            let absent = term_and_not("absent", shape.as_ref(), false);
            let (_, done) = counted(|| absent.matcher(reader.as_ref()).unwrap());
            assert_eq!(
                done, [0; 4],
                "{name} excluded after an absent term: walks, estimates, made, checked"
            );

            let alone = |index_only: bool| {
                let mut query = BooleanQuery::new();
                query.add_must_not(maybe_index_only(shape.as_ref(), index_only));
                query
            };
            assert_eq!(
                count(store, &alone(false)),
                count(store, &alone(true)),
                "{name} excluded alone"
            );

            let wrapped: Box<dyn Query> =
                Box::new(ConstantScoreQuery::new(shape.clone_box()).with_boost(2.5));
            let wrapped_oracle: Box<dyn Query> = Box::new(
                ConstantScoreQuery::new(Box::new(IndexOnly(shape.clone_box()))).with_boost(2.5),
            );
            let query = term_and("rare", wrapped.as_ref(), false);
            let oracle = term_and("rare", wrapped_oracle.as_ref(), false);
            let (got, [walked, _, made, _]) = counted(|| top_hits(store, &query, 10));
            assert_eq!(
                (walked, made >= 1),
                (0, true),
                "{name} wrapped: walks, and whether a check was made"
            );
            let want = top_hits(store, &oracle, 10);
            assert!(!want.is_empty() && got == want, "{name} wrapped");
        }

        for (name, shape) in &small {
            let query = term_and_not("common", shape.as_ref(), false);
            let (got, [walked, estimated, made, _]) = counted(|| count(store, &query));
            assert_eq!(
                (walked, made),
                (1, 0),
                "{name} excluded after a common term: walks and DocValues matchers made"
            );
            assert!(estimated >= 1, "{name}: {estimated} estimates");
            let want = count(store, &term_and_not("common", shape.as_ref(), true));
            assert_eq!(got, want, "{name} excluded after a common term");
        }
    }

    /// The documents and the bits of the scores of the top `limit` of `query`.
    pub(crate) fn top_hits(
        store: &LexicalStore,
        query: &dyn Query,
        limit: usize,
    ) -> Vec<(u64, u32)> {
        store
            .search(LexicalSearchRequest::new(query.clone_box()).limit(limit))
            .unwrap()
            .hits
            .iter()
            .map(|hit| (hit.doc_id, hit.score.to_bits()))
            .collect()
    }

    /// How many documents `query` matches.
    pub(crate) fn count(store: &LexicalStore, query: &dyn Query) -> u64 {
        store
            .count(LexicalSearchRequest::new(query.clone_box()))
            .unwrap()
    }

    /// `word` of `body` and `shape` as `Must` clauses, `shape` in
    /// [`IndexOnly`] for `index_only`.
    pub(crate) fn term_and(word: &str, shape: &dyn Query, index_only: bool) -> BooleanQuery {
        let mut query = BooleanQuery::new();
        query.add_must(Box::new(TermQuery::new("body", word)));
        if index_only {
            query.add_must(Box::new(IndexOnly(shape.clone_box())));
        } else {
            query.add_must(shape.clone_box());
        }
        query
    }

    /// What this thread did while `f` ran: the walks of BKD trees, their
    /// estimates, the DocValues matchers made and the documents they
    /// checked; and `f`'s result.
    pub(crate) fn counted<T>(f: impl FnOnce() -> T) -> (T, [usize; 4]) {
        let before = [walks(), estimates(), matchers_made(), documents_checked()];
        let result = f();
        let after = [walks(), estimates(), matchers_made(), documents_checked()];
        (result, std::array::from_fn(|i| after[i] - before[i]))
    }

    /// A walk that relates cells as `relate` does, and counts the points of
    /// the cells it takes in whole and those of the leaves it crosses.
    pub(crate) struct RelationCounting<'a> {
        pub(crate) relate: &'a dyn Fn(&[f64], &[f64]) -> CellRelation,
        pub(crate) inside: u64,
        pub(crate) crossed: u64,
    }

    impl IntersectVisitor for RelationCounting<'_> {
        fn compare(&self, cell: &AABB) -> CellRelation {
            (self.relate)(cell.min(), cell.max())
        }

        fn visit_inside(&mut self, _doc_id: u64) {
            self.inside += 1;
        }

        fn visit(&mut self, _doc_id: u64, _point: &[f64]) {
            self.crossed += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Issue #1951: the check pays when the lead has fewer documents than
    /// the index's points times the documents per point; a lead as large
    /// keeps the index, and a product past `u64::MAX` saturates.
    #[test]
    fn doc_values_pay_compares_the_lead_with_the_estimate() {
        for (lead, estimate, per_point, pay) in [
            (0, 1, (1, 1), true),
            (9, 10, (1, 1), true),
            (10, 10, (1, 1), false),
            (11, 10, (1, 1), false),
            (0, 0, (1, 1), false),
            (u64::MAX - 1, u64::MAX, (1, 1), true),
            (u64::MAX, u64::MAX, (1, 1), false),
            (24, 100, (1, 4), true),
            (25, 100, (1, 4), false),
            (199, 100, (2, 1), true),
            (200, 100, (2, 1), false),
            (u64::MAX / 2, u64::MAX / 2 + 1, (1, 4), false),
            (u64::MAX - 2, u64::MAX / 2, (2, 1), true),
            (u64::MAX - 1, u64::MAX / 2, (2, 1), false),
        ] {
            assert_eq!(
                doc_values_pay(lead, estimate, per_point),
                pay,
                "lead {lead}, estimate {estimate}, {per_point:?} per point"
            );
        }
    }
}
