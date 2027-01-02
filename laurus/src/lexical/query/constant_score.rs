//! A query that scores every match of the query it wraps with a constant
//! (Issue #580).
//!
//! [`ConstantScoreQuery`] matches what the query it wraps matches, and
//! scores each match its boost, `1.0` unless set, as Lucene's
//! `ConstantScoreQuery` and Elasticsearch's `constant_score` do. The wrapped
//! query is never scored, so it costs no term statistics, and a constant
//! is a tight bound on the score, which lets a top-`k` search stop once
//! `k` matches are in.
//!
//! It differs from a [`Filter`](crate::lexical::query::boolean::Occur::Filter)
//! clause in its score: a `Filter` clause adds nothing to its query's score,
//! a constant-scored clause adds the boost. With a boost of `0` the two
//! agree, and [`BooleanQuery::rewrite`](crate::lexical::query::boolean::BooleanQuery)
//! turns a `Must` clause of a `ConstantScoreQuery` with a boost of `0` into
//! a `Filter` clause of the query it wraps, which reads its matches from the
//! filter cache. In the query DSL, `clause^=score` builds one, so
//! `+clause^=0` is a filter.
//!
//! The wrapped query is not rewritten, as a `Filter` clause's query is not:
//! a multi-term query (fuzzy, wildcard, prefix, regexp) matches every term
//! it reaches, not only the terms a scored search keeps (Issue #1740).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::error::Result;
use crate::lexical::query::matcher::Matcher;
use crate::lexical::query::scorer::{ConstantScorer, Scorer};
use crate::lexical::query::{
    HighlightTerm, MatcherScorer, NearestScope, Query, QueryShape, check_query_boost,
};
use crate::lexical::reader::LexicalIndexReader;

/// A query that matches what the query it wraps matches, and scores each
/// match its boost (Issue #580).
///
/// The boost is `1.0` unless set; a boost of `0` scores every match `0`, as
/// a `Filter` clause does. The wrapped query's own boost, and the field
/// boosts applied to it, have no effect on the score. See the
/// [module documentation](self) for how it relates to a `Filter` clause.
///
/// # Example
///
/// ```rust
/// use laurus::lexical::query::boolean::BooleanQueryBuilder;
/// use laurus::lexical::query::constant_score::ConstantScoreQuery;
/// use laurus::lexical::query::term::TermQuery;
///
/// // Documents about Rust, with 2.0 added to those in stock.
/// let query = BooleanQueryBuilder::new()
///     .must(Box::new(TermQuery::new("body", "rust")))
///     .should(Box::new(
///         ConstantScoreQuery::new(Box::new(TermQuery::new("stock", "yes"))).with_boost(2.0),
///     ))
///     .build();
/// ```
#[derive(Debug, Clone)]
pub struct ConstantScoreQuery {
    /// The query whose matches are scored. Shared, so that cloning the query
    /// does not copy it.
    query: Arc<dyn Query>,
    /// The score of every match.
    boost: f32,
}

impl ConstantScoreQuery {
    /// Wrap `query`, scoring each of its matches `1.0`.
    pub fn new(query: Box<dyn Query>) -> Self {
        ConstantScoreQuery {
            query: Arc::from(query),
            boost: 1.0,
        }
    }

    /// Set the score of every match.
    pub fn with_boost(mut self, boost: f32) -> Self {
        self.boost = boost;
        self
    }

    /// The query whose matches are scored.
    pub fn query(&self) -> &dyn Query {
        self.query.as_ref()
    }

    /// The query whose matches are scored, shared, for a rewrite that keeps
    /// it without copying it.
    pub(crate) fn shared_query(&self) -> Arc<dyn Query> {
        Arc::clone(&self.query)
    }
}

impl Query for ConstantScoreQuery {
    /// The wrapped query's matcher, not read through the filter cache: a
    /// top-`k` search stops once `k` matches are in, and the cache would
    /// first gather the matches of the whole index. In a `Filter` clause the
    /// cache serves it, by the wrapped query's [`cache_key`](Query::cache_key).
    fn matcher(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Matcher>> {
        self.query.matcher(reader)
    }

    /// This query around the wrapped query's copy for a search that only
    /// ranks its top hits (Issue #2045), or `None` when it has none.
    fn for_top_scores(&self) -> Option<Box<dyn Query>> {
        self.query.for_top_scores().map(|query| {
            Box::new(ConstantScoreQuery {
                query: Arc::from(query),
                boost: self.boost,
            }) as Box<dyn Query>
        })
    }

    /// The wrapped query's two-phase matcher (Issue #579).
    fn two_phase_matcher(
        &self,
        reader: &dyn LexicalIndexReader,
    ) -> Result<Option<Box<dyn Matcher>>> {
        self.query.two_phase_matcher(reader)
    }

    fn scorer(&self, _reader: &dyn LexicalIndexReader) -> Result<Box<dyn Scorer>> {
        Ok(Box::new(ConstantScorer::with_boost(1.0, self.boost)))
    }

    /// The wrapped query's estimate (Issue #1951), so that a wrapped geo
    /// query checks the documents of a conjunction's lead as it would
    /// unwrapped.
    fn index_cost_estimate(&self, reader: &dyn LexicalIndexReader) -> Result<Option<u64>> {
        self.query.index_cost_estimate(reader)
    }

    /// The wrapped query's check from DocValues (Issue #1951), with this
    /// query's [`scorer`](Query::scorer): every match scores the boost, as
    /// on the wrapped query's own matcher.
    fn doc_values_matcher_scorer(
        &self,
        reader: &dyn LexicalIndexReader,
        lead_cost: u64,
        index_estimate: u64,
    ) -> Result<Option<MatcherScorer>> {
        Ok(self
            .query
            .doc_values_matcher_scorer(reader, lead_cost, index_estimate)?
            .map(|(matcher, _)| {
                let scorer: Box<dyn Scorer> = Box::new(ConstantScorer::with_boost(1.0, self.boost));
                (matcher, scorer)
            }))
    }

    fn boost(&self) -> f32 {
        self.boost
    }

    fn set_boost(&mut self, boost: f32) {
        self.boost = boost;
    }

    fn description(&self) -> String {
        format!("({})^={}", self.query.description(), self.boost)
    }

    fn clone_box(&self) -> Box<dyn Query> {
        Box::new(self.clone())
    }

    fn is_empty(&self, reader: &dyn LexicalIndexReader) -> Result<bool> {
        self.query.is_empty(reader)
    }

    fn cost(&self, reader: &dyn LexicalIndexReader) -> Result<u64> {
        self.query.cost(reader)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn collect_field_refs(&self, out: &mut HashSet<String>) {
        self.query.collect_field_refs(out);
    }

    fn collect_positional_field_refs(&self, out: &mut HashSet<String>) {
        self.query.collect_positional_field_refs(out);
    }

    fn collect_highlight_terms(&self, field: Option<&str>, out: &mut Vec<HighlightTerm>) {
        self.query.collect_highlight_terms(field, out);
    }

    /// The wrapped query's, whose matcher, `is_empty` and `cost` this
    /// query runs (Issue #2025).
    fn collect_scored_terms(&self, out: &mut Vec<(String, String)>) {
        self.query.collect_scored_terms(out);
    }

    /// Pass the field boosts to the wrapped query, as a `BooleanQuery` passes
    /// them to a clause that is not scored: they do not change the score.
    fn apply_field_boosts(&mut self, boosts: &HashMap<String, f32>) {
        if let Some(query) = Arc::get_mut(&mut self.query) {
            query.apply_field_boosts(boosts);
        } else {
            let mut owned = self.query.clone_box();
            owned.apply_field_boosts(boosts);
            self.query = Arc::from(owned);
        }
    }

    /// Check this query's boost and the wrapped query's, whose boost has no
    /// effect, as a `Filter` clause's is checked (Issue #1550).
    fn validate_boosts(&self) -> Result<()> {
        check_query_boost(self.boost, || self.description())?;
        self.query.validate_boosts()
    }

    /// The wrapped query's, one level down (Issue #1965).
    fn shape(&self) -> QueryShape {
        QueryShape::compound([self.query.shape()])
    }

    /// The wrapped query's: the two match the same documents (Issue #1856).
    fn matches_by_segment(&self) -> bool {
        self.query.matches_by_segment()
    }

    fn has_nearest(&self) -> bool {
        self.query.has_nearest()
    }

    /// This query around the wrapped query's documents (Issue #2142).
    fn pick_nearest(
        &self,
        reader: &dyn LexicalIndexReader,
        scope: &NearestScope,
    ) -> Result<Option<Box<dyn Query>>> {
        Ok(self.query.pick_nearest(reader, scope)?.map(|query| {
            Box::new(ConstantScoreQuery {
                query: Arc::from(query),
                boost: self.boost,
            }) as Box<dyn Query>
        }))
    }

    /// The wrapped query's key: the two match the same documents.
    fn cache_key(&self) -> Option<String> {
        self.query.cache_key()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexical::query::matcher::PreComputedMatcher;
    use crate::lexical::query::phrase::PhraseQuery;
    use crate::lexical::query::term::TermQuery;

    /// A query that matches fixed documents, scores them `7.0` and reads the
    /// field `title`.
    #[derive(Debug, Clone)]
    struct FixedQuery {
        docs: Vec<u64>,
        boost: f32,
    }

    impl FixedQuery {
        fn of(docs: &[u64]) -> Self {
            FixedQuery {
                docs: docs.to_vec(),
                boost: 1.0,
            }
        }
    }

    impl Query for FixedQuery {
        fn matcher(&self, _reader: &dyn LexicalIndexReader) -> Result<Box<dyn Matcher>> {
            Ok(Box::new(PreComputedMatcher::new(self.docs.clone())))
        }
        fn scorer(&self, _reader: &dyn LexicalIndexReader) -> Result<Box<dyn Scorer>> {
            Ok(Box::new(ConstantScorer::new(7.0)))
        }
        fn boost(&self) -> f32 {
            self.boost
        }
        fn set_boost(&mut self, boost: f32) {
            self.boost = boost;
        }
        fn description(&self) -> String {
            format!("fixed{:?}", self.docs)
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
        fn field(&self) -> Option<&str> {
            Some("title")
        }
        fn cache_key(&self) -> Option<String> {
            Some(format!("fixed|{:?}", self.docs))
        }
    }

    /// A reader with nothing in it, which `FixedQuery` does not read.
    fn empty_reader() -> crate::lexical::index::inverted::reader::InvertedIndexReader {
        use crate::lexical::index::inverted::reader::{
            InvertedIndexReader, InvertedIndexReaderConfig,
        };
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        InvertedIndexReader::new(vec![], storage, InvertedIndexReaderConfig::default()).unwrap()
    }

    fn matched(query: &dyn Query, reader: &dyn LexicalIndexReader) -> Vec<u64> {
        let mut matcher = query.matcher(reader).unwrap();
        let mut docs = Vec::new();
        while !matcher.is_exhausted() {
            let doc_id = matcher.doc_id();
            if doc_id == u64::MAX {
                break;
            }
            docs.push(doc_id);
            if !matcher.next().unwrap() {
                break;
            }
        }
        docs
    }

    /// Issue #580: it matches what its query matches and scores each match
    /// its boost, 1.0 by default, whatever the wrapped query would score.
    #[test]
    fn it_matches_its_query_and_scores_its_boost() {
        let reader = empty_reader();
        let query = ConstantScoreQuery::new(Box::new(FixedQuery::of(&[2, 5, 9])));
        assert_eq!(matched(&query, &reader), vec![2, 5, 9]);
        let scorer = query.scorer(&reader).unwrap();
        assert_eq!(scorer.score(5, 3.0, Some(10.0)).unwrap(), 1.0);
        assert_eq!(scorer.max_score(), 1.0);

        let boosted = query.clone().with_boost(2.5);
        let scorer = boosted.scorer(&reader).unwrap();
        assert_eq!(scorer.score(9, 1.0, None).unwrap(), 2.5);
        assert_eq!(scorer.max_score(), 2.5);

        let zero = query.with_boost(0.0);
        assert_eq!(
            zero.scorer(&reader).unwrap().score(2, 1.0, None).unwrap(),
            0.0
        );
    }

    /// Issue #580: its cache key is the wrapped query's, since both match
    /// the same documents, and an uncacheable query stays uncacheable.
    #[test]
    fn its_cache_key_is_its_querys() {
        let fixed = FixedQuery::of(&[1, 2]);
        let query = ConstantScoreQuery::new(Box::new(fixed.clone())).with_boost(3.0);
        assert_eq!(query.cache_key(), fixed.cache_key());
        assert!(query.cache_key().is_some());

        let mut uncacheable = crate::lexical::query::boolean::BooleanQuery::new();
        uncacheable.add_must_not(Box::new(TermQuery::new("title", "x")));
        let query = ConstantScoreQuery::new(Box::new(uncacheable));
        assert_eq!(query.cache_key(), None);
    }

    /// Issue #580: the fields, the positional fields and the highlight terms
    /// are the wrapped query's, and field boosts reach it without changing
    /// the constant.
    #[test]
    fn it_passes_its_querys_fields_terms_and_field_boosts_on() {
        let query = ConstantScoreQuery::new(Box::new(TermQuery::new("title", "rust")));
        let mut fields = HashSet::new();
        query.collect_field_refs(&mut fields);
        assert_eq!(fields, HashSet::from(["title".to_string()]));

        let phrase = ConstantScoreQuery::new(Box::new(PhraseQuery::new(
            "body",
            vec!["fast".to_string(), "search".to_string()],
        )));
        let mut positional = HashSet::new();
        phrase.collect_positional_field_refs(&mut positional);
        assert_eq!(positional, HashSet::from(["body".to_string()]));

        let mut terms = Vec::new();
        query.collect_highlight_terms(Some("title"), &mut terms);
        assert_eq!(terms.len(), 1, "{terms:?}");

        let mut boosted = query.with_boost(2.0);
        boosted.apply_field_boosts(&HashMap::from([("title".to_string(), 3.0)]));
        assert_eq!(boosted.boost(), 2.0, "field boosts leave the constant");
        assert_eq!(boosted.query().boost(), 3.0, "they reach the wrapped query");
    }

    /// Issue #580: a boost that is not finite or is negative is rejected,
    /// its own and the wrapped query's, whose boost has no effect; a boost
    /// of 0 is accepted.
    #[test]
    fn it_checks_its_boost_and_its_querys() {
        let ok = ConstantScoreQuery::new(Box::new(FixedQuery::of(&[1]))).with_boost(0.0);
        assert!(ok.validate_boosts().is_ok());

        for boost in [f32::NAN, f32::INFINITY, -1.0, -0.0] {
            let own = ConstantScoreQuery::new(Box::new(FixedQuery::of(&[1]))).with_boost(boost);
            assert!(own.validate_boosts().is_err(), "its own boost {boost}");

            let mut inner = FixedQuery::of(&[1]);
            inner.set_boost(boost);
            let wrapped = ConstantScoreQuery::new(Box::new(inner));
            assert!(
                wrapped.validate_boosts().is_err(),
                "the wrapped query's boost {boost}"
            );
        }
    }

    #[test]
    fn its_description_shows_its_query_and_constant() {
        let query = ConstantScoreQuery::new(Box::new(FixedQuery::of(&[4]))).with_boost(2.0);
        assert_eq!(query.description(), "(fixed[4])^=2");
    }
}
