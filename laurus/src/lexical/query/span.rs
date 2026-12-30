//! Span queries for positional and proximity-based searching.
//!
//! Span queries provide advanced search capabilities based on term positions
//! within documents, enabling complex proximity and phrase searches.

use serde::{Deserialize, Serialize};

use crate::error::{LaurusError, Result};
use crate::lexical::query::matcher::Matcher;
use crate::lexical::query::phrase::{DEFAULT_TERM_POSITIONS_COST, term_positions_cost};
use crate::lexical::query::scorer::Scorer;
use crate::lexical::query::{HighlightTerm, Query, QueryShape};
use crate::lexical::reader::{LexicalIndexReader, PostingIterator};

/// A span represents a term occurrence with position information.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Span {
    /// Start position (inclusive)
    pub start: u32,
    /// End position (exclusive)
    pub end: u32,
    /// Term that generated this span
    pub term: String,
}

impl Span {
    /// Create a new span.
    pub fn new(start: u32, end: u32, term: String) -> Self {
        Span { start, end, term }
    }

    /// Get the length of this span.
    pub fn length(&self) -> u32 {
        self.end.saturating_sub(self.start)
    }

    /// Check if this span overlaps with another span.
    pub fn overlaps(&self, other: &Span) -> bool {
        self.start < other.end && other.start < self.end
    }

    /// Check if this span contains another span.
    pub fn contains(&self, other: &Span) -> bool {
        self.start <= other.start && other.end <= self.end
    }

    /// Get the distance between this span and another span.
    pub fn distance_to(&self, other: &Span) -> u32 {
        if self.overlaps(other) {
            0
        } else if self.end <= other.start {
            other.start - self.end
        } else {
            self.start.saturating_sub(other.end)
        }
    }
}

/// Base trait for span queries.
pub trait SpanQuery: Send + Sync + std::fmt::Debug {
    /// Get spans for a document.
    fn get_spans(&self, doc_id: u64, reader: &dyn LexicalIndexReader) -> Result<Vec<Span>>;

    /// Return the set of candidate doc IDs that *might* match this span query.
    /// The result is an upper bound; actual matches are confirmed by
    /// [`get_spans`](Self::get_spans).
    fn candidate_doc_ids(&self, reader: &dyn LexicalIndexReader) -> Result<Vec<u64>>;

    /// Get the field name this span query operates on.
    fn field_name(&self) -> &str;

    /// Clone this span query.
    fn clone_box(&self) -> Box<dyn SpanQuery>;

    /// Collect the terms this span query matches, for highlighting (#594).
    ///
    /// Composites recurse into every child: a `SpanWithinQuery`'s `exclude`
    /// is a positive proximity requirement, not a negation. Field gating is
    /// the wrapper's job (`SpanQueryWrapper`).
    fn collect_highlight_terms(&self, out: &mut Vec<HighlightTerm>) {
        let _ = out;
    }

    /// Collect the field this span query reads and, for a composite, the
    /// fields its children read (Issue #1635).
    ///
    /// A composite's children may name other fields than the composite
    /// itself, so `SpanQueryWrapper` reports these for the engine's schema
    /// checks (an unknown or non-lexical field, a field without positions)
    /// instead of the composite's own field only. Composites recurse into
    /// every child, as [`Self::collect_highlight_terms`] does.
    fn collect_field_names(&self, out: &mut std::collections::HashSet<String>) {
        out.insert(self.field_name().to_string());
    }

    /// This span query's leaf clauses and nesting (Issue #1965), as
    /// [`Query::shape`] reports a query's: a term is a leaf, and a span query
    /// over others is one level above them.
    fn shape(&self) -> QueryShape {
        QueryShape::LEAF
    }

    /// How this query's spans are made from its terms' positions (Issue
    /// #1936), for a matcher that reads each distinct term's postings once
    /// and checks a document only where every term of the query is.
    ///
    /// The span queries of this module give one when each of their children
    /// does. The default is `None`: a span query implemented elsewhere, and
    /// any span query holding one, is matched all at once by
    /// [`SpanMatcher`], through [`get_spans`](Self::get_spans) and
    /// [`spans_cursor`](Self::spans_cursor), as before.
    ///
    /// A plan must make, on every document, the spans `get_spans` gives:
    /// a query implemented elsewhere that returns another query's plan
    /// must give that query's spans too, or a search finds other documents
    /// and scores than `get_spans` would.
    fn span_plan(&self) -> Option<SpanPlan> {
        None
    }

    /// A cursor over the spans of the documents of `reader`, asked in
    /// ascending order of id (Issue #1885).
    ///
    /// [`SpanMatcher`] asks it for each of its candidates, in order; a
    /// [`SpanQueryWrapper`] matches with one a span query with no
    /// [`span_plan`](Self::span_plan). A term's cursor reads the term's
    /// postings through one iterator, moving it forward, where
    /// [`get_spans`](Self::get_spans) asks the reader for a new iterator
    /// for each document; on a reader of several segments, each new one
    /// looks the term up in every segment and merges their postings. The
    /// composites' cursors combine their children's cursors.
    ///
    /// The default cursor calls [`get_spans`](Self::get_spans) for each
    /// document, so that a span query implemented elsewhere gives the same
    /// spans without one of its own.
    ///
    /// # Arguments
    ///
    /// * `reader` - The reader whose documents the cursor reads.
    ///
    /// # Errors
    ///
    /// Returns an error if the postings of a term cannot be read.
    fn spans_cursor<'a>(
        &'a self,
        reader: &'a dyn LexicalIndexReader,
    ) -> Result<Box<dyn SpanCursor + 'a>> {
        Ok(Box::new(PerDocumentCursor {
            query: self,
            reader,
        }))
    }
}

/// The spans of documents asked in ascending order of id, from
/// [`SpanQuery::spans_cursor`] (Issue #1885).
pub trait SpanCursor {
    /// The spans of the document `doc_id`, as
    /// [`SpanQuery::get_spans`] gives them.
    ///
    /// Each call asks for a larger `doc_id` than the call before, so that a
    /// cursor can read its postings forward.
    ///
    /// # Errors
    ///
    /// Returns an error if the postings cannot be read, or, for a term's
    /// cursor, if `doc_id` is not larger than the one asked before.
    fn spans(&mut self, doc_id: u64) -> Result<Vec<Span>>;
}

/// The default cursor: the query's [`SpanQuery::get_spans`] for each
/// document.
struct PerDocumentCursor<'a, Q: SpanQuery + ?Sized> {
    /// The query whose spans are asked.
    query: &'a Q,
    /// The reader the spans are read from.
    reader: &'a dyn LexicalIndexReader,
}

impl<Q: SpanQuery + ?Sized> SpanCursor for PerDocumentCursor<'_, Q> {
    fn spans(&mut self, doc_id: u64) -> Result<Vec<Span>> {
        self.query.get_spans(doc_id, self.reader)
    }
}

/// A term's cursor: one posting iterator, moved forward over the documents
/// asked.
struct TermCursor<'a> {
    /// The term, which each span carries.
    term: &'a str,
    /// The term's postings, or `None` when the term has none or the
    /// iterator is exhausted. Once `skip_to` returns `false`, the iterator
    /// is exhausted and is not moved again.
    postings: Option<Box<dyn PostingIterator>>,
    /// Whether `postings` is on a posting, after a `skip_to` that returned
    /// `true`.
    positioned: bool,
    /// The document asked last, to keep the ascending order.
    last: Option<u64>,
}

impl SpanCursor for TermCursor<'_> {
    fn spans(&mut self, doc_id: u64) -> Result<Vec<Span>> {
        if self.last.is_some_and(|last| doc_id <= last) {
            return Err(LaurusError::internal(format!(
                "span cursor of term {:?}: document {doc_id} asked after {:?}",
                self.term, self.last
            )));
        }
        self.last = Some(doc_id);
        let Some(postings) = self.postings.as_mut() else {
            return Ok(Vec::new());
        };
        // A posting already at or past `doc_id` is where `skip_to` would
        // land, so it is not asked: the trait does not say that `skip_to`
        // stays put on it, and an implementation that always moves would
        // pass it.
        if !(self.positioned && postings.doc_id() >= doc_id) {
            if !postings.skip_to(doc_id)? {
                self.postings = None;
                return Ok(Vec::new());
            }
            self.positioned = true;
        }
        if postings.doc_id() != doc_id {
            return Ok(Vec::new());
        }
        Ok(term_spans(self.term, postings.positions()?))
    }
}

/// The spans of `term` at `positions`, one position long each, in the
/// order of `positions`.
fn term_spans(term: &str, positions: impl IntoIterator<Item = u64>) -> Vec<Span> {
    positions
        .into_iter()
        .map(|pos| {
            // A valid index can hold position u32::MAX — the writer
            // saturates positions past a large `position_increment_gap` —
            // so the end saturates the same way instead of overflowing
            // (Issue #1224).
            let start = u32::try_from(pos).unwrap_or(u32::MAX);
            Span::new(start, start.saturating_add(1), term.to_string())
        })
        .collect()
}

/// A [`SpanNearQuery`]'s cursor: its clauses' cursors.
struct NearCursor<'a> {
    /// The query, whose slop and order combine the clauses' spans.
    query: &'a SpanNearQuery,
    /// A cursor for each clause, in the clauses' order.
    clauses: Vec<Box<dyn SpanCursor + 'a>>,
}

impl SpanCursor for NearCursor<'_> {
    fn spans(&mut self, doc_id: u64) -> Result<Vec<Span>> {
        let mut all_clause_spans = Vec::with_capacity(self.clauses.len());
        for clause in &mut self.clauses {
            all_clause_spans.push(clause.spans(doc_id)?);
        }
        Ok(self.query.rule().near_spans(&all_clause_spans))
    }
}

/// A [`SpanContainingQuery`]'s cursor: its big and little queries' cursors.
struct ContainingCursor<'a> {
    /// The cursor of the spans that must contain one of `little`'s.
    big: Box<dyn SpanCursor + 'a>,
    /// The cursor of the spans to be contained.
    little: Box<dyn SpanCursor + 'a>,
}

impl SpanCursor for ContainingCursor<'_> {
    fn spans(&mut self, doc_id: u64) -> Result<Vec<Span>> {
        let big_spans = self.big.spans(doc_id)?;
        let little_spans = self.little.spans(doc_id)?;
        Ok(containing_spans(&big_spans, &little_spans))
    }
}

/// The spans of `big_spans` that contain one of `little_spans`, each once.
fn containing_spans(big_spans: &[Span], little_spans: &[Span]) -> Vec<Span> {
    big_spans
        .iter()
        .filter(|big_span| {
            little_spans
                .iter()
                .any(|little_span| big_span.contains(little_span))
        })
        .cloned()
        .collect()
}

/// A [`SpanWithinQuery`]'s cursor: its include and exclude queries'
/// cursors.
struct WithinCursor<'a> {
    /// The largest distance from one of `exclude`'s spans.
    distance: u32,
    /// The cursor of the spans to keep.
    include: Box<dyn SpanCursor + 'a>,
    /// The cursor of the spans they must be near.
    exclude: Box<dyn SpanCursor + 'a>,
}

impl SpanCursor for WithinCursor<'_> {
    fn spans(&mut self, doc_id: u64) -> Result<Vec<Span>> {
        let include_spans = self.include.spans(doc_id)?;
        let exclude_spans = self.exclude.spans(doc_id)?;
        Ok(within_spans(&include_spans, &exclude_spans, self.distance))
    }
}

/// The spans of `include_spans` within `distance` of one of
/// `exclude_spans`.
fn within_spans(include_spans: &[Span], exclude_spans: &[Span], distance: u32) -> Vec<Span> {
    include_spans
        .iter()
        .filter(|include_span| {
            exclude_spans
                .iter()
                .any(|exclude_span| include_span.distance_to(exclude_span) <= distance)
        })
        .cloned()
        .collect()
}

/// A span query that matches a single term.
///
/// A span query has no boost of its own: the search scores the
/// [`SpanQueryWrapper`] around it, so the boost goes on the wrapper, with
/// [`SpanQueryWrapper::boost`]. As in Lucene, a span query inside another
/// only supplies positions (Issue #1569). So this does not compile:
///
/// ```compile_fail,E0599
/// use laurus::lexical::query::span::SpanTermQuery;
///
/// let _ = SpanTermQuery::new("body", "quick").boost(2.0);
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpanTermQuery {
    /// Field to search in
    field: String,
    /// Term to search for
    term: String,
}

impl SpanTermQuery {
    /// Create a new span term query.
    pub fn new<F: Into<String>, T: Into<String>>(field: F, term: T) -> Self {
        SpanTermQuery {
            field: field.into(),
            term: term.into(),
        }
    }

    /// Get the term.
    pub fn term(&self) -> &str {
        &self.term
    }
}

impl SpanQuery for SpanTermQuery {
    fn get_spans(&self, doc_id: u64, reader: &dyn LexicalIndexReader) -> Result<Vec<Span>> {
        if let Some(mut iter) = reader.postings(&self.field, &self.term)?
            && iter.skip_to(doc_id)?
            && iter.doc_id() == doc_id
        {
            return Ok(term_spans(&self.term, iter.positions()?));
        }
        Ok(Vec::new())
    }

    fn candidate_doc_ids(&self, reader: &dyn LexicalIndexReader) -> Result<Vec<u64>> {
        let mut ids = Vec::new();
        if let Some(mut iter) = reader.postings(&self.field, &self.term)? {
            while iter.next()? {
                ids.push(iter.doc_id());
            }
        }
        Ok(ids)
    }

    fn field_name(&self) -> &str {
        &self.field
    }

    fn clone_box(&self) -> Box<dyn SpanQuery> {
        Box::new(self.clone())
    }

    fn collect_highlight_terms(&self, out: &mut Vec<HighlightTerm>) {
        if !self.term.is_empty() {
            out.push(HighlightTerm::Exact(self.term.clone()));
        }
    }

    /// The term's spans, one per position (Issue #1936).
    fn span_plan(&self) -> Option<SpanPlan> {
        Some(SpanPlan(SpanNode::Term((
            self.field.clone(),
            self.term.clone(),
        ))))
    }

    /// One posting iterator for the cursor's documents (Issue #1885).
    fn spans_cursor<'a>(
        &'a self,
        reader: &'a dyn LexicalIndexReader,
    ) -> Result<Box<dyn SpanCursor + 'a>> {
        Ok(Box::new(TermCursor {
            term: &self.term,
            postings: reader.postings(&self.field, &self.term)?,
            positioned: false,
            last: None,
        }))
    }
}

/// A span query that matches terms near each other.
///
/// Like every span query, it has no boost of its own (Issue #1569; see
/// [`SpanTermQuery`]): set it on the [`SpanQueryWrapper`]. So this does not
/// compile:
///
/// ```compile_fail,E0599
/// use laurus::lexical::query::span::SpanNearQuery;
///
/// let _ = SpanNearQuery::new("body", Vec::new(), 0, true).boost(2.0);
/// ```
#[derive(Debug)]
pub struct SpanNearQuery {
    /// Field to search in
    field: String,
    /// Clauses that must appear near each other
    clauses: Vec<Box<dyn SpanQuery>>,
    /// Maximum distance between terms
    slop: u32,
    /// Whether terms must appear in order
    in_order: bool,
}

impl SpanNearQuery {
    /// Create a new span near query.
    pub fn new<F: Into<String>>(
        field: F,
        clauses: Vec<Box<dyn SpanQuery>>,
        slop: u32,
        in_order: bool,
    ) -> Self {
        SpanNearQuery {
            field: field.into(),
            clauses,
            slop,
            in_order,
        }
    }

    /// Get the slop (maximum distance).
    pub fn slop(&self) -> u32 {
        self.slop
    }

    /// Check if terms must be in order.
    pub fn is_in_order(&self) -> bool {
        self.in_order
    }

    /// Get the clauses.
    pub fn clauses(&self) -> &[Box<dyn SpanQuery>] {
        &self.clauses
    }
}

impl SpanQuery for SpanNearQuery {
    fn collect_highlight_terms(&self, out: &mut Vec<HighlightTerm>) {
        for clause in &self.clauses {
            clause.collect_highlight_terms(out);
        }
    }

    fn collect_field_names(&self, out: &mut std::collections::HashSet<String>) {
        out.insert(self.field.clone());
        for clause in &self.clauses {
            clause.collect_field_names(out);
        }
    }

    /// Every clause's, one level down (Issue #1965).
    fn shape(&self) -> QueryShape {
        QueryShape::compound(self.clauses.iter().map(|clause| clause.shape()))
    }

    fn get_spans(&self, doc_id: u64, reader: &dyn LexicalIndexReader) -> Result<Vec<Span>> {
        let all_clause_spans = self
            .clauses
            .iter()
            .map(|clause| clause.get_spans(doc_id, reader))
            .collect::<Result<Vec<_>>>()?;
        Ok(self.rule().near_spans(&all_clause_spans))
    }

    /// One span of each clause's plan, combined by the slop and the order
    /// (Issue #1936).
    fn span_plan(&self) -> Option<SpanPlan> {
        let clauses = self
            .clauses
            .iter()
            .map(|clause| clause.span_plan().map(|plan| plan.0))
            .collect::<Option<Vec<_>>>()?;
        Some(SpanPlan(SpanNode::Near {
            rule: self.rule(),
            clauses,
        }))
    }

    fn candidate_doc_ids(&self, reader: &dyn LexicalIndexReader) -> Result<Vec<u64>> {
        if self.clauses.is_empty() {
            return Ok(Vec::new());
        }
        // SpanNear requires all clauses to match — intersect candidates
        let mut candidates: std::collections::HashSet<u64> = self.clauses[0]
            .candidate_doc_ids(reader)?
            .into_iter()
            .collect();
        for clause in &self.clauses[1..] {
            let clause_ids: std::collections::HashSet<u64> =
                clause.candidate_doc_ids(reader)?.into_iter().collect();
            candidates = candidates.intersection(&clause_ids).copied().collect();
        }
        let mut result: Vec<u64> = candidates.into_iter().collect();
        result.sort_unstable();
        Ok(result)
    }

    fn field_name(&self) -> &str {
        &self.field
    }

    fn clone_box(&self) -> Box<dyn SpanQuery> {
        let cloned_clauses: Vec<Box<dyn SpanQuery>> = self
            .clauses
            .iter()
            .map(|clause| clause.clone_box())
            .collect();

        Box::new(SpanNearQuery {
            field: self.field.clone(),
            clauses: cloned_clauses,
            slop: self.slop,
            in_order: self.in_order,
        })
    }

    /// The clauses' cursors (Issue #1885).
    fn spans_cursor<'a>(
        &'a self,
        reader: &'a dyn LexicalIndexReader,
    ) -> Result<Box<dyn SpanCursor + 'a>> {
        let clauses = self
            .clauses
            .iter()
            .map(|clause| clause.spans_cursor(reader))
            .collect::<Result<Vec<_>>>()?;
        Ok(Box::new(NearCursor {
            query: self,
            clauses,
        }))
    }
}

impl SpanNearQuery {
    /// How the query combines one span of each clause.
    fn rule(&self) -> NearRule {
        NearRule {
            slop: self.slop,
            in_order: self.in_order,
        }
    }
}

/// How a [`SpanNearQuery`] combines one span of each clause (Issue #1936):
/// with at most `slop` positions between them, and in the clauses' order
/// when `in_order`. Its query's spans and its plan's share it.
#[derive(Debug, Clone, Copy)]
struct NearRule {
    /// The largest number of positions between the spans.
    slop: u32,
    /// Whether the spans must start in the clauses' order.
    in_order: bool,
}

impl NearRule {
    /// The spans combined from one span of each clause, for the
    /// combinations that satisfy the slop and the order, given each clause's
    /// spans of one document in `all_clause_spans`.
    fn near_spans(&self, all_clause_spans: &[Vec<Span>]) -> Vec<Span> {
        let mut result_spans = Vec::new();
        self.find_near_spans(all_clause_spans, 0, Vec::new(), &mut result_spans);
        result_spans
    }

    /// Recursively find combinations of spans that satisfy proximity requirements.
    fn find_near_spans(
        &self,
        all_clause_spans: &[Vec<Span>],
        clause_index: usize,
        current_spans: Vec<Span>,
        result_spans: &mut Vec<Span>,
    ) {
        if clause_index >= all_clause_spans.len() {
            // We have spans for all clauses, check if they satisfy proximity
            if self.spans_satisfy_proximity(&current_spans)
                && let Some(combined_span) = self.combine_spans(&current_spans)
            {
                result_spans.push(combined_span);
            }
            return;
        }

        // Try each span from the current clause
        for span in &all_clause_spans[clause_index] {
            let mut new_current = current_spans.clone();
            new_current.push(span.clone());
            self.find_near_spans(
                all_clause_spans,
                clause_index + 1,
                new_current,
                result_spans,
            );
        }
    }

    /// Check if a set of spans satisfies the proximity requirements.
    fn spans_satisfy_proximity(&self, spans: &[Span]) -> bool {
        if spans.len() < 2 {
            return true;
        }

        // Check order requirement
        if self.in_order {
            for i in 0..spans.len() - 1 {
                if spans[i].start > spans[i + 1].start {
                    return false;
                }
            }
        }

        let mut sorted_spans = spans.to_vec();
        sorted_spans.sort_by_key(|s| s.start);

        // Check slop requirement
        let total_span = Span::new(
            sorted_spans[0].start,
            sorted_spans.last().unwrap().end,
            "combined".to_string(),
        );

        // Summed in u64: spans near the top of the u32 position range can
        // together be longer than u32 holds (Issue #1224).
        let term_length: u64 = sorted_spans.iter().map(|s| u64::from(s.length())).sum();
        let gaps = u64::from(total_span.length()).saturating_sub(term_length);

        gaps <= u64::from(self.slop)
    }

    /// Combine multiple spans into a single span covering all of them.
    fn combine_spans(&self, spans: &[Span]) -> Option<Span> {
        if spans.is_empty() {
            return None;
        }

        let start = spans.iter().map(|s| s.start).min().unwrap();
        let end = spans.iter().map(|s| s.end).max().unwrap();
        let terms: Vec<String> = spans.iter().map(|s| s.term.clone()).collect();
        let combined_term = format!("near({})", terms.join(","));

        Some(Span::new(start, end, combined_term))
    }
}

/// A span query that matches the first span that contains the second.
///
/// Like every span query, it has no boost of its own (Issue #1569; see
/// [`SpanTermQuery`]): set it on the [`SpanQueryWrapper`]. So this does not
/// compile:
///
/// ```compile_fail,E0599
/// use laurus::lexical::query::span::{SpanContainingQuery, SpanTermQuery};
///
/// let big = Box::new(SpanTermQuery::new("body", "quick"));
/// let little = Box::new(SpanTermQuery::new("body", "fox"));
/// let _ = SpanContainingQuery::new("body", big, little).boost(2.0);
/// ```
#[derive(Debug)]
pub struct SpanContainingQuery {
    /// Field to search in
    field: String,
    /// The containing span query
    big: Box<dyn SpanQuery>,
    /// The contained span query
    little: Box<dyn SpanQuery>,
}

impl SpanContainingQuery {
    /// Create a new span containing query.
    pub fn new<F: Into<String>>(
        field: F,
        big: Box<dyn SpanQuery>,
        little: Box<dyn SpanQuery>,
    ) -> Self {
        SpanContainingQuery {
            field: field.into(),
            big,
            little,
        }
    }
}

impl SpanQuery for SpanContainingQuery {
    fn collect_highlight_terms(&self, out: &mut Vec<HighlightTerm>) {
        self.big.collect_highlight_terms(out);
        self.little.collect_highlight_terms(out);
    }

    fn collect_field_names(&self, out: &mut std::collections::HashSet<String>) {
        out.insert(self.field.clone());
        self.big.collect_field_names(out);
        self.little.collect_field_names(out);
    }

    /// The big and the little query's, one level down (Issue #1965).
    fn shape(&self) -> QueryShape {
        QueryShape::compound([self.big.shape(), self.little.shape()])
    }

    fn get_spans(&self, doc_id: u64, reader: &dyn LexicalIndexReader) -> Result<Vec<Span>> {
        let big_spans = self.big.get_spans(doc_id, reader)?;
        let little_spans = self.little.get_spans(doc_id, reader)?;
        Ok(containing_spans(&big_spans, &little_spans))
    }

    /// The big plan's spans that contain one of the little plan's (Issue
    /// #1936).
    fn span_plan(&self) -> Option<SpanPlan> {
        Some(SpanPlan(SpanNode::Containing {
            big: Box::new(self.big.span_plan()?.0),
            little: Box::new(self.little.span_plan()?.0),
        }))
    }

    fn candidate_doc_ids(&self, reader: &dyn LexicalIndexReader) -> Result<Vec<u64>> {
        // Union: a document is a candidate if big OR little matches
        let mut candidates: std::collections::HashSet<u64> =
            self.big.candidate_doc_ids(reader)?.into_iter().collect();
        for id in self.little.candidate_doc_ids(reader)? {
            candidates.insert(id);
        }
        let mut result: Vec<u64> = candidates.into_iter().collect();
        result.sort_unstable();
        Ok(result)
    }

    fn field_name(&self) -> &str {
        &self.field
    }

    fn clone_box(&self) -> Box<dyn SpanQuery> {
        Box::new(SpanContainingQuery {
            field: self.field.clone(),
            big: self.big.clone_box(),
            little: self.little.clone_box(),
        })
    }

    /// The big and little queries' cursors (Issue #1885).
    fn spans_cursor<'a>(
        &'a self,
        reader: &'a dyn LexicalIndexReader,
    ) -> Result<Box<dyn SpanCursor + 'a>> {
        Ok(Box::new(ContainingCursor {
            big: self.big.spans_cursor(reader)?,
            little: self.little.spans_cursor(reader)?,
        }))
    }
}

/// A span query that matches spans within a certain distance of another span.
///
/// Like every span query, it has no boost of its own (Issue #1569; see
/// [`SpanTermQuery`]): set it on the [`SpanQueryWrapper`]. So this does not
/// compile:
///
/// ```compile_fail,E0599
/// use laurus::lexical::query::span::{SpanTermQuery, SpanWithinQuery};
///
/// let include = Box::new(SpanTermQuery::new("body", "quick"));
/// let exclude = Box::new(SpanTermQuery::new("body", "fox"));
/// let _ = SpanWithinQuery::new("body", include, exclude, 3).boost(2.0);
/// ```
#[derive(Debug)]
pub struct SpanWithinQuery {
    /// Field to search in
    field: String,
    /// The span query to match
    include: Box<dyn SpanQuery>,
    /// The span query that defines the boundaries
    exclude: Box<dyn SpanQuery>,
    /// Maximum distance from exclude spans
    distance: u32,
}

impl SpanWithinQuery {
    /// Create a new span within query.
    pub fn new<F: Into<String>>(
        field: F,
        include: Box<dyn SpanQuery>,
        exclude: Box<dyn SpanQuery>,
        distance: u32,
    ) -> Self {
        SpanWithinQuery {
            field: field.into(),
            include,
            exclude,
            distance,
        }
    }
}

impl SpanQuery for SpanWithinQuery {
    fn collect_highlight_terms(&self, out: &mut Vec<HighlightTerm>) {
        // `exclude` bounds where `include` may appear; both are matched.
        self.include.collect_highlight_terms(out);
        self.exclude.collect_highlight_terms(out);
    }

    fn collect_field_names(&self, out: &mut std::collections::HashSet<String>) {
        out.insert(self.field.clone());
        self.include.collect_field_names(out);
        self.exclude.collect_field_names(out);
    }

    /// The include and the exclude query's, one level down (Issue #1965).
    fn shape(&self) -> QueryShape {
        QueryShape::compound([self.include.shape(), self.exclude.shape()])
    }

    fn get_spans(&self, doc_id: u64, reader: &dyn LexicalIndexReader) -> Result<Vec<Span>> {
        let include_spans = self.include.get_spans(doc_id, reader)?;
        let exclude_spans = self.exclude.get_spans(doc_id, reader)?;
        Ok(within_spans(&include_spans, &exclude_spans, self.distance))
    }

    /// The include plan's spans within the distance of one of the exclude
    /// plan's (Issue #1936).
    fn span_plan(&self) -> Option<SpanPlan> {
        Some(SpanPlan(SpanNode::Within {
            distance: self.distance,
            include: Box::new(self.include.span_plan()?.0),
            exclude: Box::new(self.exclude.span_plan()?.0),
        }))
    }

    fn candidate_doc_ids(&self, reader: &dyn LexicalIndexReader) -> Result<Vec<u64>> {
        // Union: include candidates union exclude candidates
        let mut candidates: std::collections::HashSet<u64> = self
            .include
            .candidate_doc_ids(reader)?
            .into_iter()
            .collect();
        for id in self.exclude.candidate_doc_ids(reader)? {
            candidates.insert(id);
        }
        let mut result: Vec<u64> = candidates.into_iter().collect();
        result.sort_unstable();
        Ok(result)
    }

    fn field_name(&self) -> &str {
        &self.field
    }

    fn clone_box(&self) -> Box<dyn SpanQuery> {
        Box::new(SpanWithinQuery {
            field: self.field.clone(),
            include: self.include.clone_box(),
            exclude: self.exclude.clone_box(),
            distance: self.distance,
        })
    }

    /// The include and exclude queries' cursors (Issue #1885).
    fn spans_cursor<'a>(
        &'a self,
        reader: &'a dyn LexicalIndexReader,
    ) -> Result<Box<dyn SpanCursor + 'a>> {
        Ok(Box::new(WithinCursor {
            distance: self.distance,
            include: self.include.spans_cursor(reader)?,
            exclude: self.exclude.spans_cursor(reader)?,
        }))
    }
}

/// A wrapper that adapts a SpanQuery to the regular Query interface.
///
/// A document scores its number of spans times the boost. A span query of
/// this module is matched in two phases (Issue #1936): a search finds the
/// documents that hold every term of the query, and only on those it asks
/// about does it read the terms' positions, once each, to make the spans.
/// A span query implemented elsewhere, or holding one, which gives no
/// [`SpanQuery::span_plan`], is matched all at once by [`SpanMatcher`].
#[derive(Debug)]
pub struct SpanQueryWrapper {
    /// The underlying span query
    span_query: Box<dyn SpanQuery>,
    /// Boost factor
    boost: f32,
}

impl SpanQueryWrapper {
    /// Create a new span query wrapper.
    pub fn new(span_query: Box<dyn SpanQuery>) -> Self {
        SpanQueryWrapper {
            span_query,
            boost: 1.0,
        }
    }

    /// Set the boost of the span query: it multiplies the score.
    ///
    /// This is the only boost of a span query. The span queries the wrapper
    /// holds have none of their own, since they only supply positions, as in
    /// Lucene (Issue #1569).
    ///
    /// ```
    /// use laurus::lexical::Query;
    /// use laurus::lexical::query::span::{SpanQueryWrapper, SpanTermQuery};
    ///
    /// let query = SpanQueryWrapper::new(Box::new(SpanTermQuery::new("body", "quick"))).boost(2.0);
    /// assert_eq!(Query::boost(&query), 2.0);
    /// ```
    pub fn boost(mut self, boost: f32) -> Self {
        self.boost = boost;
        self
    }

    /// Get the underlying span query.
    pub fn span_query(&self) -> &dyn SpanQuery {
        self.span_query.as_ref()
    }

    /// The span query's matcher in two phases (Issue #1936): moved to its
    /// first match, or with `approximate` not moved to a match, for a
    /// consumer that moves it in two phases. `None` for a span query with
    /// no plan.
    ///
    /// # Errors
    ///
    /// Returns an error if a term's postings or statistics, or a
    /// candidate's positions, cannot be read.
    fn two_phase_span_matcher(
        &self,
        reader: &dyn LexicalIndexReader,
        approximate: bool,
    ) -> Result<Option<TwoPhaseSpanMatcher>> {
        let Some(plan) = self.span_query.span_plan() else {
            return Ok(None);
        };
        let mut matcher = TwoPhaseSpanMatcher::unpositioned(plan, reader)?;
        if matcher.doc != u64::MAX {
            if approximate {
                matcher.approximate_from(matcher.doc)?;
            } else {
                matcher.seek_from(matcher.doc)?;
            }
        }
        Ok(Some(matcher))
    }
}

/// Call `found` with each candidate of `span_query` that has spans in
/// `reader` and their number, in ascending order of id.
///
/// The spans are read through one cursor (Issue #1885), which takes the
/// documents in ascending order, once each. The candidates of the span
/// queries of this module already are; another implementation's may not be,
/// so they are sorted and deduplicated first. Without candidates, no cursor
/// is built, as it would only look its terms up again.
///
/// # Errors
///
/// Returns an error if reading the candidates or their spans fails.
fn for_each_span_match(
    span_query: &dyn SpanQuery,
    reader: &dyn LexicalIndexReader,
    mut found: impl FnMut(u64, usize),
) -> Result<()> {
    let mut candidates = span_query.candidate_doc_ids(reader)?;
    if candidates.is_empty() {
        return Ok(());
    }
    candidates.sort_unstable();
    candidates.dedup();
    let mut cursor = span_query.spans_cursor(reader)?;
    for doc_id in candidates {
        let spans = cursor.spans(doc_id)?;
        if !spans.is_empty() {
            found(doc_id, spans.len());
        }
    }
    Ok(())
}

impl SpanMatcher {
    /// Find the documents of `reader` in which `span_query` has spans, and
    /// their number of spans.
    ///
    /// # Errors
    ///
    /// Returns an error if reading the candidates or their spans fails.
    pub fn new(span_query: Box<dyn SpanQuery>, reader: &dyn LexicalIndexReader) -> Result<Self> {
        let (mut matches, mut counts) = (Vec::new(), Vec::new());
        for_each_span_match(span_query.as_ref(), reader, |doc_id, count| {
            matches.push(doc_id);
            counts.push(count);
        })?;

        // Initialize current_index=0 like PhraseMatcher so that is_exhausted() works correctly from the start.
        let current_doc_id = matches.first().copied().unwrap_or(u64::MAX);
        Ok(SpanMatcher {
            matches,
            counts,
            current_index: 0,
            current_doc_id,
        })
    }
}

/// A matcher that finds documents containing spans, all of them when it is
/// made.
///
/// [`SpanQueryWrapper`] matches a span query with it when the query gives
/// no [`SpanQuery::span_plan`]: one implemented elsewhere, or one holding
/// such a query. It reports a match's number of spans as its frequency
/// (Issue #1936), which [`SpanScorer`] scores.
#[derive(Debug)]
pub struct SpanMatcher {
    /// Matching document IDs.
    matches: Vec<u64>,
    /// Each match's number of spans.
    counts: Vec<usize>,
    /// Current position in the matches.
    current_index: usize,
    /// Current document ID.
    current_doc_id: u64,
}

impl Matcher for SpanMatcher {
    fn doc_id(&self) -> u64 {
        if self.current_index >= self.matches.len() {
            u64::MAX
        } else {
            self.current_doc_id
        }
    }

    fn next(&mut self) -> Result<bool> {
        self.current_index += 1;

        if self.current_index >= self.matches.len() {
            self.current_doc_id = u64::MAX;
            Ok(false)
        } else {
            self.current_doc_id = self.matches[self.current_index];
            Ok(true)
        }
    }

    fn skip_to(&mut self, target: u64) -> Result<bool> {
        while self.current_index < self.matches.len() && self.matches[self.current_index] < target {
            self.current_index += 1;
        }

        if self.current_index >= self.matches.len() {
            self.current_doc_id = u64::MAX;
            Ok(false)
        } else {
            self.current_doc_id = self.matches[self.current_index];
            Ok(true)
        }
    }

    fn is_exhausted(&self) -> bool {
        self.current_index >= self.matches.len()
    }

    fn cost(&self) -> u64 {
        self.matches.len() as u64
    }

    /// The current match's number of spans (Issue #1936).
    fn term_freq(&self) -> u64 {
        self.counts
            .get(self.current_index)
            .map_or(0, |&count| count as u64)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// A scorer for span queries: a document scores its number of spans, which
/// the query's matcher reports as its frequency, times the boost (Issue
/// #1936).
///
/// It reads nothing, so it does not know the largest number of spans and
/// reports no bound: [`Scorer::max_score`] is infinite, as Lucene's span
/// scorer's is, unless the boost is 0, and a top-k search skips no
/// document by a span query's bound. The bound used to be the largest
/// number of spans times the boost (Issue #1691), which took a pass over
/// every match when the scorer was made.
#[derive(Debug)]
pub struct SpanScorer {
    /// The factor of every score.
    boost: f32,
}

impl SpanScorer {
    /// A scorer of a document's number of spans times `boost`.
    pub fn new(boost: f32) -> Self {
        SpanScorer { boost }
    }
}

impl Scorer for SpanScorer {
    /// `term_freq`, the document's number of spans from the span query's
    /// matcher, times the boost.
    fn score(&self, _doc_id: u64, term_freq: f32, _field_length: Option<f32>) -> Result<f32> {
        Ok(term_freq * self.boost)
    }

    fn boost(&self) -> f32 {
        self.boost
    }

    fn set_boost(&mut self, boost: f32) {
        self.boost = boost;
    }

    /// Infinite, as the scorer does not count the spans up front, but 0
    /// when the boost is, as every score is then. A search compares bounds
    /// with its competitive score only by `<=`, so it skips no document by
    /// an infinite bound, and the block bounds default to this one.
    fn max_score(&self) -> f32 {
        if self.boost == 0.0 {
            0.0
        } else {
            f32::INFINITY
        }
    }

    fn name(&self) -> &'static str {
        "SpanScorer"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// How a span query makes its spans from its terms' positions (Issue
/// #1936), from [`SpanQuery::span_plan`].
///
/// Only the span queries of this module make one: a term's spans, and how
/// a near, a containing and a within query combine their children's. A span
/// query has no alternative clauses, so a document with spans holds every
/// term of the plan, and a matcher checks only the documents that hold them
/// all, reading each distinct term's positions there once.
#[derive(Debug)]
pub struct SpanPlan(SpanNode<(String, String)>);

/// A node of a span plan, its terms as `T`: their field and term, or their
/// index among the plan's distinct terms.
#[derive(Debug)]
enum SpanNode<T> {
    /// A term's spans, one per position.
    Term(T),
    /// One span of each clause, combined by the rule.
    Near {
        rule: NearRule,
        clauses: Vec<SpanNode<T>>,
    },
    /// The big spans that contain a little one.
    Containing {
        big: Box<SpanNode<T>>,
        little: Box<SpanNode<T>>,
    },
    /// The include spans within `distance` of an exclude one.
    Within {
        distance: u32,
        include: Box<SpanNode<T>>,
        exclude: Box<SpanNode<T>>,
    },
}

impl SpanNode<(String, String)> {
    /// The node with each distinct field and term replaced by its index in
    /// `terms`, which it extends in the order the terms first appear; `None`
    /// when a near of no clauses, which has no spans, leaves the whole tree
    /// without any, since every node needs a span of each of its children.
    fn indexed(self, terms: &mut Vec<(String, String)>) -> Option<SpanNode<usize>> {
        Some(match self {
            SpanNode::Term(term) => {
                let index = match terms.iter().position(|known| *known == term) {
                    Some(index) => index,
                    None => {
                        terms.push(term);
                        terms.len() - 1
                    }
                };
                SpanNode::Term(index)
            }
            SpanNode::Near { rule, clauses } => {
                if clauses.is_empty() {
                    return None;
                }
                let clauses = clauses
                    .into_iter()
                    .map(|clause| clause.indexed(terms))
                    .collect::<Option<Vec<_>>>()?;
                SpanNode::Near { rule, clauses }
            }
            SpanNode::Containing { big, little } => SpanNode::Containing {
                big: Box::new(big.indexed(terms)?),
                little: Box::new(little.indexed(terms)?),
            },
            SpanNode::Within {
                distance,
                include,
                exclude,
            } => SpanNode::Within {
                distance,
                include: Box::new(include.indexed(terms)?),
                exclude: Box::new(exclude.indexed(terms)?),
            },
        })
    }
}

impl SpanNode<usize> {
    /// The node's spans on a document, given each distinct term's
    /// positions there in `positions`, by index, and its field and term in
    /// `terms`: the spans `get_spans` makes from the same positions.
    fn spans(&self, terms: &[(String, String)], positions: &[Vec<u64>]) -> Vec<Span> {
        match self {
            SpanNode::Term(index) => {
                term_spans(&terms[*index].1, positions[*index].iter().copied())
            }
            SpanNode::Near { rule, clauses } => {
                let all_clause_spans: Vec<Vec<Span>> = clauses
                    .iter()
                    .map(|clause| clause.spans(terms, positions))
                    .collect();
                rule.near_spans(&all_clause_spans)
            }
            SpanNode::Containing { big, little } => containing_spans(
                &big.spans(terms, positions),
                &little.spans(terms, positions),
            ),
            SpanNode::Within {
                distance,
                include,
                exclude,
            } => within_spans(
                &include.spans(terms, positions),
                &exclude.spans(terms, positions),
                *distance,
            ),
        }
    }
}

/// A span query's matcher in two phases (Issue #1936), moving as a
/// phrase's two-phase matcher does.
///
/// The approximation is the conjunction of the plan's distinct terms: a
/// document that holds every one of them, found by aligning one posting
/// iterator per term, the term with the fewest documents leading. A
/// candidate's positions are read, once per term, and its spans made from
/// them only as [`Matcher::next`] or [`Matcher::skip_to`] moves the matcher,
/// or as a consumer that moves it in two phases asks [`Matcher::matches`]:
/// a conjunction, an exclusion or a scorer checks it only where every
/// clause's approximation agrees. An approximate move moves each term once,
/// in the order the terms are aligned, and stops on the document of the
/// first term that goes past the target, a lower bound of the next
/// candidate.
///
/// It reports a match's number of spans as its frequency, which
/// [`SpanScorer`] scores.
#[derive(Debug)]
struct TwoPhaseSpanMatcher {
    /// How the spans are made, the terms by their index in `terms`.
    plan: Option<SpanNode<usize>>,
    /// The plan's distinct terms: their field and term.
    terms: Vec<(String, String)>,
    /// Each term's posting iterator, while it has postings left.
    postings: Vec<Option<Box<dyn PostingIterator>>>,
    /// The document each term's iterator is on, `u64::MAX` once it ran out.
    term_docs: Vec<u64>,
    /// The order the terms are aligned in: the fewest documents first, so
    /// the others skip furthest.
    order: Vec<usize>,
    /// One positions buffer per term, reused across documents.
    buffers: Vec<Vec<u64>>,
    /// The current match, or `u64::MAX` once there is none left. After an
    /// approximate move, a candidate or a lower bound of the next one, not
    /// confirmed.
    doc: u64,
    /// Whether `doc` is a confirmed match.
    confirmed: bool,
    /// Whether every term is on `doc`, which makes it a candidate.
    aligned: bool,
    /// The current match's number of spans; 0 while `doc` is not confirmed.
    count: usize,
    /// The documents of the term with the fewest: an upper bound on the
    /// matches.
    cost: u64,
    /// The expected cost of checking a candidate (see
    /// [`Matcher::match_cost`]).
    match_cost: f32,
}

impl TwoPhaseSpanMatcher {
    /// The matcher of `plan` on `reader` with its terms on their first
    /// postings, on the first document of the term with the fewest; with no
    /// document when the plan has no spans or a term has no postings. The
    /// terms are looked up in the order they first appear, and none is moved
    /// before every one is found: a term missing from the index leaves the
    /// terms after it not looked up and none moved. The match cost is the
    /// sum of the terms' position costs, as Lucene sums a phrase's.
    ///
    /// # Errors
    ///
    /// Returns an error if a term's postings or statistics cannot be read.
    fn unpositioned(plan: SpanPlan, reader: &dyn LexicalIndexReader) -> Result<Self> {
        let mut terms = Vec::new();
        let plan = plan.0.indexed(&mut terms);
        let mut postings = Vec::with_capacity(terms.len());
        if plan.is_some() {
            for (field, term) in &terms {
                match reader.postings(field, term)? {
                    Some(iterator) => postings.push(Some(iterator)),
                    None => break,
                }
            }
        }
        let mut matchable = plan.is_some() && !terms.is_empty() && postings.len() == terms.len();
        let mut term_docs = vec![u64::MAX; terms.len()];
        if matchable {
            for (iterator, doc) in postings.iter_mut().zip(&mut term_docs) {
                if let Some(postings) = iterator
                    && postings.next()?
                {
                    *doc = postings.doc_id();
                }
                if *doc == u64::MAX {
                    matchable = false;
                    break;
                }
            }
        }
        if !matchable {
            return Ok(TwoPhaseSpanMatcher {
                plan: None,
                terms: Vec::new(),
                postings: Vec::new(),
                term_docs: Vec::new(),
                order: Vec::new(),
                buffers: Vec::new(),
                doc: u64::MAX,
                confirmed: false,
                aligned: false,
                count: 0,
                cost: 0,
                match_cost: 0.0,
            });
        }
        let costs: Vec<u64> = postings
            .iter()
            .map(|iterator| iterator.as_ref().map_or(0, |iterator| iterator.cost()))
            .collect();
        let mut order: Vec<usize> = (0..terms.len()).collect();
        order.sort_by_key(|&term| costs[term]);
        let mut match_cost = 0.0_f32;
        for (field, term) in &terms {
            match_cost += reader
                .term_info(field, term)?
                .map_or(DEFAULT_TERM_POSITIONS_COST, |info| {
                    term_positions_cost(info.total_freq, info.doc_freq)
                });
        }
        Ok(TwoPhaseSpanMatcher {
            plan,
            buffers: vec![Vec::new(); terms.len()],
            terms,
            postings,
            doc: term_docs[order[0]],
            term_docs,
            cost: costs[order[0]],
            order,
            confirmed: false,
            aligned: false,
            count: 0,
            match_cost,
        })
    }

    /// Move the iterator of term `term` to `target` or past it, unless it is
    /// there already, and return the document it is on, `u64::MAX` once it
    /// ran out; an iterator that ran out is not moved again.
    fn advance_term(&mut self, term: usize, target: u64) -> Result<u64> {
        if self.term_docs[term] < target {
            let doc = match self.postings[term].as_mut() {
                Some(iterator) => {
                    if iterator.skip_to(target)? {
                        iterator.doc_id()
                    } else {
                        u64::MAX
                    }
                }
                None => u64::MAX,
            };
            if doc == u64::MAX {
                self.postings[term] = None;
            }
            self.term_docs[term] = doc;
        }
        Ok(self.term_docs[term])
    }

    /// Move to the first match at or after `target`, or past the last one,
    /// writing the document, its confirmation and its number of spans only
    /// where it ends; the terms' iterators move as it goes.
    fn seek_from(&mut self, mut target: u64) -> Result<bool> {
        if !self.confirmed {
            // The terms are about to move off the document.
            self.aligned = false;
        }
        loop {
            if target == u64::MAX {
                self.doc = u64::MAX;
                self.unconfirm();
                return Ok(false);
            }
            // Move every term to `target` or past it; a term past it moves
            // the target, and the alignment starts over from there.
            let mut aligned = true;
            for index in 0..self.order.len() {
                let doc = self.advance_term(self.order[index], target)?;
                if doc != target {
                    target = doc;
                    aligned = false;
                    break;
                }
            }
            if !aligned {
                continue;
            }
            if let Some(count) = self.span_count()? {
                self.doc = target;
                self.confirmed = true;
                self.aligned = true;
                self.count = count;
                return Ok(true);
            }
            target = target.saturating_add(1);
        }
    }

    /// Move the approximation to `target` or past it: each term once, the
    /// term with the fewest postings first. On the first term past `target`,
    /// stop there, on a lower bound of the next candidate, with the terms
    /// after it not moved. The document is not confirmed.
    fn approximate_from(&mut self, target: u64) -> Result<u64> {
        self.unconfirm();
        if target == u64::MAX {
            self.doc = u64::MAX;
            return Ok(u64::MAX);
        }
        for index in 0..self.order.len() {
            let doc = self.advance_term(self.order[index], target)?;
            if doc != target {
                self.doc = doc;
                return Ok(doc);
            }
        }
        self.doc = target;
        self.aligned = true;
        Ok(target)
    }

    /// Whether every term is on `doc`, moving the terms behind it there; a
    /// term that goes past it leaves `doc` as it is, a lower bound still.
    fn align_on_doc(&mut self) -> Result<bool> {
        if self.aligned {
            return Ok(true);
        }
        let target = self.doc;
        for index in 0..self.order.len() {
            if self.advance_term(self.order[index], target)? != target {
                return Ok(false);
            }
        }
        self.aligned = true;
        Ok(true)
    }

    /// The number of spans on the document every term is on, made from the
    /// terms' positions there, each term's read once, or `None` when it has
    /// none. The positions are taken as `get_spans` takes them, neither
    /// sorted nor deduplicated, so that the spans are its. A term without
    /// positions there (a document indexed without them) rules the document
    /// out, since every term is needed; the terms after it are not read.
    fn span_count(&mut self) -> Result<Option<usize>> {
        #[cfg(test)]
        crate::lexical::query::phrase::test_hooks::record_candidate_checked();
        for (iterator, buffer) in self.postings.iter().zip(&mut self.buffers) {
            buffer.clear();
            if let Some(iterator) = iterator {
                iterator.positions_into(buffer)?;
            }
            if buffer.is_empty() {
                return Ok(None);
            }
        }
        let Some(plan) = &self.plan else {
            return Ok(None);
        };
        let count = plan.spans(&self.terms, &self.buffers).len();
        Ok((count > 0).then_some(count))
    }

    /// Forget the current document's confirmation, its alignment and its
    /// number of spans.
    fn unconfirm(&mut self) {
        self.confirmed = false;
        self.aligned = false;
        self.count = 0;
    }
}

impl Matcher for TwoPhaseSpanMatcher {
    fn doc_id(&self) -> u64 {
        self.doc
    }

    fn next(&mut self) -> Result<bool> {
        if self.doc == u64::MAX {
            return Ok(false);
        }
        self.seek_from(self.doc + 1)
    }

    /// Move to the first match at or after `target`. On a document not
    /// confirmed, at or past `target`, the search starts from that
    /// document.
    fn skip_to(&mut self, target: u64) -> Result<bool> {
        if self.doc == u64::MAX {
            return Ok(false);
        }
        if self.doc >= target && self.confirmed {
            return Ok(true);
        }
        self.seek_from(target.max(self.doc))
    }

    fn is_two_phase(&self) -> bool {
        true
    }

    fn approximate_next(&mut self) -> Result<u64> {
        if self.doc == u64::MAX {
            return Ok(u64::MAX);
        }
        self.approximate_from(self.doc + 1)
    }

    fn approximate_advance(&mut self, target: u64) -> Result<u64> {
        if self.doc >= target {
            return Ok(self.doc);
        }
        self.approximate_from(target)
    }

    fn approximation_on_doc(&mut self) -> Result<bool> {
        if self.doc == u64::MAX {
            return Ok(false);
        }
        if self.confirmed {
            return Ok(true);
        }
        self.align_on_doc()
    }

    fn matches(&mut self) -> Result<bool> {
        if self.doc == u64::MAX {
            return Ok(false);
        }
        if self.confirmed {
            return Ok(true);
        }
        if !self.align_on_doc()? {
            return Ok(false);
        }
        match self.span_count()? {
            Some(count) => {
                self.confirmed = true;
                self.count = count;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    fn match_cost(&self) -> f32 {
        self.match_cost
    }

    fn cost(&self) -> u64 {
        self.cost
    }

    fn is_exhausted(&self) -> bool {
        self.doc == u64::MAX
    }

    /// The current match's number of spans, which [`SpanScorer`] scores.
    fn term_freq(&self) -> u64 {
        self.count as u64
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl Query for SpanQueryWrapper {
    /// The span query's two-phase matcher on its first match (Issue
    /// #1936), or for a span query with no plan, a [`SpanMatcher`], which
    /// finds every match when it is made.
    fn matcher(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Matcher>> {
        Ok(match self.two_phase_span_matcher(reader, false)? {
            Some(matcher) => Box::new(matcher),
            None => Box::new(SpanMatcher::new(self.span_query.clone_box(), reader)?),
        })
    }

    /// The span query's two-phase matcher, not moved to a match (Issue
    /// #1936); `None` for a span query with no plan.
    fn two_phase_matcher(
        &self,
        reader: &dyn LexicalIndexReader,
    ) -> Result<Option<Box<dyn Matcher>>> {
        Ok(self
            .two_phase_span_matcher(reader, true)?
            .map(|matcher| Box::new(matcher) as Box<dyn Matcher>))
    }

    /// A scorer of each match's number of spans, which the matcher reports,
    /// times the boost; it reads nothing.
    fn scorer(&self, _reader: &dyn LexicalIndexReader) -> Result<Box<dyn Scorer>> {
        Ok(Box::new(SpanScorer::new(self.boost)))
    }

    fn boost(&self) -> f32 {
        self.boost
    }

    fn set_boost(&mut self, boost: f32) {
        self.boost = boost;
    }

    /// The span query's leaf clauses and nesting (Issue #1965).
    fn shape(&self) -> QueryShape {
        self.span_query.shape()
    }

    fn clone_box(&self) -> Box<dyn Query> {
        Box::new(SpanQueryWrapper {
            span_query: self.span_query.clone_box(),
            boost: self.boost,
        })
    }

    fn description(&self) -> String {
        format!("SpanQueryWrapper({})", self.span_query.field_name())
    }

    fn is_empty(&self, _reader: &dyn LexicalIndexReader) -> Result<bool> {
        // For now, assume span queries are never empty
        Ok(false)
    }

    fn cost(&self, _reader: &dyn LexicalIndexReader) -> Result<u64> {
        // Return a default cost for now
        Ok(1)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    /// Every field the span and its children read (Issue #1635), so the
    /// engine rejects a child on an unknown or non-lexical field too.
    fn collect_field_refs(&self, out: &mut std::collections::HashSet<String>) {
        self.span_query.collect_field_names(out);
    }

    /// Every field the span and its children read: each needs positions.
    fn collect_positional_field_refs(&self, out: &mut std::collections::HashSet<String>) {
        self.span_query.collect_field_names(out);
    }

    fn collect_highlight_terms(&self, field: Option<&str>, out: &mut Vec<HighlightTerm>) {
        if field.is_none_or(|f| f == self.span_query.field_name()) {
            self.span_query.collect_highlight_terms(out);
        }
    }

    /// The terms of the span's plan, which a segment looks up for the
    /// matcher's match cost (Issue #2025). A span query without a plan is
    /// matched through `get_spans`, which looks no statistics up.
    fn collect_scored_terms(&self, out: &mut Vec<(String, String)>) {
        if let Some(plan) = self.span_query.span_plan() {
            let mut terms = Vec::new();
            let _ = plan.0.indexed(&mut terms);
            out.extend(terms);
        }
    }
}

/// Builder for creating complex span queries.
#[derive(Debug)]
pub struct SpanQueryBuilder {
    field: String,
}

impl SpanQueryBuilder {
    /// Create a new span query builder.
    pub fn new<F: Into<String>>(field: F) -> Self {
        SpanQueryBuilder {
            field: field.into(),
        }
    }

    /// Create a span term query.
    pub fn term<T: Into<String>>(&self, term: T) -> SpanTermQuery {
        SpanTermQuery::new(&self.field, term)
    }

    /// Create a span near query.
    pub fn near(
        &self,
        clauses: Vec<Box<dyn SpanQuery>>,
        slop: u32,
        in_order: bool,
    ) -> SpanNearQuery {
        SpanNearQuery::new(&self.field, clauses, slop, in_order)
    }

    /// Create a span containing query.
    pub fn containing(
        &self,
        big: Box<dyn SpanQuery>,
        little: Box<dyn SpanQuery>,
    ) -> SpanContainingQuery {
        SpanContainingQuery::new(&self.field, big, little)
    }

    /// Create a span within query.
    pub fn within(
        &self,
        include: Box<dyn SpanQuery>,
        exclude: Box<dyn SpanQuery>,
        distance: u32,
    ) -> SpanWithinQuery {
        SpanWithinQuery::new(&self.field, include, exclude, distance)
    }

    /// Create a phrase query using span near with zero slop.
    pub fn phrase(&self, terms: Vec<String>) -> SpanNearQuery {
        let clauses: Vec<Box<dyn SpanQuery>> = terms
            .into_iter()
            .map(|term| Box::new(self.term(term)) as Box<dyn SpanQuery>)
            .collect();

        self.near(clauses, 0, true)
    }

    /// Create a proximity query using span near.
    pub fn proximity(&self, terms: Vec<String>, slop: u32) -> SpanNearQuery {
        let clauses: Vec<Box<dyn SpanQuery>> = terms
            .into_iter()
            .map(|term| Box::new(self.term(term)) as Box<dyn SpanQuery>)
            .collect();

        self.near(clauses, slop, false)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[test]
    fn test_span_operations() {
        let span1 = Span::new(5, 10, "hello".to_string());
        let span2 = Span::new(8, 12, "world".to_string());
        let span3 = Span::new(15, 20, "test".to_string());

        assert_eq!(span1.length(), 5);
        assert!(span1.overlaps(&span2));
        assert!(!span1.overlaps(&span3));
        assert_eq!(span1.distance_to(&span3), 5);
        assert_eq!(span1.distance_to(&span2), 0); // overlapping
    }

    #[test]
    fn test_span_containment() {
        let big_span = Span::new(0, 20, "sentence".to_string());
        let small_span = Span::new(5, 10, "word".to_string());
        let outside_span = Span::new(25, 30, "other".to_string());

        assert!(big_span.contains(&small_span));
        assert!(!big_span.contains(&outside_span));
        assert!(!small_span.contains(&big_span));
    }

    #[test]
    fn test_span_term_query() {
        let query = SpanTermQuery::new("content", "hello");

        assert_eq!(query.field_name(), "content");
        assert_eq!(query.term(), "hello");
    }

    #[test]
    fn test_span_near_query() {
        let term1 = Box::new(SpanTermQuery::new("content", "hello")) as Box<dyn SpanQuery>;
        let term2 = Box::new(SpanTermQuery::new("content", "world")) as Box<dyn SpanQuery>;

        let near_query = SpanNearQuery::new("content", vec![term1, term2], 5, true);

        assert_eq!(near_query.field_name(), "content");
        assert_eq!(near_query.slop(), 5);
        assert!(near_query.is_in_order());
        assert_eq!(near_query.clauses().len(), 2);
    }

    #[test]
    fn test_span_query_builder() {
        let builder = SpanQueryBuilder::new("content");

        // Test term query
        let term_query = builder.term("hello");
        assert_eq!(term_query.field_name(), "content");
        assert_eq!(term_query.term(), "hello");

        // Test phrase query
        let phrase_query = builder.phrase(vec!["hello".to_string(), "world".to_string()]);
        assert_eq!(phrase_query.field_name(), "content");
        assert_eq!(phrase_query.slop(), 0);
        assert!(phrase_query.is_in_order());

        // Test proximity query
        let proximity_query = builder.proximity(vec!["hello".to_string(), "world".to_string()], 10);
        assert_eq!(proximity_query.field_name(), "content");
        assert_eq!(proximity_query.slop(), 10);
        assert!(!proximity_query.is_in_order());
    }

    #[test]
    fn test_span_query_wrapper() {
        let span_query = Box::new(SpanTermQuery::new("content", "hello")) as Box<dyn SpanQuery>;
        let wrapper = SpanQueryWrapper::new(span_query).boost(1.5);

        assert_eq!(wrapper.boost, 1.5);
        assert_eq!(wrapper.span_query().field_name(), "content");
    }

    #[test]
    fn test_span_proximity_checking() {
        let query = SpanNearQuery::new(
            "content",
            vec![], // Empty for this test
            3,      // slop = 3
            false,  // not in order
        );

        // Test spans that should satisfy proximity (distance = 2, which is <= slop of 3)
        let spans = vec![
            Span::new(0, 1, "hello".to_string()),
            Span::new(3, 4, "world".to_string()),
        ];
        assert!(query.rule().spans_satisfy_proximity(&spans));

        // Test spans that should not satisfy proximity (distance = 5, which is > slop of 3)
        let spans = vec![
            Span::new(0, 1, "hello".to_string()),
            Span::new(6, 7, "world".to_string()),
        ];
        assert!(!query.rule().spans_satisfy_proximity(&spans));
    }

    /// A reader holding one posting, at doc 0, with the given positions.
    #[derive(Debug)]
    struct PositionsReader(Vec<u32>);

    impl LexicalIndexReader for PositionsReader {
        fn doc_count(&self) -> u64 {
            1
        }
        fn max_doc(&self) -> u64 {
            1
        }
        fn is_deleted(&self, _doc_id: u64) -> bool {
            false
        }
        fn document(
            &self,
            _doc_id: u64,
        ) -> Result<Option<crate::lexical::core::document::Document>> {
            Ok(None)
        }
        fn term_info(
            &self,
            _field: &str,
            _term: &str,
        ) -> Result<Option<crate::lexical::reader::ReaderTermInfo>> {
            Ok(None)
        }
        fn postings(
            &self,
            _field: &str,
            _term: &str,
        ) -> Result<Option<Box<dyn crate::lexical::reader::PostingIterator>>> {
            use crate::lexical::index::inverted::core::posting::Posting;
            use crate::lexical::index::inverted::reader::InvertedIndexPostingIterator;

            Ok(Some(Box::new(InvertedIndexPostingIterator::new(vec![
                Posting::with_positions(0, self.0.clone()),
            ]))))
        }
        fn field_stats(&self, _field: &str) -> Result<Option<crate::lexical::reader::FieldStats>> {
            Ok(None)
        }
        fn close(&mut self) -> Result<()> {
            Ok(())
        }
        fn is_closed(&self) -> bool {
            false
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// A valid index can hold position `u32::MAX` — the writer saturates
    /// positions past a large `position_increment_gap` — so its span
    /// saturates the same way instead of overflowing (Issue #1224).
    #[test]
    fn a_term_at_position_u32_max_yields_a_saturated_span() {
        let query = SpanTermQuery::new("body", "t");
        let spans = query
            .get_spans(0, &PositionsReader(vec![7, u32::MAX]))
            .unwrap();
        assert_eq!(
            spans,
            vec![
                Span::new(7, 8, "t".to_string()),
                Span::new(u32::MAX, u32::MAX, "t".to_string()),
            ]
        );
    }

    /// Span lengths are summed without overflowing u32 (Issue #1224).
    #[test]
    fn proximity_holds_for_spans_longer_together_than_u32() {
        let query = SpanNearQuery::new("content", vec![], 0, false);
        // Overlapping spans, u32::MAX and u32::MAX - 1 long: no gap between them.
        let spans = vec![
            Span::new(0, u32::MAX, "hello".to_string()),
            Span::new(1, u32::MAX, "world".to_string()),
        ];
        assert!(query.rule().spans_satisfy_proximity(&spans));
    }

    /// Issue #1936: a document scores its number of spans, which its
    /// matcher reports as its frequency, times the boost, even past 100
    /// spans, and a later boost too. The scorer counts nothing, so it
    /// reports no bound, as Lucene's span scorer reports none, but 0 with a
    /// boost of 0 (the bound was the largest count times the boost, Issue
    /// #1691).
    #[test]
    fn a_span_scores_its_number_of_spans_and_has_no_bound() {
        use std::sync::Arc;

        use crate::analysis::analyzer::standard::StandardAnalyzer;
        use crate::data::Document;
        use crate::lexical::InvertedIndexConfig;
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::inverted::InvertedIndex;
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexConfig {
            analyzer: Arc::new(StandardAnalyzer::new().unwrap()),
            ..Default::default()
        };
        let index = InvertedIndex::create(storage, config).unwrap();
        let mut writer = index.writer().unwrap();
        // Doc 0 holds "world" 150 times, doc 1 200 times.
        for times in [150, 200] {
            let text = vec!["world"; times].join(" ");
            writer
                .add_document(Document::builder().add_text("content", text).build())
                .unwrap();
        }
        writer.commit().unwrap();
        let reader = index.reader().unwrap();

        let query =
            SpanQueryWrapper::new(Box::new(SpanTermQuery::new("content", "world"))).boost(2.0);
        let (mut matcher, mut scorer) = query.matcher_scorer(reader.as_ref()).unwrap();
        let mut found = Vec::new();
        while !matcher.is_exhausted() {
            found.push((
                matcher.doc_id(),
                matcher.term_freq(),
                matcher.score_input().unwrap(),
            ));
            matcher.next().unwrap();
        }
        assert_eq!(found, [(0, 150, 150.0), (1, 200, 200.0)]);
        let scores = |scorer: &dyn Scorer| -> Vec<f32> {
            found
                .iter()
                .map(|&(doc_id, _, freq)| scorer.score(doc_id, freq, None).unwrap())
                .collect()
        };
        assert_eq!(scores(scorer.as_ref()), [300.0, 400.0]);
        assert_eq!(scorer.max_score(), f32::INFINITY);

        scorer.set_boost(3.0);
        assert_eq!(scores(scorer.as_ref()), [450.0, 600.0]);
        assert_eq!(scorer.max_score(), f32::INFINITY);

        // Every score is 0 with a boost of 0, which bounds them.
        scorer.set_boost(0.0);
        assert_eq!(scores(scorer.as_ref()), [0.0, 0.0]);
        assert_eq!(scorer.max_score(), 0.0);
    }

    /// The words of document `i` of [`span_store`]: `alpha` and `beta` in
    /// four orders and distances, then `gamma` and a second `alpha` in every
    /// third document, with no `beta` in every fifth, and no `alpha` but
    /// `delta` in every seventh.
    fn span_words(i: u64) -> Vec<&'static str> {
        let mut words = match i % 4 {
            0 => vec!["alpha", "beta"],
            1 => vec!["beta", "alpha"],
            2 => vec!["alpha", "pad", "beta"],
            _ => vec!["beta", "pad", "pad", "alpha"],
        };
        if i.is_multiple_of(3) {
            words.extend(["gamma", "alpha"]);
        }
        if i.is_multiple_of(5) {
            words.retain(|word| *word != "beta");
        }
        if i.is_multiple_of(7) {
            words.retain(|word| *word != "alpha");
            words.push("delta");
        }
        words
    }

    /// The words of document 10 once [`span_store`] writes it again.
    const REWRITTEN_SPAN_WORDS: [&str; 4] = ["beta", "alpha", "pad", "alpha"];

    /// The words of each live document of [`span_store`], by id.
    fn live_span_words() -> Vec<(u64, Vec<&'static str>)> {
        (0..60u64)
            .filter(|i| ![4, 25].contains(i))
            .map(|i| match i {
                10 => (i, REWRITTEN_SPAN_WORDS.to_vec()),
                _ => (i, span_words(i)),
            })
            .collect()
    }

    /// A store of 60 documents of [`span_words`] in `body`, committed in
    /// `segments` parts, for the tests of Issue #1885. Documents 4 and 25
    /// are deleted, and document 10 is written again, as
    /// [`REWRITTEN_SPAN_WORDS`], in the last part.
    fn span_store(segments: u64) -> crate::lexical::store::LexicalStore {
        use std::sync::Arc;

        use crate::lexical::core::field::{FieldOption, TextOption};
        use crate::lexical::index::inverted::reader::InvertedIndexReader;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = LexicalIndexConfig::builder()
            .add_field("body", FieldOption::Text(TextOption::default()))
            .build();
        let store = LexicalStore::new(storage, config).unwrap();
        let doc = |words: &[&str]| {
            crate::data::Document::builder()
                .add_text("body", words.join(" "))
                .build()
        };
        for i in 0..60u64 {
            store.upsert_document(i, doc(&span_words(i))).unwrap();
            if i == 59 {
                store
                    .upsert_document(10, doc(&REWRITTEN_SPAN_WORDS))
                    .unwrap();
            }
            if (i + 1) % (60 / segments) == 0 {
                store.commit().unwrap();
            }
        }
        for id in [4u64, 25] {
            store.delete_document_by_internal_id(id).unwrap();
        }
        store.commit().unwrap();
        let reader = store.reader_for_tests().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        assert_eq!(inverted.segment_count() as u64, segments);
        store
    }

    fn span_term(term: &str) -> Box<dyn SpanQuery> {
        Box::new(SpanTermQuery::new("body", term))
    }

    fn span_near(
        clauses: Vec<Box<dyn SpanQuery>>,
        slop: u32,
        in_order: bool,
    ) -> Box<dyn SpanQuery> {
        Box::new(SpanNearQuery::new("body", clauses, slop, in_order))
    }

    /// A span query of the tests of Issue #1885, with its name and what the
    /// test expects of its terms.
    type NamedSpanQuery<T> = (&'static str, Box<dyn SpanQuery>, T);

    /// The span queries of the tests of Issue #1885, one of each type and a
    /// nested one, each with how many times each of its terms appears in it.
    fn span_queries() -> Vec<NamedSpanQuery<Vec<(&'static str, usize)>>> {
        let alpha_beta = || vec![span_term("alpha"), span_term("beta")];
        vec![
            ("term", span_term("alpha"), vec![("alpha", 1)]),
            (
                "near in order",
                span_near(alpha_beta(), 0, true),
                vec![("alpha", 1), ("beta", 1)],
            ),
            (
                "near out of order",
                span_near(alpha_beta(), 2, false),
                vec![("alpha", 1), ("beta", 1)],
            ),
            (
                "containing",
                Box::new(SpanContainingQuery::new(
                    "body",
                    span_near(alpha_beta(), 2, true),
                    span_term("pad"),
                )),
                vec![("alpha", 1), ("beta", 1), ("pad", 1)],
            ),
            (
                "within",
                Box::new(SpanWithinQuery::new(
                    "body",
                    span_term("gamma"),
                    span_term("alpha"),
                    1,
                )),
                vec![("gamma", 1), ("alpha", 1)],
            ),
            (
                "nested",
                Box::new(SpanWithinQuery::new(
                    "body",
                    span_near(vec![span_term("beta"), span_term("alpha")], 3, true),
                    span_term("gamma"),
                    2,
                )),
                vec![("beta", 1), ("alpha", 1), ("gamma", 1)],
            ),
        ]
    }

    /// A posting iterator that fails when it is moved after it returned
    /// `false`, which its trait asks no caller to do, and when `skip_to`
    /// targets a document at or before the posting it is on, where its
    /// trait does not say whether it stays put or moves on. Its `doc_id` and
    /// `positions` panic when it is not on a posting, where its trait gives
    /// them no meaning.
    #[derive(Debug)]
    struct StrictPostings {
        inner: Box<dyn crate::lexical::reader::PostingIterator>,
        done: bool,
        /// The document of the posting it is on, after a move that
        /// returned `true`.
        on: Option<u64>,
    }

    impl StrictPostings {
        fn step(
            &mut self,
            target: Option<u64>,
            step: impl FnOnce(&mut dyn crate::lexical::reader::PostingIterator) -> Result<bool>,
        ) -> Result<bool> {
            if self.done {
                return Err(crate::error::LaurusError::internal(
                    "a posting iterator was moved after it returned false",
                ));
            }
            if let (Some(target), Some(on)) = (target, self.on)
                && target <= on
            {
                return Err(crate::error::LaurusError::internal(format!(
                    "skip_to({target}) on a posting iterator already on document {on}"
                )));
            }
            let more = step(self.inner.as_mut())?;
            self.done = !more;
            self.on = more.then(|| self.inner.doc_id());
            Ok(more)
        }
    }

    impl crate::lexical::reader::PostingIterator for StrictPostings {
        fn doc_id(&self) -> u64 {
            assert!(
                self.on.is_some(),
                "doc_id() of an iterator not on a posting"
            );
            self.inner.doc_id()
        }
        fn term_freq(&self) -> u64 {
            self.inner.term_freq()
        }
        fn positions(&self) -> Result<Vec<u64>> {
            assert!(
                self.on.is_some(),
                "positions() of an iterator not on a posting"
            );
            self.inner.positions()
        }
        fn next(&mut self) -> Result<bool> {
            self.step(None, |inner| inner.next())
        }
        fn skip_to(&mut self, target: u64) -> Result<bool> {
            self.step(Some(target), |inner| inner.skip_to(target))
        }
        fn cost(&self) -> u64 {
            self.inner.cost()
        }
    }

    /// A reader that counts, by term, the posting iterators asked of the
    /// reader it wraps, and hands them out as [`StrictPostings`].
    #[derive(Debug)]
    struct CountingPostingsReader {
        inner: std::sync::Arc<dyn LexicalIndexReader>,
        asked: std::sync::Mutex<HashMap<String, usize>>,
    }

    impl LexicalIndexReader for CountingPostingsReader {
        fn doc_count(&self) -> u64 {
            self.inner.doc_count()
        }
        fn max_doc(&self) -> u64 {
            self.inner.max_doc()
        }
        fn is_deleted(&self, doc_id: u64) -> bool {
            self.inner.is_deleted(doc_id)
        }
        fn document(
            &self,
            doc_id: u64,
        ) -> Result<Option<crate::lexical::core::document::Document>> {
            self.inner.document(doc_id)
        }
        fn term_info(
            &self,
            field: &str,
            term: &str,
        ) -> Result<Option<crate::lexical::reader::ReaderTermInfo>> {
            self.inner.term_info(field, term)
        }
        fn postings(
            &self,
            field: &str,
            term: &str,
        ) -> Result<Option<Box<dyn crate::lexical::reader::PostingIterator>>> {
            *self
                .asked
                .lock()
                .unwrap()
                .entry(term.to_string())
                .or_default() += 1;
            Ok(self.inner.postings(field, term)?.map(|inner| {
                Box::new(StrictPostings {
                    inner,
                    done: false,
                    on: None,
                }) as Box<dyn crate::lexical::reader::PostingIterator>
            }))
        }
        fn field_stats(&self, field: &str) -> Result<Option<crate::lexical::reader::FieldStats>> {
            self.inner.field_stats(field)
        }
        fn close(&mut self) -> Result<()> {
            Ok(())
        }
        fn is_closed(&self) -> bool {
            false
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// Issue #1936: a span query's matcher, moved to its first match or not,
    /// asks the reader for one posting iterator per distinct term, however
    /// many times the term appears in the query and however many candidates
    /// there are, and none after a term with no postings; its scorer asks
    /// for none. Drained, the matchers move no iterator after it returned
    /// `false`, nor `skip_to` one to a document it is already on or past.
    /// This holds on 3 segments and on 10, whose merged iterators take
    /// another form. The matcher and the scorer asked two per term each
    /// before (Issue #1885).
    #[test]
    fn a_span_matcher_asks_one_postings_per_distinct_term() {
        let mut cases: Vec<NamedSpanQuery<HashMap<String, usize>>> = span_queries()
            .into_iter()
            .map(|(name, query, terms)| {
                let asked = terms
                    .iter()
                    .map(|(term, _)| (term.to_string(), 1))
                    .collect();
                (name, query, asked)
            })
            .collect();
        cases.push((
            "repeated term",
            span_near(
                vec![span_term("alpha"), span_term("alpha"), span_term("beta")],
                2,
                false,
            ),
            HashMap::from([("alpha".to_string(), 1), ("beta".to_string(), 1)]),
        ));
        cases.push((
            "absent term",
            span_term("omega"),
            HashMap::from([("omega".to_string(), 1)]),
        ));
        cases.push((
            "absent term before another",
            span_near(
                vec![span_term("alpha"), span_term("omega"), span_term("beta")],
                1,
                true,
            ),
            HashMap::from([("alpha".to_string(), 1), ("omega".to_string(), 1)]),
        ));
        let mut wrong = Vec::new();
        for segments in [3u64, 10] {
            let store = span_store(segments);
            let reader = store.reader_for_tests().unwrap();
            for (name, query, expected) in &cases {
                let wrapper = SpanQueryWrapper::new(query.clone_box());
                for part in ["matcher", "two-phase matcher", "scorer"] {
                    let counting = CountingPostingsReader {
                        inner: std::sync::Arc::clone(&reader),
                        asked: Default::default(),
                    };
                    let drained = match part {
                        "scorer" => wrapper.scorer(&counting).map(drop),
                        _ => {
                            let matcher = match part {
                                "matcher" => wrapper.matcher(&counting).map(Some),
                                _ => wrapper.two_phase_matcher(&counting),
                            };
                            matcher.and_then(|matcher| {
                                let mut matcher = matcher
                                    .ok_or_else(|| LaurusError::internal("no two-phase matcher"))?;
                                while !matcher.is_exhausted() {
                                    matcher.next()?;
                                }
                                Ok(())
                            })
                        }
                    };
                    let asked = counting.asked.into_inner().unwrap();
                    let want = match part {
                        "scorer" => HashMap::new(),
                        _ => expected.clone(),
                    };
                    if drained.is_err() || asked != want {
                        wrong.push(format!(
                            "{name}, {part}, {segments} segments: {drained:?}, asked {asked:?}, \
                             expected {want:?}"
                        ));
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// #1885: a [`SpanMatcher`], which matches a span query with no plan,
    /// asks the reader for two posting iterators per term, one for the
    /// candidates and one for the spans, however many candidates there are,
    /// and only the first when there is none. It moves no iterator after it
    /// returned `false`, nor `skip_to` one to a document it is already on or
    /// past. This holds on 3 segments and on 10, whose merged iterators take
    /// another form. (Issue #1936 kept this half of the test of the matcher
    /// and the scorer, now that the scorer asks for nothing.)
    #[test]
    fn the_full_span_matcher_asks_two_postings_per_term() {
        let mut cases: Vec<NamedSpanQuery<HashMap<String, usize>>> = span_queries()
            .into_iter()
            .map(|(name, query, terms)| {
                let asked = terms
                    .iter()
                    .map(|(term, times)| (term.to_string(), 2 * times))
                    .collect();
                (name, query, asked)
            })
            .collect();
        cases.push((
            "absent term",
            span_term("omega"),
            HashMap::from([("omega".to_string(), 1)]),
        ));
        let mut wrong = Vec::new();
        for segments in [3u64, 10] {
            let store = span_store(segments);
            let reader = store.reader_for_tests().unwrap();
            for (name, query, expected) in &cases {
                let counting = CountingPostingsReader {
                    inner: std::sync::Arc::clone(&reader),
                    asked: Default::default(),
                };
                let built = SpanMatcher::new(query.clone_box(), &counting).map(drop);
                let asked = counting.asked.into_inner().unwrap();
                if built.is_err() || &asked != expected {
                    wrong.push(format!(
                        "{name}, {segments} segments: {built:?}, asked {asked:?}, \
                         expected {expected:?}"
                    ));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// #1885: a term's cursor takes the documents in ascending order. A
    /// document not after the one asked before is an error, not a silent
    /// answer from an iterator that cannot go back, and the cursor goes on
    /// from the last document it took.
    #[test]
    fn a_term_cursor_refuses_a_document_out_of_order() {
        let store = span_store(3);
        let reader = store.reader_for_tests().unwrap();
        let query = SpanTermQuery::new("body", "alpha");
        let mut cursor = query.spans_cursor(reader.as_ref()).unwrap();

        assert!(
            !cursor.spans(6).unwrap().is_empty(),
            "document 6 holds alpha"
        );
        for doc_id in [6, 2] {
            let spans = cursor.spans(doc_id);
            assert!(spans.is_err(), "document {doc_id} after 6: {spans:?}");
        }
        assert!(
            !cursor.spans(8).unwrap().is_empty(),
            "document 8 holds alpha"
        );
    }

    /// A span query implemented as another crate would: with the required
    /// methods only, so that its cursor is the default one, which asks
    /// `get_spans` for each document. It finds what its term finds.
    #[derive(Debug, Clone)]
    struct PlainSpanTerm(SpanTermQuery);

    impl SpanQuery for PlainSpanTerm {
        fn get_spans(&self, doc_id: u64, reader: &dyn LexicalIndexReader) -> Result<Vec<Span>> {
            self.0.get_spans(doc_id, reader)
        }
        fn candidate_doc_ids(&self, reader: &dyn LexicalIndexReader) -> Result<Vec<u64>> {
            self.0.candidate_doc_ids(reader)
        }
        fn field_name(&self) -> &str {
            self.0.field_name()
        }
        fn clone_box(&self) -> Box<dyn SpanQuery> {
            Box::new(self.clone())
        }
    }

    /// #1885: for every type of span query, and a near holding a span query
    /// with the default cursor, a cursor gives each candidate the spans
    /// `get_spans` gives it, and the documents a matcher finds, their number
    /// of spans, which the matcher reports as their frequency (Issue
    /// #1936), the scores a scorer gives them from it and the hits of a
    /// search, fanned out over the segments, are those of `get_spans` over
    /// the candidates. This holds
    /// on one segment, and on 3 and 10 with deleted documents and one
    /// written again. For a term, a near of adjacent terms and the within
    /// query, they are also those counted in the documents' words.
    #[test]
    fn span_cursors_find_the_spans_get_spans_finds() {
        use crate::lexical::LexicalSearchRequest;

        let mut queries: Vec<(&str, Box<dyn SpanQuery>)> = span_queries()
            .into_iter()
            .map(|(name, query, _)| (name, query))
            .collect();
        queries.push((
            "near of a plain term",
            span_near(
                vec![
                    Box::new(PlainSpanTerm(SpanTermQuery::new("body", "alpha"))),
                    span_term("beta"),
                ],
                1,
                true,
            ),
        ));
        let words = live_span_words();
        let counted = |count: &dyn Fn(&[&str]) -> usize| -> Vec<(u64, f32)> {
            words
                .iter()
                .map(|(id, words)| (*id, count(words) as f32))
                .filter(|&(_, n)| n > 0.0)
                .collect()
        };
        let alphas = counted(&|words| words.iter().filter(|w| **w == "alpha").count());
        let adjacent = counted(&|words| {
            words
                .windows(2)
                .filter(|pair| pair == &["alpha", "beta"])
                .count()
        });
        // The within query's: each `gamma` within 1 of an `alpha`.
        let gammas_near_alpha = counted(&|words| {
            let spans_of = |word: &str| -> Vec<Span> {
                (0u32..)
                    .zip(words)
                    .filter(|(_, w)| **w == word)
                    .map(|(at, _)| Span::new(at, at + 1, word.to_string()))
                    .collect()
            };
            let alphas = spans_of("alpha");
            spans_of("gamma")
                .iter()
                .filter(|gamma| alphas.iter().any(|alpha| gamma.distance_to(alpha) <= 1))
                .count()
        });

        let mut wrong = Vec::new();
        for segments in [1u64, 3, 10] {
            let store = span_store(segments);
            let reader = store.reader_for_tests().unwrap();
            for (name, query) in &queries {
                let what = format!("{name}, {segments} segments");
                let mut candidates = query.candidate_doc_ids(reader.as_ref()).unwrap();
                candidates.sort_unstable();
                candidates.dedup();
                let mut cursor = query.spans_cursor(reader.as_ref()).unwrap();
                let mut expected = Vec::new();
                for doc_id in candidates {
                    let spans = query.get_spans(doc_id, reader.as_ref()).unwrap();
                    let from_cursor = cursor.spans(doc_id).unwrap();
                    if from_cursor != spans {
                        wrong.push(format!(
                            "{what}, document {doc_id}: cursor {from_cursor:?}, \
                             get_spans {spans:?}"
                        ));
                    }
                    if !spans.is_empty() {
                        expected.push((doc_id, spans.len() as f32));
                    }
                }
                if expected.is_empty() {
                    wrong.push(format!("{what}: nothing matches, so nothing is compared"));
                }
                let oracle = match *name {
                    "term" => Some(&alphas),
                    "near in order" => Some(&adjacent),
                    "within" => Some(&gammas_near_alpha),
                    _ => None,
                };
                if let Some(oracle) = oracle
                    && &expected != oracle
                {
                    wrong.push(format!(
                        "{what}: get_spans {expected:?}, the words {oracle:?}"
                    ));
                }

                // Issue #1936: both matchers report each match's number of
                // spans as its frequency, which the scorer scores.
                let wrapper = SpanQueryWrapper::new(query.clone_box());
                let scorer = wrapper.scorer(reader.as_ref()).unwrap();
                let matchers: [(&str, Box<dyn Matcher>); 2] = [
                    (
                        "SpanMatcher",
                        Box::new(SpanMatcher::new(query.clone_box(), reader.as_ref()).unwrap()),
                    ),
                    (
                        "the wrapper's matcher",
                        wrapper.matcher(reader.as_ref()).unwrap(),
                    ),
                ];
                for (part, mut matcher) in matchers {
                    let (mut freqs, mut scored) = (Vec::new(), Vec::new());
                    while !matcher.is_exhausted() {
                        let doc_id = matcher.doc_id();
                        let freq = matcher.score_input().unwrap();
                        if freq != matcher.term_freq() as f32 {
                            wrong.push(format!(
                                "{what}, {part}, document {doc_id}: frequency {}, weighted {freq}",
                                matcher.term_freq()
                            ));
                        }
                        freqs.push((doc_id, matcher.term_freq() as f32));
                        scored.push((doc_id, scorer.score(doc_id, freq, None).unwrap()));
                        matcher.next().unwrap();
                    }
                    if freqs != expected {
                        wrong.push(format!(
                            "{what}, {part}: frequencies {freqs:?}, expected {expected:?}"
                        ));
                    }
                    if scored != expected {
                        wrong.push(format!(
                            "{what}, {part}: matched {scored:?}, expected {expected:?}"
                        ));
                    }
                }

                let request =
                    LexicalSearchRequest::new(Box::new(SpanQueryWrapper::new(query.clone_box())))
                        .limit(100);
                let mut hits: Vec<(u64, f32)> = store
                    .search(request)
                    .unwrap()
                    .hits
                    .iter()
                    .map(|hit| (hit.doc_id, hit.score))
                    .collect();
                hits.sort_by_key(|&(doc_id, _)| doc_id);
                if hits != expected {
                    wrong.push(format!("{what}: hits {hits:?}, expected {expected:?}"));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    // Issue #1936: span queries matched in two phases.

    use crate::lexical::query::boolean::BooleanQuery;
    use crate::lexical::query::graph_phrase::test_support::{Lcg, WORDS, random_texts};
    use crate::lexical::query::graph_phrase::tests::{
        OracleMatcher, confirmed_moves_disagree, two_phase_moves_disagree,
    };
    use crate::lexical::query::phrase::term_positions_cost;
    use crate::lexical::query::phrase::test_hooks::candidates_checked;
    use crate::lexical::query::phrase::tests::CountingReader;
    use crate::lexical::query::term::TermQuery;
    use crate::lexical::store::LexicalStore;

    /// Issue #1936: a reader of `docs`, each a body and a title, indexed as
    /// one segment with a whitespace analyzer; doc ids follow the order of
    /// `docs`, and an empty title is left out.
    fn two_field_index(docs: &[(&str, &str)]) -> std::sync::Arc<dyn LexicalIndexReader> {
        use std::sync::Arc;

        use crate::analysis::analyzer::pipeline::PipelineAnalyzer;
        use crate::analysis::tokenizer::whitespace::WhitespaceTokenizer;
        use crate::data::Document;
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::config::InvertedIndexConfig;
        use crate::lexical::index::inverted::InvertedIndex;
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexConfig {
            analyzer: Arc::new(PipelineAnalyzer::new(Arc::new(WhitespaceTokenizer::new()))),
            ..Default::default()
        };
        let index = InvertedIndex::create(storage, config).unwrap();
        let mut writer = index.writer().unwrap();
        for (body, title) in docs {
            let mut doc = Document::builder().add_text("body", *body);
            if !title.is_empty() {
                doc = doc.add_text("title", *title);
            }
            writer.add_document(doc.build()).unwrap();
        }
        writer.commit().unwrap();
        index.reader().unwrap()
    }

    /// Issue #1936: a reader of one segment holding each of `texts` as its
    /// body.
    fn body_index(texts: &[&str]) -> std::sync::Arc<dyn LexicalIndexReader> {
        let docs: Vec<(&str, &str)> = texts.iter().map(|text| (*text, "")).collect();
        two_field_index(&docs)
    }

    /// Issue #1936: a store of `docs`, each a body and a title, committed
    /// every 10 documents, with every seventh document deleted, and its
    /// reader over the segments.
    fn two_field_store(
        docs: &[(String, String)],
    ) -> (LexicalStore, std::sync::Arc<dyn LexicalIndexReader>) {
        use std::sync::Arc;

        use crate::analysis::analyzer::pipeline::PipelineAnalyzer;
        use crate::analysis::tokenizer::whitespace::WhitespaceTokenizer;
        use crate::data::Document;
        use crate::lexical::store::config::LexicalIndexConfig;
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = LexicalIndexConfig::builder()
            .analyzer(Arc::new(PipelineAnalyzer::new(Arc::new(
                WhitespaceTokenizer::new(),
            ))))
            .build();
        let store = LexicalStore::new(storage, config).unwrap();
        for (id, (body, title)) in docs.iter().enumerate() {
            let doc = Document::builder()
                .add_text("body", body.as_str())
                .add_text("title", title.as_str())
                .build();
            store.upsert_document(id as u64, doc).unwrap();
            if (id + 1) % 10 == 0 {
                store.commit().unwrap();
            }
        }
        for id in (0..docs.len() as u64).step_by(7) {
            store.delete_document_by_internal_id(id).unwrap();
        }
        store.commit().unwrap();
        let reader = store.reader_for_tests().unwrap();
        (store, reader)
    }

    /// Issue #1936: `count` random documents, each a body and a title of the
    /// random texts' words.
    fn random_docs(rng: &mut Lcg, count: usize) -> Vec<(String, String)> {
        let bodies = random_texts(rng, count);
        let titles = random_texts(rng, count);
        bodies.into_iter().zip(titles).collect()
    }

    /// Issue #1936: 40 random documents, as one segment of an index for an
    /// even `case`, and as four segments of a store with every seventh
    /// document deleted for an odd one, which is returned to keep it.
    fn random_reader(
        rng: &mut Lcg,
        case: u32,
    ) -> (Option<LexicalStore>, std::sync::Arc<dyn LexicalIndexReader>) {
        let docs = random_docs(rng, 40);
        if case.is_multiple_of(2) {
            let docs: Vec<(&str, &str)> = docs
                .iter()
                .map(|(body, title)| (body.as_str(), title.as_str()))
                .collect();
            (None, two_field_index(&docs))
        } else {
            let (store, reader) = two_field_store(&docs);
            (Some(store), reader)
        }
    }

    /// Issue #1936: what a random span tree holds.
    #[derive(Default)]
    struct TreeFacts {
        /// Whether a leaf is a span query implemented elsewhere.
        plain: bool,
        /// Whether it holds a containing query.
        containing: bool,
        /// Whether it holds a within query.
        within: bool,
        /// Whether it holds a near of no clauses.
        empty_near: bool,
        /// The field and term of every leaf.
        leaves: Vec<(&'static str, &'static str)>,
    }

    impl TreeFacts {
        /// The kinds of tree these facts make it, among those the random
        /// trees must cover: with a containing query, a within query, an
        /// empty near, a leaf on `title`, and a term in two leaves.
        fn kinds(&self) -> [bool; 5] {
            let mut leaves = self.leaves.clone();
            leaves.sort_unstable();
            let before = leaves.len();
            leaves.dedup();
            [
                self.containing,
                self.within,
                self.empty_near,
                self.leaves.iter().any(|(field, _)| *field == "title"),
                leaves.len() < before,
            ]
        }
    }

    /// Issue #1936: a random span tree of depth up to `depth` over the words
    /// of the random texts and "z", which no text holds: terms, one in six
    /// on `title` and one in ten implemented elsewhere, nears of 0 to 3
    /// clauses, slops 0 to 3 and either order, containing queries and within
    /// queries of distances 0 to 2.
    fn random_span(rng: &mut Lcg, depth: u32, facts: &mut TreeFacts) -> Box<dyn SpanQuery> {
        let kind = if depth == 0 { 0 } else { rng.below(6) };
        match kind {
            0 | 1 => {
                let word = WORDS[rng.below(WORDS.len() as u64) as usize];
                let field = if rng.below(6) == 0 { "title" } else { "body" };
                facts.leaves.push((field, word));
                let term = SpanTermQuery::new(field, word);
                if rng.below(10) == 0 {
                    facts.plain = true;
                    Box::new(PlainSpanTerm(term))
                } else {
                    Box::new(term)
                }
            }
            2 | 3 => {
                let count = if rng.below(10) == 0 {
                    facts.empty_near = true;
                    0
                } else {
                    1 + rng.below(3)
                };
                let clauses = (0..count)
                    .map(|_| random_span(rng, depth - 1, facts))
                    .collect();
                let slop = rng.below(4) as u32;
                Box::new(SpanNearQuery::new("body", clauses, slop, rng.below(2) == 0))
            }
            4 => {
                facts.containing = true;
                let big = random_span(rng, depth - 1, facts);
                let little = random_span(rng, depth - 1, facts);
                Box::new(SpanContainingQuery::new("body", big, little))
            }
            _ => {
                facts.within = true;
                let include = random_span(rng, depth - 1, facts);
                let exclude = random_span(rng, depth - 1, facts);
                let distance = rng.below(3) as u32;
                Box::new(SpanWithinQuery::new("body", include, exclude, distance))
            }
        }
    }

    /// Issue #1936: the matches of `query` on `reader` by `get_spans` over
    /// every live document: each document with spans, its number of spans,
    /// and that number as the frequency its scorer scores.
    fn span_reference(
        query: &dyn SpanQuery,
        reader: &dyn LexicalIndexReader,
    ) -> Vec<(u64, u32, f32)> {
        (0..reader.max_doc())
            .filter(|&doc_id| !reader.is_deleted(doc_id))
            .filter_map(|doc_id| {
                let count = query.get_spans(doc_id, reader).unwrap().len();
                (count > 0).then_some((doc_id, count as u32, count as f32))
            })
            .collect()
    }

    /// Issue #1936: the documents of `reader` that hold each of `leaves`, a
    /// field and a term, in the order of `leaves`.
    fn leaf_documents(
        reader: &dyn LexicalIndexReader,
        leaves: &[(&str, &str)],
    ) -> Vec<std::collections::BTreeSet<u64>> {
        leaves
            .iter()
            .map(|(field, term)| {
                let mut docs = std::collections::BTreeSet::new();
                if let Some(mut postings) = reader.postings(field, term).unwrap() {
                    while postings.next().unwrap() {
                        docs.insert(postings.doc_id());
                    }
                }
                docs
            })
            .collect()
    }

    /// Issue #1936: on random span trees, over one segment and over four
    /// with deleted documents, a span query's matcher lands on the documents
    /// `get_spans` gives spans, with their number as its frequency and the
    /// same bits of its weighted frequency, under a random mix of `next` and
    /// `skip_to`, read through a reader that fails on a misuse of its
    /// posting iterators. A tree holding a span query implemented elsewhere
    /// has no two-phase matcher.
    #[test]
    fn span_matchers_match_as_get_spans_on_random_trees() {
        let mut rng = Lcg(19363);
        let (mut trees, mut matched, mut several) = (0, 0, 0);
        let mut kinds = [(0usize, 0usize); 5];
        for case in 0..60 {
            let (_store, reader) = random_reader(&mut rng, case);
            for _ in 0..6 {
                let mut facts = TreeFacts::default();
                let span = random_span(&mut rng, 3, &mut facts);
                let wrapper = SpanQueryWrapper::new(span.clone_box());
                let reference = span_reference(span.as_ref(), reader.as_ref());
                let counting = CountingReader::new(reader.clone());
                let mut matcher = wrapper.matcher(&counting).unwrap();
                if let Some(fault) =
                    confirmed_moves_disagree(matcher.as_mut(), &reference, &mut rng)
                {
                    panic!("case {case}, {span:?}: {fault}");
                }
                if facts.plain {
                    assert!(
                        wrapper.two_phase_matcher(&counting).unwrap().is_none(),
                        "case {case}, {span:?}"
                    );
                }
                trees += 1;
                matched += usize::from(!reference.is_empty());
                several += usize::from(reference.iter().any(|found| found.1 > 1));
                for (kind, held) in facts.kinds().into_iter().enumerate() {
                    if held {
                        kinds[kind].0 += 1;
                        kinds[kind].1 += usize::from(!reference.is_empty());
                    }
                }
            }
        }
        // Trees with a containing query, a within query, an empty near, a
        // leaf on `title` and a repeated term, and of them with a match; an
        // empty near has none.
        let covered = kinds[..2]
            .iter()
            .chain(&kinds[3..])
            .all(|&(held, matching)| held > 20 && matching > 5)
            && kinds[2].0 > 20;
        assert!(
            matched > 100 && several > 30 && covered,
            "{trees} trees, {matched} with a match, {several} with more than one span, \
             kinds (trees, with a match): {kinds:?}"
        );
    }

    /// Issue #1936: a span query gives a two-phase matcher, not moved to a
    /// match, which follows the two-phase contract under a random mix of
    /// moves (see `two_phase_moves_disagree`), on random span trees over one
    /// segment and over four with deleted documents; its approximation is on
    /// a document exactly when the document holds every term of the tree.
    #[test]
    fn a_span_two_phase_matcher_follows_the_contract() {
        let mut rng = Lcg(19364);
        let mut moves = 0;
        for case in 0..60 {
            let (_store, reader) = random_reader(&mut rng, case);
            for _ in 0..6 {
                let mut facts = TreeFacts::default();
                let span = random_span(&mut rng, 3, &mut facts);
                if facts.plain {
                    continue;
                }
                let wrapper = SpanQueryWrapper::new(span.clone_box());
                let reference = span_reference(span.as_ref(), reader.as_ref());
                let holders = leaf_documents(reader.as_ref(), &facts.leaves);
                let candidate = |doc_id: u64| holders.iter().all(|docs| docs.contains(&doc_id));
                let counting = CountingReader::new(reader.clone());
                let mut matcher = wrapper
                    .two_phase_matcher(&counting)
                    .unwrap()
                    .unwrap_or_else(|| panic!("case {case}, {span:?}: no two-phase matcher"));
                assert!(matcher.is_two_phase(), "case {case}, {span:?}");
                match two_phase_moves_disagree(
                    matcher.as_mut(),
                    &reference,
                    Some(&candidate),
                    &mut rng,
                ) {
                    Ok(made) => moves += made,
                    Err(fault) => panic!("case {case}, {span:?}: {fault}"),
                }
            }
        }
        assert!(moves > 1_000, "{moves} moves");
    }

    /// Issue #1936: inside a conjunction, an exclusion and a disjunction in
    /// a conjunction, a near and a within query check exactly the documents
    /// that hold the other clause and both their terms (1, 2 and 5), and
    /// read each term's positions there only; the results are the brute
    /// force's. The disjunction's other term, `y`, is in the index but in no
    /// document with `t`. A span query used to read every candidate of its
    /// own when its matcher was made.
    #[test]
    fn a_span_checks_only_where_every_clause_agrees() {
        let reader = body_index(&["a b", "t a b", "t b a", "t a", "x a b", "t x a b", "y"]);
        let near = || span_near(vec![span_term("a"), span_term("b")], 0, true);
        let within = || -> Box<dyn SpanQuery> {
            Box::new(SpanWithinQuery::new(
                "body",
                span_term("a"),
                span_term("b"),
                0,
            ))
        };
        let term = |word: &str| -> Box<dyn Query> { Box::new(TermQuery::new("body", word)) };
        let with_t = [1u64, 2, 3, 5];
        type MakeSpan<'a> = &'a dyn Fn() -> Box<dyn SpanQuery>;
        let spans: [(&str, MakeSpan, Vec<u64>); 2] = [
            ("near", &near, vec![0, 1, 4, 5]),
            ("within", &within, vec![0, 1, 2, 4, 5]),
        ];
        for (name, span, matches) in spans {
            let found: Vec<u64> = span_reference(span().as_ref(), reader.as_ref())
                .iter()
                .map(|found| found.0)
                .collect();
            assert_eq!(found, matches, "{name}: get_spans");
            let wrapped = || -> Box<dyn Query> { Box::new(SpanQueryWrapper::new(span())) };
            let and = {
                let mut query = BooleanQuery::new();
                query.add_must(term("t"));
                query.add_must(wrapped());
                query
            };
            let and_not = {
                let mut query = BooleanQuery::new();
                query.add_must(term("t"));
                query.add_must_not(wrapped());
                query
            };
            let or_in_and = {
                let mut or = BooleanQuery::new();
                or.add_should(term("y"));
                or.add_should(wrapped());
                let mut query = BooleanQuery::new();
                query.add_must(term("t"));
                query.add_must(Box::new(or));
                query
            };
            let (inside, outside): (Vec<u64>, Vec<u64>) = with_t
                .iter()
                .copied()
                .partition(|doc_id| matches.contains(doc_id));
            for (label, query, want) in [
                ("AND", and, inside.clone()),
                ("AND NOT", and_not, outside),
                ("OR in AND", or_in_and, inside),
            ] {
                let counting = CountingReader::new(reader.clone());
                let before = candidates_checked();
                let mut matcher = query.matcher(&counting).unwrap();
                let mut found = Vec::new();
                while matcher.doc_id() != u64::MAX {
                    found.push(matcher.doc_id());
                    if !matcher.next().unwrap() {
                        break;
                    }
                }
                assert_eq!(found, want, "{name}, {label}");
                assert_eq!(
                    candidates_checked() - before,
                    3,
                    "{name}, {label}: candidates checked"
                );
                for word in ["a", "b"] {
                    assert_eq!(counting.reads(word), 3, "{name}, {label}: reads of {word}");
                }
            }
        }
    }

    /// Issue #1936: a span query written first in a conjunction whose other
    /// term is never in a document with the span's terms reads no positions,
    /// neither when the matcher is made nor afterwards.
    #[test]
    fn a_span_in_a_conjunction_reads_no_positions_when_made() {
        let reader = body_index(&["a b", "b a", "a x b", "lone c", "lone d"]);
        let mut query = BooleanQuery::new();
        query.add_must(Box::new(SpanQueryWrapper::new(span_near(
            vec![span_term("a"), span_term("b")],
            1,
            false,
        ))));
        query.add_must(Box::new(TermQuery::new("body", "lone")));
        let counting = CountingReader::new(reader);
        let mut matcher = query.matcher(&counting).unwrap();
        while matcher.doc_id() != u64::MAX && matcher.next().unwrap() {}
        for word in ["a", "b"] {
            assert_eq!(counting.reads(word), 0, "reads of {word}");
        }
    }

    /// Issue #1936: a near holding `a` twice reads each term's positions once
    /// per candidate it checks, the documents with both terms (0, 1, 2 and
    /// 5), through the matcher and the scorer a search makes, and its matches
    /// score their number of spans. Before, the matcher and the scorer each
    /// read every candidate, and `a` twice.
    #[test]
    fn a_span_reads_each_terms_positions_once_per_checked_candidate() {
        let reader = body_index(&["a b a", "a b", "b a x a", "a", "b", "x a y b a"]);
        let span = span_near(
            vec![span_term("a"), span_term("a"), span_term("b")],
            2,
            false,
        );
        let reference = span_reference(span.as_ref(), reader.as_ref());
        assert_eq!(reference.len(), 4, "{reference:?}");
        let counting = CountingReader::new(reader.clone());
        let before = candidates_checked();
        let (mut matcher, scorer) = SpanQueryWrapper::new(span)
            .matcher_scorer(&counting)
            .unwrap();
        let mut found = Vec::new();
        while !matcher.is_exhausted() {
            let doc_id = matcher.doc_id();
            let freq = matcher.score_input().unwrap();
            let score = scorer.score(doc_id, freq, None).unwrap();
            found.push((doc_id, matcher.term_freq() as u32, score));
            matcher.next().unwrap();
        }
        assert_eq!(found, reference);
        assert_eq!(candidates_checked() - before, 4, "candidates checked");
        for word in ["a", "b"] {
            assert_eq!(counting.reads(word), 4, "reads of {word}");
        }
    }

    /// Issue #1936: a span query's match cost is the sum of its distinct
    /// terms' position costs, as a phrase's is, however many times a term
    /// appears in it.
    #[test]
    fn a_span_match_cost_sums_its_distinct_terms_position_costs() {
        let store = span_store(3);
        let reader = store.reader_for_tests().unwrap();
        let wrapper = SpanQueryWrapper::new(span_near(
            vec![span_term("alpha"), span_term("alpha"), span_term("beta")],
            2,
            false,
        ));
        let matcher = wrapper
            .two_phase_matcher(reader.as_ref())
            .unwrap()
            .expect("a two-phase matcher");
        let mut want = 0.0_f32;
        for term in ["alpha", "beta"] {
            let info = reader.term_info("body", term).unwrap().unwrap();
            want += term_positions_cost(info.total_freq, info.doc_freq);
        }
        assert_eq!(matcher.match_cost(), want);
    }

    /// Issue #1936: a span query with a term missing from the index, or with
    /// a near of no clauses anywhere, has no spans: its matchers are
    /// exhausted when made, and neither move the other terms' iterators nor
    /// read their positions. The containing query used to read every
    /// candidate of its big query.
    #[test]
    fn a_span_with_an_absent_term_or_an_empty_near_reads_nothing() {
        let store = span_store(3);
        let reader = store.reader_for_tests().unwrap();
        let empty = || span_near(Vec::new(), 0, true);
        let cases: Vec<(&str, Box<dyn SpanQuery>)> = vec![
            ("absent term", span_term("omega")),
            (
                "near holding an absent term",
                span_near(
                    vec![span_term("alpha"), span_term("omega"), span_term("beta")],
                    1,
                    true,
                ),
            ),
            (
                "containing an absent term",
                Box::new(SpanContainingQuery::new(
                    "body",
                    span_term("alpha"),
                    span_term("omega"),
                )),
            ),
            (
                "within an absent term",
                Box::new(SpanWithinQuery::new(
                    "body",
                    span_term("omega"),
                    span_term("alpha"),
                    1,
                )),
            ),
            ("empty near", empty()),
            (
                "near holding an empty near",
                span_near(vec![empty(), span_term("alpha")], 1, false),
            ),
        ];
        for (name, span) in cases {
            let wrapper = SpanQueryWrapper::new(span);
            let counting = CountingReader::new(reader.clone());
            let matcher = wrapper.matcher(&counting).unwrap();
            assert!(matcher.is_exhausted(), "{name}");
            let approximate = wrapper
                .two_phase_matcher(&counting)
                .unwrap()
                .unwrap_or_else(|| panic!("{name}: no two-phase matcher"));
            assert_eq!(approximate.doc_id(), u64::MAX, "{name}");
            for term in ["alpha", "beta"] {
                assert_eq!(counting.moves(term), 0, "{name}: moves of {term}");
                assert_eq!(counting.reads(term), 0, "{name}: reads of {term}");
            }
        }
    }

    /// Issue #1936: a span query holding one implemented elsewhere, which
    /// gives no plan, is matched all at once, as before, not in two phases;
    /// its matcher reports each match's number of spans as its frequency,
    /// and a search scores that number times the boost.
    #[test]
    fn a_span_query_implemented_elsewhere_falls_back_with_its_span_counts() {
        use crate::lexical::LexicalSearchRequest;

        let store = span_store(3);
        let reader = store.reader_for_tests().unwrap();
        let plain = || -> Box<dyn SpanQuery> {
            Box::new(PlainSpanTerm(SpanTermQuery::new("body", "alpha")))
        };
        for (name, span) in [
            ("plain term", plain()),
            (
                "near of a plain term",
                span_near(vec![plain(), span_term("beta")], 3, false),
            ),
        ] {
            let reference = span_reference(span.as_ref(), reader.as_ref());
            assert!(
                reference.iter().any(|found| found.1 > 1),
                "{name}: no document has more than one span"
            );
            let wrapper = SpanQueryWrapper::new(span).boost(2.0);
            assert!(
                wrapper
                    .two_phase_matcher(reader.as_ref())
                    .unwrap()
                    .is_none(),
                "{name}"
            );
            let mut matcher = wrapper.matcher(reader.as_ref()).unwrap();
            let mut found = Vec::new();
            while !matcher.is_exhausted() {
                found.push((
                    matcher.doc_id(),
                    matcher.term_freq() as u32,
                    matcher.score_input().unwrap(),
                ));
                matcher.next().unwrap();
            }
            assert_eq!(found, reference, "{name}");
            let mut hits: Vec<(u64, f32)> = store
                .search(LexicalSearchRequest::new(Box::new(wrapper)).limit(100))
                .unwrap()
                .hits
                .iter()
                .map(|hit| (hit.doc_id, hit.score))
                .collect();
            hits.sort_by_key(|&(doc_id, _)| doc_id);
            let want: Vec<(u64, f32)> = reference
                .iter()
                .map(|&(doc_id, _, freq)| (doc_id, freq * 2.0))
                .collect();
            assert_eq!(hits, want, "{name}");
        }
    }

    /// Issue #1936: span queries as they were matched and scored before, to
    /// compare scores with: the matcher finds every match by `get_spans`,
    /// and the scorer counts every match's spans when it is made, scoring
    /// that number times the boost, with the largest number times the boost
    /// as its bound.
    #[derive(Debug)]
    struct OracleSpan {
        span: Box<dyn SpanQuery>,
        boost: f32,
    }

    /// The scorer of an [`OracleSpan`].
    #[derive(Debug)]
    struct CountedSpanScorer {
        counts: HashMap<u64, u32>,
        largest: u32,
        boost: f32,
    }

    impl Scorer for CountedSpanScorer {
        fn score(&self, doc_id: u64, _term_freq: f32, _field_length: Option<f32>) -> Result<f32> {
            Ok(self
                .counts
                .get(&doc_id)
                .map_or(0.0, |&count| count as f32 * self.boost))
        }
        fn boost(&self) -> f32 {
            self.boost
        }
        fn set_boost(&mut self, boost: f32) {
            self.boost = boost;
        }
        fn max_score(&self) -> f32 {
            self.largest as f32 * self.boost
        }
        fn name(&self) -> &'static str {
            "CountedSpanScorer"
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    impl Query for OracleSpan {
        fn matcher(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Matcher>> {
            Ok(Box::new(OracleMatcher {
                matches: span_reference(self.span.as_ref(), reader),
                index: 0,
            }))
        }
        fn scorer(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Scorer>> {
            let counts: HashMap<u64, u32> = span_reference(self.span.as_ref(), reader)
                .into_iter()
                .map(|(doc_id, count, _)| (doc_id, count))
                .collect();
            let largest = counts.values().copied().max().unwrap_or(0);
            Ok(Box::new(CountedSpanScorer {
                counts,
                largest,
                boost: self.boost,
            }))
        }
        fn boost(&self) -> f32 {
            self.boost
        }
        fn set_boost(&mut self, boost: f32) {
            self.boost = boost;
        }
        fn description(&self) -> String {
            format!("OracleSpan({:?})", self.span)
        }
        fn clone_box(&self) -> Box<dyn Query> {
            Box::new(OracleSpan {
                span: self.span.clone_box(),
                boost: self.boost,
            })
        }
        fn is_empty(&self, _reader: &dyn LexicalIndexReader) -> Result<bool> {
            Ok(false)
        }
        fn cost(&self, _reader: &dyn LexicalIndexReader) -> Result<u64> {
            Ok(1)
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn collect_field_refs(&self, out: &mut std::collections::HashSet<String>) {
            self.span.collect_field_names(out);
        }
        fn collect_positional_field_refs(&self, out: &mut std::collections::HashSet<String>) {
            self.span.collect_field_names(out);
        }
    }

    /// Issue #1936: random Boolean queries of terms and span queries (with
    /// boosts 0, 0.5, 1 and 2), with `Must`, `Should`, `MustNot` and
    /// `Filter` clauses and `minimum_should_match`, searched over six
    /// segments with deleted documents, find the documents and the score
    /// bits the same queries find with each span query matched and scored
    /// as before.
    #[test]
    fn spans_score_as_before_over_segments() {
        use crate::lexical::LexicalSearchRequest;

        let mut rng = Lcg(19365);
        let (mut queries, mut found) = (0, 0);
        for case in 0..20 {
            let docs = random_docs(&mut rng, 60);
            let (store, _reader) = two_field_store(&docs);
            for _ in 0..6 {
                let mut spans = Vec::new();
                let mut clauses: Vec<(u64, Option<usize>, &str)> = Vec::new();
                for _ in 0..2 + rng.below(3) {
                    let occur = rng.below(4);
                    if rng.below(2) == 0 {
                        let span = random_span(&mut rng, 2, &mut TreeFacts::default());
                        let boost = [0.0, 0.5, 1.0, 2.0][rng.below(4) as usize];
                        spans.push((span, boost));
                        clauses.push((occur, Some(spans.len() - 1), ""));
                        continue;
                    }
                    clauses.push((occur, None, WORDS[rng.below(4) as usize]));
                }
                let minimum = rng.below(2) as usize;
                let build = |oracle: bool| -> Box<dyn Query> {
                    let mut query = BooleanQuery::new();
                    for &(occur, span, word) in &clauses {
                        let clause: Box<dyn Query> = match span {
                            Some(index) => {
                                let (span, boost) = &spans[index];
                                if oracle {
                                    Box::new(OracleSpan {
                                        span: span.clone_box(),
                                        boost: *boost,
                                    })
                                } else {
                                    Box::new(SpanQueryWrapper::new(span.clone_box()).boost(*boost))
                                }
                            }
                            None => Box::new(TermQuery::new("body", word)),
                        };
                        match occur {
                            0 => query.add_must(clause),
                            1 => query.add_should(clause),
                            2 => query.add_must_not(clause),
                            _ => query.add_filter(clause),
                        }
                    }
                    Box::new(query.with_minimum_should_match(minimum))
                };
                let hits = |query: Box<dyn Query>| {
                    let mut hits: Vec<(u64, u32)> = store
                        .search(LexicalSearchRequest::new(query).limit(1_000))
                        .unwrap()
                        .hits
                        .iter()
                        .map(|hit| (hit.doc_id, hit.score.to_bits()))
                        .collect();
                    hits.sort_unstable();
                    hits
                };
                let (got, want) = (hits(build(false)), hits(build(true)));
                assert_eq!(got, want, "case {case}: {}", build(true).description());
                queries += 1;
                found += usize::from(!want.is_empty());
            }
        }
        assert_eq!(queries, 120);
        assert!(found > 40, "{found} of {queries} queries find a document");
    }
}
