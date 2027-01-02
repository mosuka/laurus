//! Lexical index reader traits for searching and retrieving documents.

use crate::error::Result;
use crate::lexical::core::document::Document;
use crate::lexical::core::field::FieldValue;
use crate::lexical::index::inverted::core::automaton::Automaton;
use crate::lexical::index::inverted::deleted_docs::DeletedDocs;
use crate::lexical::index::structures::bkd_tree::BKDTree;
use crate::lexical::index::structures::dictionary::BlockMax;
use crate::lexical::index::structures::doc_bit_set::DocBitSet;
use crate::lexical::index::structures::doc_values::GeoColumn;
use roaring::RoaringTreemap;
use std::ops::RangeInclusive;
use std::sync::Arc;

/// The live documents a multi-term query matches, from
/// [`LexicalIndexReader::matching_docs`] (Issue #2041).
#[derive(Debug, Clone, PartialEq)]
pub enum MatchingDocs {
    /// A set of doc ids, while they are few next to the doc ids the reader
    /// spans.
    Sparse(RoaringTreemap),
    /// A bit for each doc id of one segment, once the documents reach 1/128
    /// of them.
    Dense(DocBitSet),
}

impl MatchingDocs {
    /// The documents as a set of doc ids.
    pub fn into_treemap(self) -> RoaringTreemap {
        match self {
            MatchingDocs::Sparse(docs) => docs,
            // The ids ascend, so the set is built by appending.
            MatchingDocs::Dense(docs) => RoaringTreemap::from_sorted_iter(docs.iter())
                .unwrap_or_else(|_| unreachable!("a bit set's ids ascend")),
        }
    }
}

/// The live documents a multi-term query matches, for a search that only
/// ranks its top hits, from [`LexicalIndexReader::blended_matching_docs`]
/// (Issue #2045): those of the matching terms gathered into a set, and the
/// posting lists of the terms with the most documents, kept unread.
///
/// The documents are those of the set and of the lists together; a document
/// may be in both. The lists hold no deleted document.
#[derive(Debug)]
pub struct BlendedDocs {
    /// The documents of the terms gathered.
    pub docs: MatchingDocs,
    /// The posting lists of the terms kept unread.
    pub postings: Vec<Box<dyn PostingIterator>>,
    /// The doc ids the documents and the lists lie in: a matcher that
    /// gathers what remains of the lists builds its set over them.
    pub doc_ids: RangeInclusive<u64>,
}

/// The least share of a term's tokens read one way for
/// [`LexicalIndexReader::terms_read_as`] to give the term under that
/// reading (Issue #2019). A rarer reading is more often an analyzer's
/// mistake than a way the term is read: the measurement of Issue #2019
/// kept a reading at 10% of a word's occurrences or more.
pub const MIN_READING_SHARE: f64 = 0.1;

/// A term read as a given reading, from
/// [`LexicalIndexReader::terms_read_as`] (Issue #2019).
#[derive(Debug, Clone, PartialEq)]
pub struct ReadTerm {
    /// The term.
    pub term: String,
    /// The number of documents holding the term, deleted ones included, as
    /// [`LexicalIndexReader::term_doc_freq`] counts them.
    pub doc_freq: u64,
    /// The share of the term's tokens read so, between
    /// [`MIN_READING_SHARE`] and 1.
    pub share: f64,
}

/// A point field's DocValues over the segments whose BKD tree indexes the
/// field (Issue #1951), from [`LexicalIndexReader::point_doc_values`]: the
/// points of one dimensionality, as each segment's compact column of them
/// (Issue #1954).
///
/// A geo query in a conjunction led by a more selective clause checks the
/// documents that clause gives it from these, one at a time, instead of
/// walking the tree. Only the crate's readers make them, and only its
/// queries read them.
#[derive(Debug, Clone)]
pub struct PointDocValues {
    /// One entry per segment whose tree indexes the field: its column, and
    /// the points its tree of the field holds, deleted documents' included.
    segments: Vec<(SegmentPointColumn, u64)>,
}

/// One segment's compact column of a point field (Issue #1954).
#[derive(Debug, Clone)]
pub(crate) struct SegmentPointColumn {
    /// The smallest id the segment can hold.
    pub(crate) min_doc_id: u64,
    /// The largest id the segment can hold.
    pub(crate) max_doc_id: u64,
    /// The column of the field's points, which holds the segment's deleted
    /// documents' too.
    pub(crate) column: Arc<GeoColumn>,
    /// The segment's deleted documents, if it has any.
    pub(crate) deleted: Option<Arc<DeletedDocs>>,
}

impl SegmentPointColumn {
    /// The coordinates of `doc_id`'s points, when the segment holds the
    /// document live: empty when it does not, or has no point of it.
    fn live_points(&self, doc_id: u64) -> &[f64] {
        if doc_id < self.min_doc_id || doc_id > self.max_doc_id {
            return &[];
        }
        if self
            .deleted
            .as_ref()
            .is_some_and(|deleted| deleted.contains(doc_id))
        {
            return &[];
        }
        self.column.points(doc_id)
    }
}

impl PointDocValues {
    /// No segment's.
    pub(crate) fn new() -> Self {
        PointDocValues {
            segments: Vec::new(),
        }
    }

    /// Add a segment's column of the field, and the points its tree of the
    /// field holds.
    pub(crate) fn push(&mut self, column: SegmentPointColumn, tree_points: u64) {
        self.segments.push((column, tree_points));
    }

    /// Whether each segment's column holds as many points as its tree does,
    /// so that a check of a document's points from the columns finds what a
    /// walk of the trees finds. The columns hold the points of the
    /// dimensionality they were made for: 2-D points (`Geo`) for 2, 3-D
    /// (ECEF) points (`Geo3d`) for 3.
    ///
    /// They can differ: a merge copies the points from the trees and
    /// writes the column from the stored values, so a document stored
    /// while the field's `stored` was off keeps its point but has no value
    /// once its segment is merged; a writer given the same id twice before
    /// a flush keeps both versions' points but the last value; and the
    /// column of a field of the other kind of points holds none of them.
    pub(crate) fn hold_the_trees_points(&self) -> bool {
        self.segments
            .iter()
            .all(|(segment, tree_points)| segment.column.point_count() == *tree_points)
    }

    /// Call `f` with the coordinates of `doc_id`'s points, the
    /// dimensionality's count per point, in each segment that holds the
    /// document live and has points of it: the points a walk of the
    /// segments' trees, each filtered by its own segment's deletions, would
    /// find of the document.
    pub(crate) fn for_each_live_points(&self, doc_id: u64, mut f: impl FnMut(&[f64])) {
        for (segment, _) in &self.segments {
            let points = segment.live_points(doc_id);
            if !points.is_empty() {
                f(points);
            }
        }
    }

    /// The smallest and the largest id the segments can hold, or `None`
    /// without a segment.
    pub(crate) fn id_span(&self) -> Option<(u64, u64)> {
        let first = self.segments.iter().map(|(s, _)| s.min_doc_id).min()?;
        let last = self.segments.iter().map(|(s, _)| s.max_doc_id).max()?;
        Some((first, last))
    }
}

/// A point field's DocValues over every segment, whether or not its BKD tree
/// indexes the field (Issue #2143), from
/// [`LexicalIndexReader::point_columns`]: what a sort by distance measures a
/// document's points from.
///
/// Unlike [`PointDocValues`], which stands in for a walk of the trees, this
/// stands in for the documents' stored values, and tells which documents'
/// stored values must be read instead. Only the crate's readers make them.
#[derive(Debug, Clone, Default)]
pub struct PointColumns {
    /// The segments with a column of the field.
    columns: Vec<SegmentPointColumn>,
    /// The ranges of ids of the segments without one.
    without: Vec<(u64, u64)>,
}

impl PointColumns {
    /// Add a segment that has a column of the field.
    pub(crate) fn push(&mut self, column: SegmentPointColumn) {
        self.columns.push(column);
    }

    /// Add a segment that has none, holding the ids
    /// `min_doc_id..=max_doc_id`.
    pub(crate) fn push_without(&mut self, min_doc_id: u64, max_doc_id: u64) {
        self.without.push((min_doc_id, max_doc_id));
    }

    /// The coordinates of `doc_id`'s points, one point after another.
    ///
    /// # Returns
    ///
    /// `None` when the columns cannot tell, as the document may be in a
    /// segment without one: its stored value tells. Empty when the document
    /// has no point.
    pub(crate) fn points(&self, doc_id: u64) -> Option<&[f64]> {
        // A document is live in one segment.
        let found = self
            .columns
            .iter()
            .map(|segment| segment.live_points(doc_id))
            .find(|points| !points.is_empty());
        if found.is_some() {
            return found;
        }
        let may_be_without = self
            .without
            .iter()
            .any(|&(first, last)| (first..=last).contains(&doc_id));
        (!may_be_without).then_some(&[])
    }
}

/// Information about a term in the index.
#[derive(Debug, Clone)]
pub struct ReaderTermInfo {
    /// The field name.
    pub field: String,

    /// The term text.
    pub term: String,

    /// Number of documents containing this term.
    pub doc_freq: u64,

    /// Total number of occurrences of this term.
    pub total_freq: u64,

    /// Position of the term in the posting list.
    pub posting_offset: u64,

    /// Size of the posting list in bytes.
    pub posting_size: u64,

    /// Tightened BM25 TF-component upper bound precomputed at index
    /// time using the default BM25 parameters (`k1 = 1.2`, `b = 0.75`)
    /// and the segment's average field length (#403 PR-B2).
    ///
    /// Concretely, this is the maximum of
    /// `(tf · (k1 + 1)) / (tf + k1 · (1 - b + b · (L / avg_L)))` over
    /// every posting `(tf, L)`. `BM25Scorer::block_max_score` uses it
    /// to expose a tight per-term upper bound to the searcher loop's
    /// MaxScore early-break.
    ///
    /// `0.0` is treated as "unset" (legacy v1 segments / aggregated
    /// cross-segment views): scorers fall back to the loose
    /// `k1 + 1` synthetic bound in that case.
    pub max_score_factor: f32,

    /// Per-block (`BLOCK_SIZE = 128`-wide) max-impact metadata used by
    /// block-max pruning (#403 PR-C). Empty if not available (legacy v2
    /// dictionaries or aggregated cross-segment views) — scorers
    /// then fall back to the term-level [`Self::max_score_factor`].
    pub block_max: Vec<BlockMax>,
}

/// Statistics about a field in the index.
#[derive(Debug, Clone)]
pub struct FieldStats {
    /// The field name.
    pub field: String,

    /// Number of distinct terms in this field. A reader over several
    /// segments sums the segments' counts, so a term several segments hold
    /// counts once in each, and the count is exact only for one segment;
    /// a reader of one segment gives its own (Issue #2004).
    pub unique_terms: u64,

    /// Total number of term occurrences in this field: every term the
    /// analyzer emitted, stacked ones (synonyms, shingles) included, so
    /// it can exceed the sum of the field lengths, which count positions
    /// (Issue #2004).
    ///
    /// Both totals are written when a segment is, and count a document
    /// deleted after that until a merge rewrites the segment without it,
    /// as `doc_count` does and as Lucene's do. A field whose documents
    /// record no length records no totals (0 and 0).
    pub total_terms: u64,

    /// Number of documents with this field.
    pub doc_count: u64,

    /// Average field length.
    pub avg_length: f64,

    /// Minimum field length.
    pub min_length: u64,

    /// Maximum field length.
    pub max_length: u64,
}

/// Simplified field statistics for query scoring.
#[derive(Debug, Clone)]
pub struct FieldStatistics {
    /// Average field length.
    pub avg_field_length: f64,

    /// Number of documents with this field.
    pub doc_count: u64,

    /// Total number of term occurrences, [`FieldStats::total_terms`].
    pub total_terms: u64,
}

/// Per-document lengths of one field, as BM25 normalizes them (#1287).
///
/// A leaf scorer keeps one for its field, so it can score a document with
/// that document's own length even when its caller -- a composite scorer
/// spanning several fields -- has no length to hand it.
pub trait FieldLengths: Send + Sync + std::fmt::Debug {
    /// The field's length in `doc_id`, or `None` when the document is deleted
    /// or has no value for the field.
    fn get(&self, doc_id: u64) -> Option<u32>;

    /// The lengths of `docs` into `out`, each as [`get`](Self::get) gives it,
    /// or `avg` where it gives `None`, the length BM25 scores such a document
    /// with (Issue #588). It fills the first `docs.len().min(out.len())`.
    ///
    /// The default calls [`get`](Self::get) for each document. A search reads
    /// a batch of lengths with one call, instead of one call per document.
    fn fill_lengths(&self, docs: &[u64], avg: f32, out: &mut [f32]) {
        for (doc, length) in docs.iter().zip(out.iter_mut()) {
            *length = self.get(*doc).map_or(avg, |len| len as f32);
        }
    }
}

/// Trait for lexical index readers.
///
/// Provides read-only access to a committed lexical index. Implementations
/// must be `Send + Sync` so that readers can be shared across threads
/// (e.g., to serve concurrent search requests).
///
/// A reader represents a point-in-time snapshot of the index. To see
/// newly committed data, obtain a fresh reader via
/// [`LexicalStore::refresh()`](crate::lexical::store::LexicalStore::refresh).
pub trait LexicalIndexReader: Send + Sync + std::fmt::Debug {
    /// Get the number of non-deleted documents in the index.
    fn doc_count(&self) -> u64;

    /// Get the maximum document ID in the index.
    ///
    /// This is the upper bound (exclusive) for valid document IDs and is useful
    /// for iterating over all possible document slots.
    fn max_doc(&self) -> u64;

    /// Whether any document the index holds is deleted (Issue #1211).
    ///
    /// The count fast path answers a term count from the term dictionary's
    /// `doc_freq`, which still counts deleted documents, so it may run only
    /// when this is `false`. The default compares the live count with
    /// [`Self::max_doc`]; a reader whose live count can be an upper bound
    /// overrides it with an exact test.
    fn has_effective_deletions(&self) -> bool {
        self.doc_count() != self.max_doc()
    }

    /// Check if a document has been deleted.
    ///
    /// Returns `true` if the document with the given `doc_id` has been marked
    /// as deleted, `false` otherwise.
    fn is_deleted(&self, doc_id: u64) -> bool;

    /// The ids of every live document, ascending and without duplicates
    /// (Issue #1211).
    ///
    /// The default probes the ids `doc_ids` lists (or `0..max_doc` when it
    /// lists none) and filters them with [`Self::is_deleted`]. A reader that
    /// knows which segment holds each document checks it against that
    /// segment's own deletions instead, so a bit left in another segment (the
    /// old copy of a re-added id, or a stray bit) cannot hide it.
    ///
    /// # Errors
    ///
    /// Returns an error if the document ids cannot be read.
    fn live_doc_ids(&self) -> Result<Vec<u64>> {
        Ok(scan_doc_ids(self)?
            .filter(|&doc_id| !self.is_deleted(doc_id))
            .collect())
    }

    /// Get a document's stored fields by ID.
    ///
    /// Returns `Ok(Some(document))` if the document exists and has stored fields,
    /// `Ok(None)` if the document ID is not found or has no stored fields.
    fn document(&self, doc_id: u64) -> Result<Option<Document>>;

    /// Fetch a **subset** of a document's stored fields by name (#410).
    ///
    /// For wide schemas where a search request only retrieves a few of
    /// many stored fields, the default `document()` path clones the
    /// entire `HashMap<String, DataValue>` (including bytes / vector
    /// payloads of every other field) before the result-processor
    /// drops the unrequested ones. This method returns only the
    /// requested fields, so callers avoid that wasted clone.
    ///
    /// The default implementation forwards to `document()` and filters
    /// — concrete readers should override it with a path that clones
    /// each requested field individually out of the on-disk / cached
    /// document map.
    ///
    /// # Arguments
    ///
    /// * `doc_id` - Document id to fetch.
    /// * `field_names` - Field names to retrieve.
    ///
    /// # Returns
    ///
    /// `Ok(None)` if the document does not exist; `Ok(Some(map))`
    /// where `map` contains only the requested fields that actually
    /// exist on the document.
    fn document_fields(
        &self,
        doc_id: u64,
        field_names: &[&str],
    ) -> Result<Option<std::collections::HashMap<String, crate::data::DataValue>>> {
        match self.document(doc_id)? {
            Some(doc) => {
                let mut out = std::collections::HashMap::with_capacity(field_names.len());
                for name in field_names {
                    if let Some(value) = doc.fields.get(*name) {
                        out.insert((*name).to_string(), value.clone());
                    }
                }
                Ok(Some(out))
            }
            None => Ok(None),
        }
    }

    /// Get term information for a specific field and term.
    ///
    /// Returns a [`ReaderTermInfo`] containing the document frequency, total
    /// frequency, and posting list location for the given term. Returns `None`
    /// if the term does not exist in the specified field.
    fn term_info(&self, field: &str, term: &str) -> Result<Option<ReaderTermInfo>>;

    /// Get a posting list iterator for a field and term.
    ///
    /// Returns an iterator over the documents that contain the given term
    /// in the specified field, or `None` if the term is not found.
    fn postings(&self, field: &str, term: &str) -> Result<Option<Box<dyn PostingIterator>>>;

    /// The live documents that hold a term of `field` that `automaton`
    /// matches, whatever the number of such terms (Issue #1740).
    ///
    /// Each segment looks the terms up in its own dictionary. A segment
    /// without one contributes nothing.
    ///
    /// # Arguments
    ///
    /// * `field` - The field whose terms are matched.
    /// * `automaton` - Decides which terms match.
    ///
    /// # Returns
    ///
    /// The documents' ids, or `None` if this reader cannot enumerate terms
    /// (the default).
    ///
    /// # Errors
    ///
    /// Returns an error if a dictionary or a posting list cannot be read.
    fn docs_of_matching_terms(
        &self,
        field: &str,
        automaton: &dyn Automaton,
    ) -> Result<Option<RoaringTreemap>> {
        let _ = (field, automaton);
        Ok(None)
    }

    /// [`Self::docs_of_matching_terms`] in the form that is cheapest to
    /// gather and walk (Issue #2041).
    ///
    /// A reader over one segment gathers the documents as a set while they
    /// are few, and in a bit set over the segment's doc ids once the doc ids
    /// of the matching terms reach 1/128 of them. A reader over several
    /// segments gives their union as a set. The default gives
    /// [`Self::docs_of_matching_terms`] as a set.
    ///
    /// # Arguments
    ///
    /// * `field` - The field whose terms are matched.
    /// * `automaton` - Decides which terms match.
    ///
    /// # Returns
    ///
    /// The documents, or `None` if this reader cannot enumerate terms.
    ///
    /// # Errors
    ///
    /// Returns an error if a dictionary or a posting list cannot be read.
    fn matching_docs(
        &self,
        field: &str,
        automaton: &dyn Automaton,
    ) -> Result<Option<MatchingDocs>> {
        Ok(self
            .docs_of_matching_terms(field, automaton)?
            .map(MatchingDocs::Sparse))
    }

    /// The live documents of the terms of `field` that `automaton` matches,
    /// for a search that only ranks its top hits (Issue #2045), or `None`
    /// as for [`Self::matching_docs`].
    ///
    /// A reader may keep the posting lists of the terms with the most
    /// documents unread, as Lucene's blended rewrite of a constant-score
    /// multi-term query does: a top-k search stops reading them once its
    /// floor passes the query's constant score, where gathering them would
    /// have read them whole. A search that walks every match, such as one
    /// that counts an exact total, gathers them instead
    /// ([`Self::matching_docs`]), as walking a set costs less than walking
    /// the lists.
    ///
    /// The default keeps none: [`Self::matching_docs`] with no lists.
    ///
    /// # Arguments
    ///
    /// * `field` - The field whose terms are matched.
    /// * `automaton` - The automaton that matches them.
    ///
    /// # Errors
    ///
    /// As [`Self::matching_docs`], and when a kept list cannot be opened.
    fn blended_matching_docs(
        &self,
        field: &str,
        automaton: &dyn Automaton,
    ) -> Result<Option<BlendedDocs>> {
        Ok(self
            .matching_docs(field, automaton)?
            .map(|docs| BlendedDocs {
                docs,
                postings: Vec::new(),
                doc_ids: 0..=self.max_doc(),
            }))
    }

    /// The terms of `field` that `automaton` matches, in ascending order, each
    /// with the number of documents that hold it (Issue #1740).
    ///
    /// The number counts deleted documents, as [`Self::term_doc_freq`] does.
    ///
    /// # Arguments
    ///
    /// * `field` - The field whose terms are matched.
    /// * `automaton` - Decides which terms match.
    ///
    /// # Returns
    ///
    /// The terms, or `None` if this reader cannot enumerate terms (the
    /// default).
    ///
    /// # Errors
    ///
    /// Returns an error if a dictionary cannot be read.
    fn matching_terms(
        &self,
        field: &str,
        automaton: &dyn Automaton,
    ) -> Result<Option<Vec<(String, u64)>>> {
        let _ = (field, automaton);
        Ok(None)
    }

    /// Get statistics for a field.
    ///
    /// Returns a [`FieldStats`] containing term counts, document counts, and
    /// field length statistics. Returns `None` if the field does not exist
    /// in the index or no statistics have been recorded for it.
    fn field_stats(&self, field: &str) -> Result<Option<FieldStats>>;

    /// Close the reader and release resources.
    fn close(&mut self) -> Result<()>;

    /// Check if the reader is closed.
    fn is_closed(&self) -> bool;

    /// Get BKD Tree for a numeric field, if available.
    fn get_bkd_tree(&self, field: &str) -> Result<Option<Arc<dyn BKDTree>>> {
        // Default implementation returns None (no BKD Tree support)
        let _ = field;
        Ok(None)
    }

    /// Per-document lengths of `field`, for a scorer to keep (#1287). The
    /// default is `None`, which leaves scorers on the field's average length.
    ///
    /// # Errors
    ///
    /// Returns an error when the lengths cannot be read (Issue #1906),
    /// rather than lengths that leave some documents out, which would be
    /// scored with the average length.
    fn field_lengths(&self, field: &str) -> Result<Option<Arc<dyn FieldLengths>>> {
        let _ = field;
        Ok(None)
    }

    /// Get document frequency for a specific term in a field.
    fn term_doc_freq(&self, field: &str, term: &str) -> Result<u64> {
        match self.term_info(field, term)? {
            Some(term_info) => Ok(term_info.doc_freq),
            None => Ok(0),
        }
    }

    /// Whether [`Self::term_info`] and [`Self::term_doc_freq`] account for
    /// every document this reader can match (Issue #1196).
    ///
    /// `false` when part of the index has no term dictionary and answers
    /// term queries by scanning stored documents instead: such documents are
    /// reachable through `postings` but invisible to the dictionary, so a
    /// missing entry no longer proves a term matches nothing. Callers that
    /// short-circuit on the dictionary — `TermQuery::is_empty`, the `count`
    /// fast path — must fall through to the matcher when this is `false`.
    /// Readers without such partial-index states keep the default `true`.
    fn term_info_is_authoritative(&self) -> bool {
        true
    }

    /// Get field statistics including average field length.
    ///
    /// If the requested field is not found in the index, this default implementation
    /// returns a fallback `FieldStatistics` with `avg_field_length: 10.0`,
    /// `doc_count: 0`, and `total_terms: 0`.
    fn field_statistics(&self, field: &str) -> Result<FieldStatistics> {
        match self.field_stats(field)? {
            Some(field_stats) => Ok(FieldStatistics {
                avg_field_length: field_stats.avg_length,
                doc_count: field_stats.doc_count,
                total_terms: field_stats.total_terms,
            }),
            None => Ok(FieldStatistics {
                avg_field_length: 10.0, // Default fallback
                doc_count: 0,
                total_terms: 0,
            }),
        }
    }

    /// Get this reader as Any for downcasting.
    fn as_any(&self) -> &dyn std::any::Any;

    /// Get a DocValues field value for a document.
    /// Returns None if DocValues are not available for this field or document.
    fn get_doc_value(&self, field: &str, doc_id: u64) -> Result<Option<FieldValue>> {
        // Default implementation returns None (no DocValues support)
        let _ = (field, doc_id);
        Ok(None)
    }

    /// Check if DocValues are available for a field.
    ///
    /// # Errors
    ///
    /// Returns an error when the DocValues that would answer cannot be read
    /// (Issue #1906): a reader that cannot tell does not answer `false`,
    /// which would read the field from the stored documents instead.
    fn has_doc_values(&self, field: &str) -> Result<bool> {
        // Default implementation returns false
        let _ = field;
        Ok(false)
    }

    /// `field`'s points of `dimensions` coordinates (2 for `Geo`, 3 for
    /// `Geo3d`) from its DocValues, over the segments whose BKD tree indexes
    /// it (Issue #1951), for a geo query that checks the documents a more
    /// selective clause gives it instead of walking the tree. Each segment
    /// builds a compact column of them once, without the `doc_id -> value`
    /// map that sorting reads (Issue #1954).
    ///
    /// The default is `None`, as is a reader with a segment whose tree
    /// indexes `field` but which has no DocValues column of it, and any
    /// `dimensions` other than 2 and 3: the query then walks the tree.
    ///
    /// # Errors
    ///
    /// Returns an error if a segment's tree or DocValues cannot be read.
    fn point_doc_values(&self, field: &str, dimensions: usize) -> Result<Option<PointDocValues>> {
        let _ = (field, dimensions);
        Ok(None)
    }

    /// `field`'s points of `dimensions` coordinates (2 for `Geo`, 3 for
    /// `Geo3d`) from its DocValues, over every segment, for a sort by
    /// distance (Issue #2143). Each segment builds a compact column of them
    /// once, as for [`point_doc_values`](Self::point_doc_values).
    ///
    /// The default is `None`: the sort then reads each document's stored
    /// value.
    ///
    /// # Errors
    ///
    /// Returns an error if a segment's DocValues cannot be read.
    fn point_columns(&self, field: &str, dimensions: usize) -> Result<Option<PointColumns>> {
        let _ = (field, dimensions);
        Ok(None)
    }

    /// The terms of `field` read as `reading` (Issue #2019), from the
    /// reading counts of a field that records them
    /// ([`TextOption::readings`](crate::lexical::core::field::TextOption::readings)):
    /// each term at least [`MIN_READING_SHARE`] of whose tokens were read
    /// so, and that some document holds, most documents first.
    ///
    /// The counts include those of deleted documents, so a share is the
    /// field's as it was indexed. The default, and a field that records no
    /// readings, give none.
    ///
    /// # Errors
    ///
    /// Returns an error if a segment's reading counts or term dictionary
    /// cannot be read.
    fn terms_read_as(&self, field: &str, reading: &str) -> Result<Vec<ReadTerm>> {
        let _ = (field, reading);
        Ok(Vec::new())
    }

    /// Get all document IDs available in the index.
    fn doc_ids(&self) -> Result<Vec<u64>> {
        // Default implementation returns empty (no ID enumeration support)
        Ok(Vec::new())
    }
}

/// Enumerate the document ids a stored-document scan should probe.
///
/// Prefers [`LexicalIndexReader::doc_ids`], which yields exactly the ids
/// present in the reader. This keeps the scan segment-bounded under the
/// per-segment fanout (where `max_doc()` reports the *global* document
/// count) and correct for sparse id spaces (post-merge segments whose
/// surviving ids exceed `max_doc()`, non-zero shard offsets) — see #994,
/// #996. The returned ids are sorted and deduplicated so matchers built
/// from them observe the ascending doc-id contract.
///
/// Readers without id enumeration support (their `doc_ids()` is empty
/// while `max_doc()` is non-zero) fall back to the legacy dense
/// `0..max_doc()` range.
///
/// # Arguments
///
/// * `reader` - The index reader whose document ids should be probed.
///
/// # Returns
///
/// An iterator over the document ids to probe, in ascending order.
pub(crate) fn scan_doc_ids<R: LexicalIndexReader + ?Sized>(
    reader: &R,
) -> Result<Box<dyn Iterator<Item = u64>>> {
    let mut ids = reader.doc_ids()?;
    if ids.is_empty() && reader.max_doc() > 0 {
        return Ok(Box::new(0..reader.max_doc()));
    }
    ids.sort_unstable();
    ids.dedup();
    Ok(Box::new(ids.into_iter()))
}

/// Iterator over a posting list for a single term.
///
/// Yields document IDs (and associated term frequencies/positions) in
/// ascending order. Callers must call [`next()`](Self::next) before reading
/// [`doc_id()`](Self::doc_id) for the first time.
///
/// # Iteration Protocol
///
/// 1. Call [`next()`](Self::next) to advance to the first/next posting.
/// 2. If `next()` returns `Ok(true)`, read [`doc_id()`](Self::doc_id),
///    [`term_freq()`](Self::term_freq), and optionally [`positions()`](Self::positions).
/// 3. If `next()` returns `Ok(false)`, the iterator is exhausted.
///
/// Use [`skip_to()`](Self::skip_to) to efficiently jump ahead to a target document ID.
pub trait PostingIterator: Send + std::fmt::Debug {
    /// Get the current document ID.
    ///
    /// The value is only valid after a successful call to [`next()`](Self::next)
    /// or [`skip_to()`](Self::skip_to) that returned `Ok(true)`.
    fn doc_id(&self) -> u64;

    /// Get the term frequency in the current document.
    ///
    /// Returns the number of times the term appears in the document at the
    /// current iterator position.
    fn term_freq(&self) -> u64;

    /// Get the term positions within the current document.
    ///
    /// Returns an ordered list of 0-based token positions where the term
    /// occurs. Only meaningful if position data was stored during indexing.
    fn positions(&self) -> Result<Vec<u64>>;

    /// Append the term positions within the current document to `out`,
    /// as [`positions`](Self::positions) returns them, without a vector
    /// of their own: what a phrase reads, per candidate document, into a
    /// buffer it reuses (Issue #579).
    ///
    /// The default appends what [`positions`](Self::positions) returns.
    fn positions_into(&self, out: &mut Vec<u64>) -> Result<()> {
        out.extend(self.positions()?);
        Ok(())
    }

    /// Advance the iterator to the next posting.
    ///
    /// Returns `Ok(true)` if a next posting exists, or `Ok(false)` if the
    /// iterator is exhausted. After `Ok(false)`, no further calls should
    /// be made.
    fn next(&mut self) -> Result<bool>;

    /// Skip forward to the first posting with `doc_id >= target`.
    ///
    /// Returns `Ok(true)` if such a posting exists, or `Ok(false)` if all
    /// remaining postings have `doc_id < target` (i.e., the iterator is
    /// exhausted). This is more efficient than repeatedly calling
    /// [`next()`](Self::next) when large gaps in document IDs are expected.
    fn skip_to(&mut self, target: u64) -> Result<bool>;

    /// Get the estimated cost (number of postings) of this iterator.
    ///
    /// Used by query planning to choose efficient execution strategies
    /// (e.g., deciding iteration order for conjunctive queries).
    fn cost(&self) -> u64;

    /// Copy the postings from the current one on into `docs` and `tfs`, each
    /// document with its term frequency, and move past them, until the
    /// shorter of the two is full or no posting is left (Issue #588).
    ///
    /// Returns how many it copied, and whether a posting is left where it
    /// stopped: `false` after a [`next()`](Self::next) that returned `false`,
    /// or at a doc id of `u64::MAX`. Call it where [`doc_id()`](Self::doc_id)
    /// is valid, as for reading one posting.
    ///
    /// It is [`fill_until()`](Self::fill_until) without a limit.
    fn fill_block(&mut self, docs: &mut [u64], tfs: &mut [f32]) -> Result<(usize, bool)> {
        self.fill_until(u64::MAX, docs, tfs)
    }

    /// [`fill_block()`](Self::fill_block) that stops before the first posting
    /// at or past the document `upto`, which stays the current one (Issue
    /// #2024): a block-max MaxScore search reads a clause's postings up to
    /// the end of a window this way.
    ///
    /// Returns how many it copied, and whether a posting is left where it
    /// stopped, as `fill_block()` does.
    ///
    /// The default reads one posting at a time through
    /// [`doc_id()`](Self::doc_id), [`term_freq()`](Self::term_freq) and
    /// [`next()`](Self::next). An iterator that holds its postings decoded can
    /// copy them at once.
    fn fill_until(
        &mut self,
        upto: u64,
        docs: &mut [u64],
        tfs: &mut [f32],
    ) -> Result<(usize, bool)> {
        fill_postings_one_at_a_time(self, upto, docs, tfs)
    }
}

/// [`PostingIterator::fill_until`]'s default: read one posting at a time
/// (Issue #588), so that an iterator that overrides it can fall back on it.
pub(crate) fn fill_postings_one_at_a_time<I: PostingIterator + ?Sized>(
    iter: &mut I,
    upto: u64,
    docs: &mut [u64],
    tfs: &mut [f32],
) -> Result<(usize, bool)> {
    let capacity = docs.len().min(tfs.len());
    let mut n = 0;
    loop {
        let doc = iter.doc_id();
        if doc == u64::MAX {
            return Ok((n, false));
        }
        if n == capacity || doc >= upto {
            return Ok((n, true));
        }
        docs[n] = doc;
        tfs[n] = iter.term_freq() as f32;
        n += 1;
        if !iter.next()? {
            return Ok((n, false));
        }
    }
}
