//! Collector implementations for gathering search results.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fmt::Debug;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering as AtomicOrdering};

use crate::error::Result;
use crate::lexical::query::SearchHit;
use crate::lexical::query::distance::{Distance, Distances};
use crate::lexical::search::searcher::{DistanceCenter, SortField, SortOrder};

/// Trait for collecting search results.
pub trait Collector: Send + Debug {
    /// Collect a document hit.
    fn collect(&mut self, doc_id: u64, score: f32) -> Result<()>;

    /// Get the final results.
    fn results(&self) -> Vec<SearchHit>;

    /// Get the total number of hits collected.
    fn total_hits(&self) -> u64;

    /// Check if this collector needs more results.
    fn needs_more(&self) -> bool;

    /// Get the minimum score threshold.
    fn min_score(&self) -> f32;

    /// Reset the collector for a new search.
    fn reset(&mut self);

    /// The current "competitive" score floor — a candidate whose
    /// upper-bound score is at or below this value cannot enter the
    /// final result set, so the searcher is free to skip it.
    ///
    /// Top-K collectors override this to expose the K-th heap score
    /// once the heap is full, enabling MaxScore / WAND-style early
    /// termination (#403). The default returns `f32::NEG_INFINITY`,
    /// which disables the optimisation for collectors that do not have
    /// a meaningful upper-bound concept (count-only, all-docs, etc.).
    /// While this is `NEG_INFINITY`, nothing can be skipped, and the
    /// searchers do not look the scorers' bounds up at all (Issue #1855).
    ///
    /// Returning a finite value here is always safe regardless of which
    /// search path (per-segment fanout or the cross-segment matcher-driven
    /// default) a caller's query ends up on: the scorer's own upper bound
    /// (`Scorer::max_score`/`block_max_score_at`) is guaranteed sound
    /// against whatever `avg_field_length` it was actually built with —
    /// `InvertedIndexReader::term_info` drops an unprovable cross-segment
    /// bound to the always-valid loose ceiling rather than ship one that
    /// could prune a real match (#1120). A finite `min_competitive` does
    /// not need [`Self::bmw_capable`]'s fanout routing to stay correct;
    /// that routing is purely a performance choice.
    ///
    /// # Returns
    ///
    /// The score that an incoming candidate's upper bound must exceed
    /// to be worth collecting.
    fn min_competitive(&self) -> f32 {
        f32::NEG_INFINITY
    }

    /// Whether this collector benefits from the block-max fast path of a
    /// top-level disjunction (#475 PR-F) — i.e. whether
    /// [`Self::min_competitive`] will eventually return a meaningful
    /// (finite) value that block-max MaxScore can use to skip
    /// non-competitive blocks and clauses. The name is that of the
    /// Block-Max WAND executor the path ran before Issue #2024.
    ///
    /// Top-K-style collectors override this to `true`. Collectors
    /// without a heap-based competitive floor (`CountCollector`,
    /// `AllDocsCollector`) keep the default `false` so the searcher
    /// stays on the existing matcher-driven path, where the fast path
    /// would add overhead without delivering any pruning benefit.
    ///
    /// This is a performance hint only, not a correctness precondition
    /// for [`Self::min_competitive`] (#1120) — see its doc comment.
    fn bmw_capable(&self) -> bool {
        false
    }

    /// Hint: the number of top hits the collector wants (#476 Phase 1).
    /// The per-segment fanout uses this to size each segment's local
    /// [`TopDocsCollector`] so cross-segment merge has enough headroom
    /// without wasting work. Returns `None` for collectors without a
    /// meaningful top-K (e.g. [`CountCollector`]).
    fn requested_top_k(&self) -> Option<usize> {
        None
    }

    /// The number of matches this collector counts exactly before it lets
    /// the searcher prune (Issue #1472), or `None` when it is not asked
    /// for a total. The per-segment fanout passes it on to each segment's
    /// collector, so that every segment counts its matches too.
    fn total_hits_threshold(&self) -> Option<u64> {
        None
    }

    /// Replace [`Self::total_hits`] with a count made elsewhere: the
    /// per-segment fanout sets the sum of its segments' counts, since the
    /// caller's collector sees only the hits they forward (Issue #1472).
    /// The default ignores it.
    ///
    /// # Arguments
    ///
    /// * `total` - The number of matches counted.
    fn set_total_hits(&mut self, _total: u64) {}
}

/// How often a segment of a per-segment fanout adds its count to the count
/// it shares with the other segments (Issue #1472).
const SHARED_COUNT_EVERY: u64 = 256;

/// The count of matches a segment of a per-segment fanout shares with the
/// others, so that the index as a whole counts up to the threshold before
/// any segment prunes (Issue #1472), as Lucene's `HitsThresholdChecker`
/// does for the slices of a search.
#[derive(Debug)]
struct SharedCount {
    /// Matches counted by all the segments and added so far.
    total: Arc<AtomicU64>,
    /// Matches counted here and not added to `total` yet.
    pending: u64,
    /// Set once `total` and `pending` have reached the threshold, after
    /// which `total` is not read again.
    reached: AtomicBool,
}

/// The floor the segments of a per-segment fanout share (Issue #1866): just
/// below the largest k-th best score any of them has reached, as Lucene's
/// `MaxScoreAccumulator` keeps it for the slices of a search.
///
/// A segment's k-th best score is a lower bound of the index's k-th best,
/// since that segment alone holds k documents at least as good, so every
/// segment may skip what cannot reach it; and it only rises. A document that
/// ties it can still rank first, by a lower document id, and the segments'
/// ids interleave, so the floor is the next float below that score: the
/// searchers, which skip what is at or below a floor, skip only what scores
/// strictly less.
#[derive(Debug, Default)]
pub(crate) struct SharedFloor {
    /// The floor's bits; `0`, the bits of `0.0`, until a segment raises it,
    /// which [`Self::get`] reads as no floor. [`Self::raise`] never stores
    /// `0.0` or less: the next float below `0.0` is negative, and the bits of
    /// a negative float, with the sign bit set, would win every later
    /// `fetch_max` and hold the floor there.
    bits: AtomicU32,
}

impl SharedFloor {
    /// Raise the floor to just below `kth`, a segment's k-th best score. A
    /// score that is not a finite number above 0 raises nothing.
    fn raise(&self, kth: f32) {
        if kth.is_finite() && kth > 0.0 {
            // Non-negative floats order as their bits do. The floor is read
            // first, so that a segment below it writes nothing: the segments
            // run on other threads, and every write takes the floor's cache
            // line from the threads that read it.
            let bits = kth.next_down().to_bits();
            if bits > self.bits.load(AtomicOrdering::Relaxed) {
                self.bits.fetch_max(bits, AtomicOrdering::Relaxed);
            }
        }
    }

    /// The floor, `NEG_INFINITY` while no segment has raised it.
    fn get(&self) -> f32 {
        match self.bits.load(AtomicOrdering::Relaxed) {
            0 => f32::NEG_INFINITY,
            bits => f32::from_bits(bits),
        }
    }
}

/// A collector that keeps the top N documents by score.
#[derive(Debug)]
pub struct TopDocsCollector {
    /// Maximum number of documents to collect.
    max_docs: usize,
    /// Minimum score threshold.
    min_score: f32,
    /// Collected hits (min-heap based on score).
    hits: BinaryHeap<ScoredDoc>,
    /// Number of documents collected at or above `min_score`.
    total_hits: u64,
    /// The number of matches to count exactly before pruning
    /// (Issue #1472), or `None` when no total is asked for.
    total_hits_threshold: Option<u64>,
    /// `total_hits` must reach this before [`Collector::min_competitive`]
    /// lets the searcher skip anything: `max(max_docs, threshold)`. Without
    /// a threshold, or with a count shared across segments, it is
    /// `max_docs`, which is when the heap is full.
    prune_after: u64,
    /// The count shared with the other segments of a per-segment fanout,
    /// which must reach the threshold before this segment prunes.
    shared: Option<SharedCount>,
    /// The floor shared with the other segments of a per-segment fanout
    /// (Issue #1866).
    floor: Option<Arc<SharedFloor>>,
    /// The k-th best score this collector last raised `floor` with.
    published: f32,
    /// The bits of `floor` as last read.
    floor_seen: AtomicU32,
    /// The asks that copy answers before `floor` is read again (see
    /// [`FLOOR_READ_EVERY`]). These two are atomics only so that the
    /// collector stays `Sync`; one thread uses them, with relaxed loads and
    /// stores.
    floor_left: AtomicU32,
}

/// How many times [`Collector::min_competitive`] answers with the shared
/// floor it last read before reading it again (Issue #1866). The searchers
/// ask once a document, and reading the floor on every one of them, while
/// the other segments' threads write it, cost more CPU than the floor saved.
const FLOOR_READ_EVERY: u32 = 32;

/// A scored document for use in the heap.
#[derive(Debug, Clone)]
struct ScoredDoc {
    doc_id: u64,
    score: f32,
}

/// What a sorted search ranks its matches by, and in which order: a
/// [`SortField`] other than the score.
#[derive(Debug, Clone)]
pub(crate) struct SortSpec {
    pub(crate) key: SortKey,
    pub(crate) order: KeyOrder,
}

/// The value a sorted search ranks a document by.
#[derive(Debug, Clone)]
pub(crate) enum SortKey {
    /// The document's value of a field.
    Field(String),
    /// The distance of the document's points of `field` from `center`
    /// (Issue #2143).
    Distance {
        field: String,
        center: DistanceCenter,
    },
}

impl SortSpec {
    /// A sort by the values of the field `name`.
    pub(crate) fn of_field(name: &str, ascending: bool) -> Self {
        SortSpec {
            key: SortKey::Field(name.to_string()),
            order: KeyOrder::of_field(ascending),
        }
    }

    /// What `sort_by` ranks by, or `None` for the score.
    pub(crate) fn of(sort_by: &SortField) -> Option<Self> {
        match sort_by {
            SortField::Score => None,
            SortField::Field { name, order } => {
                Some(Self::of_field(name, matches!(order, SortOrder::Asc)))
            }
            SortField::Distance {
                field,
                center,
                order,
            } => Some(SortSpec {
                key: SortKey::Distance {
                    field: field.clone(),
                    center: *center,
                },
                order: KeyOrder {
                    ascending: matches!(order, SortOrder::Asc),
                    missing_last: true,
                },
            }),
        }
    }
}

/// The order of a sorted search over its sort values.
#[derive(Debug, Clone, Copy)]
pub(crate) struct KeyOrder {
    /// Smallest first, rather than largest first.
    pub(crate) ascending: bool,
    /// Whether a document without a value ranks last whichever the
    /// direction. Otherwise it ranks as if it had the largest value: last
    /// when ascending, first when descending.
    pub(crate) missing_last: bool,
}

impl KeyOrder {
    /// The order of a sort by a field's values.
    pub(crate) fn of_field(ascending: bool) -> Self {
        KeyOrder {
            ascending,
            missing_last: false,
        }
    }

    /// How `a` and `b` rank: `Less` when `a` ranks better.
    fn compare(
        self,
        a: &crate::lexical::core::field::FieldValue,
        b: &crate::lexical::core::field::FieldValue,
    ) -> Ordering {
        use crate::lexical::core::field::FieldValue;

        let key = compare_sort_key(a, b);
        let missing = matches!(a, FieldValue::Null) || matches!(b, FieldValue::Null);
        if self.ascending || (self.missing_last && missing) {
            key
        } else {
            key.reverse()
        }
    }
}

/// A document with field value for field-based sorting.
#[derive(Debug)]
struct FieldScoredDoc {
    doc_id: u64,
    score: f32,
    field_value: crate::lexical::core::field::FieldValue,
    order: KeyOrder,
}

/// A ranked sort-field hit carrying the value it was ranked by, so a
/// downstream merge can order it without re-reading it (#1127).
#[derive(Debug, Clone)]
pub(crate) struct FieldHit {
    pub(crate) doc_id: u64,
    pub(crate) score: f32,
    pub(crate) value: crate::lexical::core::field::FieldValue,
}

/// Bounded top-K over sort-field values with no reader access (#1127).
///
/// Owns the comparator contract — [`FieldScoredDoc`]'s `Ord`, i.e.
/// [`KeyOrder::compare`] plus the doc-id tie-break — for both
/// [`TopFieldCollector`] and the field-sorted fanout merge, so the two
/// can never disagree on order. Having no reader is the point: a merge
/// built on this type cannot re-resolve a value it was already handed.
#[derive(Debug)]
pub(crate) struct FieldTopK {
    max_docs: usize,
    order: KeyOrder,
    /// Whether the values are distances, which the hits carry (Issue #2143).
    distances: bool,
    /// Max-heap whose `Ord`-greatest element is the current worst
    /// ranked document (see [`FieldScoredDoc::cmp`]).
    hits: BinaryHeap<FieldScoredDoc>,
}

impl FieldTopK {
    /// The best `max_docs` documents of `sort`.
    pub(crate) fn new(max_docs: usize, sort: &SortSpec) -> Self {
        FieldTopK {
            max_docs,
            order: sort.order,
            distances: matches!(sort.key, SortKey::Distance { .. }),
            hits: BinaryHeap::new(),
        }
    }

    /// Maximum number of hits retained.
    pub(crate) fn capacity(&self) -> usize {
        self.max_docs
    }

    /// The largest distance a document may have to be kept, in a sort by
    /// distance with the nearest first: that of the last hit once there is no
    /// room for more. `None` while any distance will do.
    fn farthest(&self) -> Option<f64> {
        if !self.order.ascending || self.hits.len() < self.max_docs {
            return None;
        }
        self.distance(self.hits.peek()?)
    }

    /// The distance that `doc` is ranked by, in a sort by distance, if it has
    /// a point.
    fn distance(&self, doc: &FieldScoredDoc) -> Option<f64> {
        use crate::lexical::core::field::FieldValue;

        match doc.field_value {
            FieldValue::Float64(distance) if self.distances => Some(distance),
            _ => None,
        }
    }

    /// Offer a hit: kept while there is room, otherwise it replaces the
    /// current worst only when it ranks better (`Ordering::Less`, see
    /// [`FieldScoredDoc::cmp`]). A zero-capacity heap keeps nothing.
    pub(crate) fn push(&mut self, hit: FieldHit) {
        if self.max_docs == 0 {
            return;
        }

        let doc = FieldScoredDoc {
            doc_id: hit.doc_id,
            score: hit.score,
            field_value: hit.value,
            order: self.order,
        };

        if self.hits.len() < self.max_docs {
            self.hits.push(doc);
        } else if self
            .hits
            .peek()
            .is_some_and(|worst| doc.cmp(worst) == Ordering::Less)
        {
            self.hits.pop();
            self.hits.push(doc);
        }
    }

    pub(crate) fn clear(&mut self) {
        self.hits.clear();
    }

    /// Retained hits best-first as [`SearchHit`]s (`document: None`), with
    /// the distances they are ranked by in a sort by distance.
    ///
    /// `FieldScoredDoc::Ord` is defined so that `Less` always means
    /// "ranks better" for both sort directions, so a plain ascending
    /// sort yields best-first output regardless of the direction. Sorts
    /// references so no `FieldValue` is cloned.
    pub(crate) fn sorted_search_hits(&self) -> Vec<SearchHit> {
        let mut sorted: Vec<&FieldScoredDoc> = self.hits.iter().collect();
        sorted.sort_unstable();

        sorted
            .into_iter()
            .map(|doc| SearchHit {
                doc_id: doc.doc_id,
                score: doc.score,
                distance: self.distance(doc),
                document: None,
            })
            .collect()
    }

    /// Retained hits best-first, moving the sort values out.
    pub(crate) fn into_sorted_hits(self) -> Vec<FieldHit> {
        self.hits
            .into_sorted_vec()
            .into_iter()
            .map(|doc| FieldHit {
                doc_id: doc.doc_id,
                score: doc.score,
                value: doc.field_value,
            })
            .collect()
    }
}

/// A collector that keeps the top N documents sorted by a field value, or by
/// the distance of a field's points from a center (Issue #2143).
/// This performs sorting during collection (Lucene-style) rather than after.
///
/// Composes a reader-free `FieldTopK` for the ranking itself and adds
/// only what needs the index: resolving each document's sort value, the
/// `min_score` threshold and the `total_hits` count.
#[derive(Debug)]
pub struct TopFieldCollector<'a> {
    /// Minimum score threshold.
    min_score: f32,
    /// What the documents are sorted by.
    values: SortValues,
    /// Ranked hits; capacity and sort direction live here.
    top_k: FieldTopK,
    /// Total number of documents processed.
    total_hits: u64,
    /// Reference to the index reader for accessing field values.
    reader: &'a dyn crate::lexical::reader::LexicalIndexReader,
}

/// Where a [`TopFieldCollector`] gets a document's sort value.
#[derive(Debug)]
enum SortValues {
    /// From the document's value of a field.
    Field(FieldValues),
    /// From the distance of its points (Issue #2143).
    Distance(Distances),
}

/// A field's values, as a sort reads them one document at a time.
#[derive(Debug)]
struct FieldValues {
    /// Field name to sort by.
    field_name: String,
    /// Whether ANY segment has a DocValues column for `field_name`,
    /// resolved once, by the first document that needs its value (Issue
    /// #1053). `field_name` is fixed for the whole collector's lifetime, so
    /// caching this here -- rather than re-probing per document -- avoids
    /// paying a lock-guarded `has_doc_values` check on every hit for no
    /// benefit; mirrors the same per-field caching
    /// `FacetCollector::collect_doc` does for the same reason (#597). It is
    /// resolved in `collect`, not at construction, so that the error of a
    /// DocValues read reaches the search (Issue #1906). `None` until then.
    ///
    /// This is index-wide, not per-document: `InvertedIndexReader::
    /// has_doc_values` is `any(...)` across segments (Issue #1047), so
    /// `true` does not guarantee `get_doc_value` will find a value for
    /// every doc -- a segment lacking the column entirely (mixed old/new
    /// segments, or a field with `doc_values: false`) still needs the
    /// stored-document fallback per miss. See [`Self::get`].
    has_dv: Option<bool>,
}

impl<'a> TopFieldCollector<'a> {
    /// Create a new top field collector.
    pub fn new(
        max_docs: usize,
        field_name: String,
        ascending: bool,
        reader: &'a dyn crate::lexical::reader::LexicalIndexReader,
    ) -> Self {
        Self::with_min_score(max_docs, 0.0, field_name, ascending, reader)
    }

    /// Create a new top field collector with minimum score threshold.
    pub fn with_min_score(
        max_docs: usize,
        min_score: f32,
        field_name: String,
        ascending: bool,
        reader: &'a dyn crate::lexical::reader::LexicalIndexReader,
    ) -> Self {
        let sort = SortSpec::of_field(&field_name, ascending);
        Self::sorted_by(max_docs, min_score, &sort, reader)
    }

    /// Create a new collector of the top documents of `sort`, with minimum
    /// score threshold.
    pub(crate) fn sorted_by(
        max_docs: usize,
        min_score: f32,
        sort: &SortSpec,
        reader: &'a dyn crate::lexical::reader::LexicalIndexReader,
    ) -> Self {
        let values = match &sort.key {
            SortKey::Field(name) => SortValues::Field(FieldValues {
                field_name: name.clone(),
                has_dv: None,
            }),
            SortKey::Distance { field, center } => {
                SortValues::Distance(Distances::new(field.clone(), center))
            }
        };
        TopFieldCollector {
            min_score,
            values,
            top_k: FieldTopK::new(max_docs, sort),
            total_hits: 0,
            reader,
        }
    }

    /// Consume the collector, yielding its top-K best-first together with
    /// the sort value each entry was ranked by (#1127).
    pub(crate) fn into_field_hits(self) -> Vec<FieldHit> {
        self.top_k.into_sorted_hits()
    }
}

impl FieldValues {
    /// Get the field value for a document, preferring DocValues.
    ///
    /// When `field_name` has no DocValues column at all, or a `Some`
    /// column exists index-wide but this particular document's segment
    /// doesn't have it (Issue #1047: mixed segments, e.g. straddling a
    /// `doc_values: false` change or a #1052-era segment boundary), falls
    /// back to the stored document instead of yielding `Null` --
    /// otherwise every such value compares equal and sorting silently
    /// degrades to doc-id order for exactly the documents that lack the
    /// column. Mirrors `FacetCollector::collect_doc`'s stored-document
    /// fallback for the same absent-column case. Uses `document_fields`
    /// rather than `document` to avoid cloning every field of a
    /// wide-schema document just to read one.
    ///
    /// # Errors
    ///
    /// Returns the reader's error when the DocValues or the stored document
    /// cannot be read (Issue #1906), rather than ranking the document as
    /// one without a value.
    fn get(
        &mut self,
        reader: &dyn crate::lexical::reader::LexicalIndexReader,
        doc_id: u64,
    ) -> Result<crate::lexical::core::field::FieldValue> {
        use crate::lexical::core::field::FieldValue;

        let has_dv = match self.has_dv {
            Some(has_dv) => has_dv,
            None => {
                let has_dv = reader.has_doc_values(&self.field_name)?;
                self.has_dv = Some(has_dv);
                has_dv
            }
        };
        if has_dv && let Some(value) = reader.get_doc_value(&self.field_name, doc_id)? {
            return Ok(value);
        }

        Ok(match reader.document_fields(doc_id, &[&self.field_name])? {
            Some(mut fields) => fields.remove(&self.field_name).unwrap_or(FieldValue::Null),
            None => FieldValue::Null,
        })
    }
}

impl<'a> Collector for TopFieldCollector<'a> {
    fn collect(&mut self, doc_id: u64, score: f32) -> Result<()> {
        use crate::lexical::core::field::FieldValue;

        // A document below `min_score` is not a match of the search, so it
        // is not counted (Issue #1472); one above it is, with a zero limit
        // too.
        if score < self.min_score {
            return Ok(());
        }
        self.total_hits += 1;

        // Both gates sit ahead of the reader access on purpose: a
        // zero-limit or below-threshold hit must not cost a lookup.
        if self.top_k.capacity() == 0 {
            return Ok(());
        }

        // Get field value during collection (Lucene-style)
        let value = match &mut self.values {
            SortValues::Field(values) => values.get(self.reader, doc_id)?,
            SortValues::Distance(distances) => {
                match distances.of(self.reader, doc_id, self.top_k.farthest())? {
                    Distance::At(distance) => {
                        distance.map_or(FieldValue::Null, FieldValue::Float64)
                    }
                    // It ranks below every hit of a full top-K.
                    Distance::Farther => return Ok(()),
                }
            }
        };
        self.top_k.push(FieldHit {
            doc_id,
            score,
            value,
        });

        Ok(())
    }

    fn results(&self) -> Vec<SearchHit> {
        self.top_k.sorted_search_hits()
    }

    fn total_hits(&self) -> u64 {
        self.total_hits
    }

    fn needs_more(&self) -> bool {
        // Field-sort values (dates, popularity, ...) have no algebraic
        // upper bound over doc_id-ordered iteration the way BM25 scores
        // do, so — unlike `TopDocsCollector` (#459) — this collector
        // cannot expose a meaningful `min_competitive()` to drive early
        // termination. The previous `self.hits.len() < self.max_docs`
        // short-circuit stopped the searcher loop the instant the heap
        // filled, so any later-iterated doc with a better field value
        // was silently dropped — returning the first K matches by
        // doc_id rather than the true top K by field value (#608).
        // `min_competitive()` / `bmw_capable()` intentionally stay at
        // their trait defaults (`NEG_INFINITY` / `false`): every
        // candidate must be visited for a field-sorted search to be
        // correct.
        true
    }

    fn min_score(&self) -> f32 {
        self.min_score
    }

    fn reset(&mut self) {
        self.top_k.clear();
        self.total_hits = 0;
    }
}

impl PartialEq for FieldScoredDoc {
    fn eq(&self, other: &Self) -> bool {
        self.field_value == other.field_value && self.doc_id == other.doc_id
    }
}

impl Eq for FieldScoredDoc {}

impl PartialOrd for FieldScoredDoc {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Natural ascending order over sort-field values, used as the single
/// source of truth for both [`FieldScoredDoc::cmp`] (heap order) and
/// `FieldTopK::sorted_search_hits` (final output order) — see #608.
///
/// `Null` always sorts greatest (last in ascending order), independent
/// of sort direction; the direction, and where `Null` goes when it is
/// descending, are applied by [`KeyOrder::compare`].
///
/// Mixed-type pairs (#945): `Int64` vs `Float64` compare numerically —
/// a dynamic-schema field can store `42` and `42.5` as different
/// variants, and a type-priority order would be numerically wrong for
/// them. Every other mixed pair orders by [`sort_type_rank`], a
/// deterministic type precedence. Same-rank pairs without a per-type
/// comparison (e.g. two arrays) compare `Equal`; the caller's doc-id
/// tie-break keeps the final order deterministic.
fn compare_sort_key(
    a: &crate::lexical::core::field::FieldValue,
    b: &crate::lexical::core::field::FieldValue,
) -> Ordering {
    use crate::lexical::core::field::FieldValue;

    match (a, b) {
        (FieldValue::Null, FieldValue::Null) => Ordering::Equal,
        (FieldValue::Null, _) => Ordering::Greater,
        (_, FieldValue::Null) => Ordering::Less,
        (FieldValue::Text(a), FieldValue::Text(b)) => a.cmp(b),
        (FieldValue::Int64(a), FieldValue::Int64(b)) => a.cmp(b),
        (FieldValue::Float64(a), FieldValue::Float64(b)) => a.total_cmp(b),
        (FieldValue::Int64(a), FieldValue::Float64(b)) => (*a as f64).total_cmp(b),
        (FieldValue::Float64(a), FieldValue::Int64(b)) => a.total_cmp(&(*b as f64)),
        (FieldValue::Bool(a), FieldValue::Bool(b)) => a.cmp(b),
        (FieldValue::DateTime(a), FieldValue::DateTime(b)) => a.cmp(b),
        (FieldValue::Geo(a), FieldValue::Geo(b)) => a
            .lat
            .total_cmp(&b.lat)
            .then_with(|| a.lon.total_cmp(&b.lon)),
        (FieldValue::Bytes(a, _), FieldValue::Bytes(b, _)) => a.cmp(b),
        _ => sort_type_rank(a).cmp(&sort_type_rank(b)),
    }
}

/// Deterministic precedence for mixed-type sort-key pairs (#945):
/// `Bool < numeric < DateTime < Text < Geo < GeoEcef < Bytes < Vector <
/// Int64Array < Float64Array < GeoArray < GeoEcefArray < DateTimeArray <
/// BoolArray < TextArray < BytesArray < VectorArray`. `Null` never
/// reaches this (handled first in [`compare_sort_key`]); `Int64` and
/// `Float64` share a rank because they compare numerically instead.
/// Exhaustive on purpose: adding a `FieldValue` variant must force a rank
/// decision here.
fn sort_type_rank(v: &crate::lexical::core::field::FieldValue) -> u8 {
    use crate::lexical::core::field::FieldValue;

    match v {
        FieldValue::Null => 0,
        FieldValue::Bool(_) => 1,
        FieldValue::Int64(_) | FieldValue::Float64(_) => 2,
        FieldValue::DateTime(_) => 3,
        FieldValue::Text(_) => 4,
        FieldValue::Geo(_) => 5,
        FieldValue::GeoEcef(_) => 6,
        FieldValue::Bytes(_, _) => 7,
        FieldValue::Vector(_) => 8,
        FieldValue::Int64Array(_) => 9,
        FieldValue::Float64Array(_) => 10,
        FieldValue::GeoArray(_) => 11,
        FieldValue::GeoEcefArray(_) => 12,
        FieldValue::DateTimeArray(_) => 13,
        FieldValue::BoolArray(_) => 14,
        FieldValue::TextArray(_) => 15,
        FieldValue::BytesArray(_) => 16,
        FieldValue::VectorArray(_) => 17,
    }
}

impl Ord for FieldScoredDoc {
    /// Heap order: `Ordering::Less` always means "ranks better", for
    /// both sort directions — `BinaryHeap` (a max-heap) then naturally
    /// pops the `Ord`-greatest element, which is always the current
    /// *worst* ranked document, i.e. the correct eviction target
    /// (#608; mirrors [`ScoredDoc::cmp`]'s min-heap-via-reversal
    /// pattern for `TopDocsCollector`).
    fn cmp(&self, other: &Self) -> Ordering {
        self.order
            .compare(&self.field_value, &other.field_value)
            .then_with(|| self.doc_id.cmp(&other.doc_id))
    }
}

impl PartialEq for ScoredDoc {
    fn eq(&self, other: &Self) -> bool {
        self.score == other.score && self.doc_id == other.doc_id
    }
}

impl Eq for ScoredDoc {}

impl PartialOrd for ScoredDoc {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ScoredDoc {
    /// `Less` ranks better: the higher score, and among equal scores the lower
    /// doc id (Issue #1740). A `BinaryHeap` then has the worst document on top.
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.doc_id.cmp(&other.doc_id))
    }
}

impl TopDocsCollector {
    /// Create a new top docs collector.
    pub fn new(max_docs: usize) -> Self {
        Self::with_min_score(max_docs, 0.0)
    }

    /// Create a new top docs collector with minimum score threshold.
    pub fn with_min_score(max_docs: usize, min_score: f32) -> Self {
        TopDocsCollector {
            max_docs,
            min_score,
            hits: BinaryHeap::new(),
            total_hits: 0,
            total_hits_threshold: None,
            prune_after: max_docs as u64,
            shared: None,
            floor: None,
            published: f32::NEG_INFINITY,
            floor_seen: AtomicU32::new(f32::NEG_INFINITY.to_bits()),
            floor_left: AtomicU32::new(0),
        }
    }

    /// Share `floor` with the other segments of a per-segment fanout (Issue
    /// #1866): this collector raises it with its k-th best score once its
    /// heap is full, and [`Collector::min_competitive`] never returns less
    /// than it, once the total, if one is asked for, has been counted up to
    /// its threshold.
    ///
    /// # Arguments
    ///
    /// * `floor` - The floor the segments share, starting with none.
    pub(crate) fn with_shared_floor(mut self, floor: Arc<SharedFloor>) -> Self {
        self.floor = Some(floor);
        self
    }

    /// Add the matches counted since the last addition to the count shared
    /// with the other segments (Issue #1472), so that the segments searched
    /// after this one see all of them. The fanout calls it when the
    /// segment's search ends: the count is otherwise added only every
    /// [`SHARED_COUNT_EVERY`] matches.
    pub(crate) fn flush_shared_count(&mut self) {
        if let Some(shared) = &mut self.shared
            && shared.pending > 0
        {
            shared
                .total
                .fetch_add(shared.pending, AtomicOrdering::Relaxed);
            shared.pending = 0;
        }
    }

    /// This collector's own floor, which is [`Collector::min_competitive`]
    /// without a shared floor: `NEG_INFINITY` until the heap is full and the
    /// total, if one is asked for, is counted up to its threshold; then the
    /// heap's minimum, the k-th best score.
    #[inline]
    fn own_floor(&self) -> f32 {
        // Every document counted is pushed while the heap has room, so
        // without a threshold `total_hits < prune_after` is
        // `hits.len() < max_docs`. With one, nothing is skipped until the
        // first `threshold` matches are counted (Issue #1472).
        if self.total_hits < self.prune_after {
            return f32::NEG_INFINITY;
        }
        // In a per-segment fanout, the segments together count up to the
        // threshold before any of them prunes.
        if let Some(shared) = &self.shared
            && !self.shared_count_reached(shared)
        {
            return f32::NEG_INFINITY;
        }
        self.hits.peek().map(|d| d.score).unwrap_or(self.min_score)
    }

    /// Whether `shared`, the count the segments of a per-segment fanout
    /// share, has reached the threshold (Issue #1472), counted with what this
    /// segment has not added yet. Once it has, the count is not read again.
    #[inline]
    fn shared_count_reached(&self, shared: &SharedCount) -> bool {
        if shared.reached.load(AtomicOrdering::Relaxed) {
            return true;
        }
        let counted = shared.total.load(AtomicOrdering::Relaxed) + shared.pending;
        if counted < self.total_hits_threshold.unwrap_or(0) {
            return false;
        }
        shared.reached.store(true, AtomicOrdering::Relaxed);
        true
    }

    /// [`Collector::min_competitive`] with `floor`, the floor shared with
    /// the other segments of a per-segment fanout (Issue #1866): the larger
    /// of it and this collector's own floor. It applies before this
    /// segment's heap is full, but not before the total, if one is asked
    /// for, is counted up to its threshold (Issue #1472), by the segments
    /// together or by this collector alone.
    fn with_shared_floor_applied(&self, floor: &SharedFloor) -> f32 {
        let counted = match &self.shared {
            Some(shared) => self.shared_count_reached(shared),
            None => self.total_hits_threshold.is_none() || self.total_hits >= self.prune_after,
        };
        if !counted {
            return f32::NEG_INFINITY;
        }
        let left = self.floor_left.load(AtomicOrdering::Relaxed);
        let seen = if left == 0 {
            let seen = floor.get();
            self.floor_seen
                .store(seen.to_bits(), AtomicOrdering::Relaxed);
            self.floor_left
                .store(FLOOR_READ_EVERY - 1, AtomicOrdering::Relaxed);
            seen
        } else {
            self.floor_left.store(left - 1, AtomicOrdering::Relaxed);
            f32::from_bits(self.floor_seen.load(AtomicOrdering::Relaxed))
        };
        self.own_floor().max(seen)
    }

    /// Count this segment's matches into `total`, which the other segments
    /// of a per-segment fanout share (Issue #1472): the segment prunes only
    /// once its heap is full and `total` has reached the threshold given to
    /// [`Self::with_total_hits_threshold`], so the index as a whole, not
    /// each segment, counts up to it. Call it after setting the threshold.
    ///
    /// # Arguments
    ///
    /// * `total` - The count shared by the segments, starting at 0.
    pub(crate) fn with_shared_total_hits(mut self, total: Arc<AtomicU64>) -> Self {
        self.prune_after = self.max_docs as u64;
        self.shared = Some(SharedCount {
            total,
            pending: 0,
            reached: AtomicBool::new(false),
        });
        self
    }

    /// Count the first `threshold` matches exactly before letting the
    /// searcher prune (Issue #1472): [`Collector::min_competitive`] stays
    /// at negative infinity until [`Collector::total_hits`] reaches
    /// `max(max_docs, threshold)`. `u64::MAX` counts every match; `None`
    /// prunes as soon as the heap is full, as without this call.
    ///
    /// # Arguments
    ///
    /// * `threshold` - The number of matches to count exactly, or `None`.
    pub fn with_total_hits_threshold(mut self, threshold: Option<u64>) -> Self {
        self.total_hits_threshold = threshold;
        self.prune_after = (self.max_docs as u64).max(threshold.unwrap_or(0));
        self
    }

    /// Get the maximum number of documents to collect.
    pub fn max_docs(&self) -> usize {
        self.max_docs
    }

    /// Get the current minimum score in the collection.
    pub fn current_min_score(&self) -> f32 {
        if self.hits.len() < self.max_docs {
            self.min_score
        } else {
            self.hits
                .peek()
                .map(|doc| doc.score)
                .unwrap_or(self.min_score)
        }
    }
}

impl Collector for TopDocsCollector {
    fn collect(&mut self, doc_id: u64, score: f32) -> Result<()> {
        // Check minimum score threshold. A document below it is not a
        // match of the search, so it is not counted (Issue #1472).
        if score < self.min_score {
            return Ok(());
        }
        self.total_hits += 1;
        if let Some(shared) = &mut self.shared {
            shared.pending += 1;
            if shared.pending == SHARED_COUNT_EVERY {
                shared
                    .total
                    .fetch_add(shared.pending, AtomicOrdering::Relaxed);
                shared.pending = 0;
            }
        }

        let scored_doc = ScoredDoc { doc_id, score };

        if self.hits.len() < self.max_docs {
            // We have space, just add it
            self.hits.push(scored_doc);
        } else {
            // Check if this document ranks better than the worst one
            if let Some(worst) = self.hits.peek()
                && scored_doc < *worst
            {
                // Replace the worst document
                self.hits.pop();
                self.hits.push(scored_doc);
            }
        }

        // Share the k-th best score with the other segments once the heap is
        // full, each time it rises (Issue #1866).
        if let Some(floor) = &self.floor
            && self.hits.len() == self.max_docs
            && let Some(kth) = self.hits.peek().map(|doc| doc.score)
            && kth > self.published
        {
            floor.raise(kth);
            self.published = kth;
        }

        Ok(())
    }

    fn results(&self) -> Vec<SearchHit> {
        let mut ranked: Vec<&ScoredDoc> = self.hits.iter().collect();
        ranked.sort_unstable();
        ranked
            .into_iter()
            .map(|doc| SearchHit {
                doc_id: doc.doc_id,
                score: doc.score,
                distance: None,
                document: None,
            })
            .collect()
    }

    fn total_hits(&self) -> u64 {
        self.total_hits
    }

    fn needs_more(&self) -> bool {
        // Top-K collectors must see every candidate: a doc later in
        // the iteration with a higher score still needs to displace
        // the current heap-min. The previous
        // `self.hits.len() < self.max_docs` short-circuit returned the
        // first K matches by `doc_id` rather than the highest-scoring
        // K (#459). Early termination is now driven by
        // [`Collector::min_competitive`] + [`Scorer::max_score`] in
        // the searcher loop, which only fires when no future doc can
        // beat the current K-th score.
        true
    }

    fn min_score(&self) -> f32 {
        self.current_min_score()
    }

    // Inlined into the searchers, which ask once a document: kept to a
    // test and a call, so that a collector without a shared floor runs the
    // code it ran before Issue #1866, inlined as it was, however many
    // searches ask (Issue #2131).
    #[inline(always)]
    fn min_competitive(&self) -> f32 {
        // The MaxScore early-termination signal: once the heap is full
        // the heap-min equals the K-th best score, and any future doc
        // whose upper-bound score is ≤ this value cannot enter the
        // top-K. While the heap has spare slots, return
        // `NEG_INFINITY` so the searcher does not attempt to skip
        // anything before the heap fills; it then looks no bound up
        // either (Issue #1855).
        match &self.floor {
            None => self.own_floor(),
            Some(floor) => self.with_shared_floor_applied(floor),
        }
    }

    fn bmw_capable(&self) -> bool {
        true
    }

    fn requested_top_k(&self) -> Option<usize> {
        Some(self.max_docs)
    }

    fn total_hits_threshold(&self) -> Option<u64> {
        self.total_hits_threshold
    }

    fn set_total_hits(&mut self, total: u64) {
        self.total_hits = total;
    }

    fn reset(&mut self) {
        self.hits.clear();
        self.total_hits = 0;
        if let Some(shared) = &mut self.shared {
            shared.pending = 0;
            shared.reached.store(false, AtomicOrdering::Relaxed);
        }
        // The shared floor cannot fall, so a collector that starts over
        // stops sharing it (Issue #1866).
        self.floor = None;
        self.published = f32::NEG_INFINITY;
        self.floor_seen
            .store(f32::NEG_INFINITY.to_bits(), AtomicOrdering::Relaxed);
        self.floor_left.store(0, AtomicOrdering::Relaxed);
    }
}

/// A collector that just counts the number of matching documents.
#[derive(Debug)]
pub struct CountCollector {
    /// Total number of documents that matched.
    count: u64,
    /// Minimum score threshold.
    min_score: f32,
}

impl CountCollector {
    /// Create a new count collector.
    pub fn new() -> Self {
        CountCollector {
            count: 0,
            min_score: 0.0,
        }
    }

    /// Create a new count collector with minimum score threshold.
    pub fn with_min_score(min_score: f32) -> Self {
        CountCollector {
            count: 0,
            min_score,
        }
    }

    /// Get the current count.
    pub fn count(&self) -> u64 {
        self.count
    }
}

impl Default for CountCollector {
    fn default() -> Self {
        Self::new()
    }
}

impl Collector for CountCollector {
    fn collect(&mut self, _doc_id: u64, score: f32) -> Result<()> {
        if score >= self.min_score {
            self.count += 1;
        }
        Ok(())
    }

    fn results(&self) -> Vec<SearchHit> {
        // Count collector doesn't return actual documents
        Vec::new()
    }

    fn total_hits(&self) -> u64 {
        self.count
    }

    fn needs_more(&self) -> bool {
        // Count collector always needs more to get the full count
        true
    }

    fn min_score(&self) -> f32 {
        self.min_score
    }

    fn reset(&mut self) {
        self.count = 0;
    }
}

/// A collector that collects all matching documents.
#[derive(Debug)]
pub struct AllDocsCollector {
    /// All collected hits.
    hits: Vec<SearchHit>,
    /// Minimum score threshold.
    min_score: f32,
    /// Cached sorted results to avoid repeated clone+sort.
    sorted_cache: RefCell<Option<Vec<SearchHit>>>,
}

impl AllDocsCollector {
    /// Create a new all docs collector.
    pub fn new() -> Self {
        AllDocsCollector {
            hits: Vec::new(),
            min_score: 0.0,
            sorted_cache: RefCell::new(None),
        }
    }

    /// Create a new all docs collector with minimum score threshold.
    pub fn with_min_score(min_score: f32) -> Self {
        AllDocsCollector {
            hits: Vec::new(),
            min_score,
            sorted_cache: RefCell::new(None),
        }
    }
}

impl Default for AllDocsCollector {
    fn default() -> Self {
        Self::new()
    }
}

impl Collector for AllDocsCollector {
    fn collect(&mut self, doc_id: u64, score: f32) -> Result<()> {
        if score >= self.min_score {
            self.hits.push(SearchHit {
                doc_id,
                score,
                distance: None,
                document: None,
            });
            // Invalidate cached sorted results.
            *self.sorted_cache.borrow_mut() = None;
        }
        Ok(())
    }

    fn results(&self) -> Vec<SearchHit> {
        let mut cache = self.sorted_cache.borrow_mut();
        if let Some(ref cached) = *cache {
            return cached.clone();
        }
        let mut results = self.hits.clone();
        results.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
        *cache = Some(results.clone());
        results
    }

    fn total_hits(&self) -> u64 {
        self.hits.len() as u64
    }

    fn needs_more(&self) -> bool {
        // All docs collector always needs more
        true
    }

    fn min_score(&self) -> f32 {
        self.min_score
    }

    fn reset(&mut self) {
        self.hits.clear();
        *self.sorted_cache.borrow_mut() = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_top_docs_collector() {
        let mut collector = TopDocsCollector::new(3);

        assert_eq!(collector.max_docs(), 3);
        assert_eq!(collector.total_hits(), 0);
        assert!(collector.needs_more());

        // Add some documents
        collector.collect(1, 0.5).unwrap();
        collector.collect(2, 0.8).unwrap();
        collector.collect(3, 0.3).unwrap();

        assert_eq!(collector.total_hits(), 3);
        // `needs_more` is `true` even when the heap is full, because a
        // higher-scoring doc later in the iteration can still displace
        // the current worst. Early termination is now driven by
        // `min_competitive` + `Scorer::max_score()` in the searcher
        // loop (see #459).
        assert!(collector.needs_more());

        // Add a better document - should replace the worst
        collector.collect(4, 0.9).unwrap();

        assert_eq!(collector.total_hits(), 4);

        let results = collector.results();
        assert_eq!(results.len(), 3);

        // Results should be sorted by score descending
        assert!(results[0].score >= results[1].score);
        assert!(results[1].score >= results[2].score);

        // The best document should be first
        assert_eq!(results[0].doc_id, 4);
        assert_eq!(results[0].score, 0.9);
    }

    #[test]
    fn test_top_docs_collector_with_min_score() {
        let mut collector = TopDocsCollector::with_min_score(3, 0.5);

        assert_eq!(collector.min_score(), 0.5);

        // Add documents, some below threshold
        collector.collect(1, 0.3).unwrap(); // Below threshold
        collector.collect(2, 0.8).unwrap(); // Above threshold
        collector.collect(3, 0.6).unwrap(); // Above threshold

        // Only the documents at or above `min_score` are counted
        // (Issue #1472).
        assert_eq!(collector.total_hits(), 2);

        let results = collector.results();
        assert_eq!(results.len(), 2); // Only 2 above threshold

        // Check that low-score document was filtered out
        assert!(!results.iter().any(|hit| hit.score == 0.3));
    }

    #[test]
    fn test_top_docs_collector_replaces_lower_after_full() {
        // Verifies the correctness contract restored by the
        // `needs_more = true` change (#459): a higher-scoring doc that
        // arrives **after** the heap fills must displace the current
        // heap-min, regardless of doc-id order. The pre-fix collector
        // short-circuited the search loop the moment the heap filled
        // and returned the first K matches by `doc_id`, dropping any
        // higher-scoring doc that came later in the iteration.
        let mut collector = TopDocsCollector::new(3);

        collector.collect(1, 0.10).unwrap();
        collector.collect(2, 0.20).unwrap();
        collector.collect(3, 0.30).unwrap();
        assert!(collector.needs_more());

        collector.collect(4, 0.99).unwrap();

        let results = collector.results();
        assert_eq!(results.len(), 3);
        assert_eq!(results[0].doc_id, 4);
        assert!((results[0].score - 0.99).abs() < 1e-6);
        // Lowest-scoring doc (1) should have been evicted.
        assert!(results.iter().all(|hit| hit.doc_id != 1));
    }

    /// Among equal scores the lower doc ids stay, and come first, in whatever
    /// order the documents are collected (Issue #1740): the segments of a
    /// fanout are merged in their own order, not in that of their doc ids.
    #[test]
    fn test_top_docs_collector_ranks_ties_by_doc_id() {
        let collected = [
            (8u64, 1.0f32),
            (3, 1.0),
            (9, 2.0),
            (5, 1.0),
            (1, 1.0),
            (4, 2.0),
            (7, 0.5),
        ];
        let ranked = [4u64, 9, 1, 3, 5, 8, 7];
        for limit in 0..=8 {
            for rotation in 0..collected.len() {
                let mut collector = TopDocsCollector::new(limit);
                for i in 0..collected.len() {
                    let (doc_id, score) = collected[(i + rotation) % collected.len()];
                    collector.collect(doc_id, score).unwrap();
                }
                let ids: Vec<u64> = collector.results().iter().map(|hit| hit.doc_id).collect();
                assert_eq!(
                    ids,
                    ranked[..limit.min(ranked.len())],
                    "limit {limit}, rotation {rotation}"
                );
            }
        }
    }

    #[test]
    fn test_top_docs_collector_min_competitive() {
        // Validates the #403 PR-A `min_competitive` signal:
        //   - empty / partially full heap → `NEG_INFINITY` (no useful
        //     bound; the searcher must keep collecting).
        //   - full heap → heap-min, i.e. the K-th best score.
        //   - replaces the worst when a higher score arrives → bound
        //     advances upward.
        let mut collector = TopDocsCollector::new(3);

        assert_eq!(collector.min_competitive(), f32::NEG_INFINITY);

        collector.collect(1, 0.5).unwrap();
        assert_eq!(collector.min_competitive(), f32::NEG_INFINITY);

        collector.collect(2, 0.8).unwrap();
        assert_eq!(collector.min_competitive(), f32::NEG_INFINITY);

        collector.collect(3, 0.3).unwrap();
        // Heap full — bound is the K-th score (lowest of the three).
        assert!((collector.min_competitive() - 0.3).abs() < 1e-6);

        // A higher-scoring doc tightens the bound to the next-lowest.
        collector.collect(4, 0.9).unwrap();
        assert!((collector.min_competitive() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_count_collector() {
        let mut collector = CountCollector::new();

        assert_eq!(collector.count(), 0);
        assert_eq!(collector.total_hits(), 0);
        assert!(collector.needs_more());

        // Add some documents
        collector.collect(1, 0.5).unwrap();
        collector.collect(2, 0.8).unwrap();
        collector.collect(3, 0.3).unwrap();

        assert_eq!(collector.count(), 3);
        assert_eq!(collector.total_hits(), 3);

        // Results should be empty for count collector
        let results = collector.results();
        assert!(results.is_empty());
    }

    #[test]
    fn test_count_collector_with_min_score() {
        let mut collector = CountCollector::with_min_score(0.5);

        // Add documents, some below threshold
        collector.collect(1, 0.3).unwrap(); // Below threshold
        collector.collect(2, 0.8).unwrap(); // Above threshold
        collector.collect(3, 0.6).unwrap(); // Above threshold

        assert_eq!(collector.count(), 2); // Only 2 above threshold
        assert_eq!(collector.total_hits(), 2);
    }

    #[test]
    fn test_all_docs_collector() {
        let mut collector = AllDocsCollector::new();

        assert_eq!(collector.total_hits(), 0);
        assert!(collector.needs_more());

        // Add some documents
        collector.collect(1, 0.5).unwrap();
        collector.collect(2, 0.8).unwrap();
        collector.collect(3, 0.3).unwrap();

        assert_eq!(collector.total_hits(), 3);

        let results = collector.results();
        assert_eq!(results.len(), 3);

        // Results should be sorted by score descending
        assert!(results[0].score >= results[1].score);
        assert!(results[1].score >= results[2].score);

        // Check specific order
        assert_eq!(results[0].doc_id, 2); // score 0.8
        assert_eq!(results[1].doc_id, 1); // score 0.5
        assert_eq!(results[2].doc_id, 3); // score 0.3
    }

    #[test]
    fn test_all_docs_collector_with_min_score() {
        let mut collector = AllDocsCollector::with_min_score(0.5);

        // Add documents, some below threshold
        collector.collect(1, 0.3).unwrap(); // Below threshold
        collector.collect(2, 0.8).unwrap(); // Above threshold
        collector.collect(3, 0.6).unwrap(); // Above threshold

        assert_eq!(collector.total_hits(), 2); // Only 2 above threshold

        let results = collector.results();
        assert_eq!(results.len(), 2);

        // Check that low-score document was filtered out
        assert!(!results.iter().any(|hit| hit.score == 0.3));
    }

    #[test]
    fn test_collector_reset() {
        let mut collector = TopDocsCollector::new(3);

        // Add some documents
        collector.collect(1, 0.5).unwrap();
        collector.collect(2, 0.8).unwrap();

        assert_eq!(collector.total_hits(), 2);
        assert_eq!(collector.results().len(), 2);

        // Reset collector
        collector.reset();

        assert_eq!(collector.total_hits(), 0);
        assert_eq!(collector.results().len(), 0);
        assert!(collector.needs_more());
    }

    #[test]
    fn test_scored_doc_ordering() {
        let doc1 = ScoredDoc {
            doc_id: 1,
            score: 0.5,
        };
        let doc2 = ScoredDoc {
            doc_id: 2,
            score: 0.8,
        };
        let doc3 = ScoredDoc {
            doc_id: 3,
            score: 0.8,
        };

        // Higher score should be "less" (for min-heap)
        assert!(doc2 < doc1);

        // Among equal scores the lower doc_id ranks better (Issue #1740)
        assert!(doc2 < doc3);

        // Test in heap
        let mut heap = BinaryHeap::new();
        heap.push(doc1);
        heap.push(doc2);
        heap.push(doc3);

        // Min-heap: lowest score should be at top
        assert_eq!(heap.peek().unwrap().score, 0.5);
    }

    /// Minimal reader that serves a fixed `doc_id -> FieldValue` map via
    /// DocValues, for [`TopFieldCollector`] tests. Mirrors the shape of
    /// `DvMockReader` in `lexical::search::features::facet`.
    #[derive(Debug)]
    struct FieldValueMockReader {
        values: std::collections::HashMap<u64, crate::lexical::core::field::FieldValue>,
    }

    impl FieldValueMockReader {
        fn new(values: &[(u64, crate::lexical::core::field::FieldValue)]) -> Self {
            Self {
                values: values.iter().cloned().collect(),
            }
        }
    }

    impl crate::lexical::reader::LexicalIndexReader for FieldValueMockReader {
        fn doc_count(&self) -> u64 {
            self.values.len() as u64
        }
        fn max_doc(&self) -> u64 {
            self.values.len() as u64
        }
        fn is_deleted(&self, _doc_id: u64) -> bool {
            false
        }
        fn document(&self, _doc_id: u64) -> Result<Option<crate::Document>> {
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
            Ok(None)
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
        fn get_doc_value(
            &self,
            _field: &str,
            doc_id: u64,
        ) -> Result<Option<crate::lexical::core::field::FieldValue>> {
            Ok(self.values.get(&doc_id).cloned())
        }
        fn has_doc_values(&self, _field: &str) -> Result<bool> {
            // This mock exists to exercise the DocValues path -- see
            // `DocFallbackMockReader` below for the stored-document
            // fallback path (Issue #1053).
            Ok(true)
        }
    }

    /// Build a `TopFieldCollector` over an `Int64` field named `"value"`
    /// and feed it `docs` (`(doc_id, value)` pairs) in order.
    fn collect_field_sorted(docs: &[(u64, i64)], max_docs: usize, ascending: bool) -> Vec<u64> {
        use crate::lexical::core::field::FieldValue;

        let values: Vec<(u64, FieldValue)> = docs
            .iter()
            .map(|(id, v)| (*id, FieldValue::Int64(*v)))
            .collect();
        let reader = FieldValueMockReader::new(&values);
        let mut collector =
            TopFieldCollector::new(max_docs, "value".to_string(), ascending, &reader);
        for (doc_id, _) in docs {
            collector.collect(*doc_id, 0.0).unwrap();
        }
        collector.results().iter().map(|h| h.doc_id).collect()
    }

    // Regression tests for #608: `TopFieldCollector` had two independent
    // bugs. (1) `needs_more()` short-circuited once the heap filled,
    // mirroring the pre-#459 `TopDocsCollector` bug — the searcher loop
    // stopped scanning candidates entirely once `max_docs` hits were
    // collected. (2) Because of (1), `collect()`'s eviction branch never
    // ran in production, hiding the fact that `FieldScoredDoc::Ord` was
    // inverted for BOTH sort directions, so once eviction *did* run it
    // discarded the best candidate instead of the worst. These tests call
    // `collect()` directly (bypassing the searcher loop's `needs_more()`
    // gate entirely) so bug (2) is provable in isolation from bug (1).

    #[test]
    fn test_top_field_collector_desc_evicts_lowest_not_highest() {
        // Values arrive in ascending doc_id / value order; only the last
        // 3 (largest) values are the correct descending top-3.
        let docs: Vec<(u64, i64)> = (1..=5).map(|i| (i, i as i64)).collect();
        let ids = collect_field_sorted(&docs, 3, false);
        assert_eq!(ids, vec![5, 4, 3], "descending top-3 by value");
    }

    #[test]
    fn test_top_field_collector_asc_evicts_highest_not_lowest() {
        let docs: Vec<(u64, i64)> = (1..=5).map(|i| (i, i as i64)).collect();
        let ids = collect_field_sorted(&docs, 3, true);
        assert_eq!(ids, vec![1, 2, 3], "ascending top-3 by value");
    }

    #[test]
    fn test_top_field_collector_needs_more_stays_true_when_full() {
        // Verifies the correctness contract restored by the
        // `needs_more = true` change (mirrors #459's fix for
        // `TopDocsCollector`): a document later in the iteration with a
        // better field value must still be able to displace the current
        // heap-worst. Early termination for field sorts is intentionally
        // left to the searcher's default `min_competitive = NEG_INFINITY`
        // (i.e. no early termination — see `TopFieldCollector::needs_more`
        // doc comment for why enabling block-max pruning here would be unsound).
        use crate::lexical::core::field::FieldValue;

        let values: Vec<(u64, FieldValue)> =
            vec![(1, FieldValue::Int64(10)), (2, FieldValue::Int64(20))];
        let reader = FieldValueMockReader::new(&values);
        let mut collector = TopFieldCollector::new(2, "value".to_string(), false, &reader);

        assert!(collector.needs_more());
        collector.collect(1, 0.0).unwrap();
        collector.collect(2, 0.0).unwrap();

        assert!(
            collector.needs_more(),
            "must stay true even when the heap is full, so later docs can still evict"
        );
    }

    #[test]
    fn test_top_field_collector_results_are_deterministic_on_ties() {
        // All docs share the same field value; the tie-break (doc_id)
        // must make the result order deterministic instead of depending
        // on `BinaryHeap`'s unspecified iteration order.
        let docs: Vec<(u64, i64)> = vec![(3, 1), (1, 1), (2, 1)];
        let ids = collect_field_sorted(&docs, 3, true);
        assert_eq!(ids, vec![1, 2, 3], "ties break by doc_id ascending");
    }

    #[test]
    fn test_top_field_collector_null_ordering() {
        use crate::lexical::core::field::FieldValue;

        let values: Vec<(u64, FieldValue)> = vec![
            (1, FieldValue::Int64(5)),
            (2, FieldValue::Null),
            (3, FieldValue::Int64(1)),
        ];
        let reader = FieldValueMockReader::new(&values);

        // Ascending: Null sorts last (greatest).
        let mut asc = TopFieldCollector::new(3, "value".to_string(), true, &reader);
        for (doc_id, _) in &values {
            asc.collect(*doc_id, 0.0).unwrap();
        }
        let asc_ids: Vec<u64> = asc.results().iter().map(|h| h.doc_id).collect();
        assert_eq!(asc_ids, vec![3, 1, 2]);

        // Descending reverses the whole rank (including the Null
        // placement), so Null sorts first here — this matches the
        // pre-#608 `results()` behavior, which is unchanged by this fix.
        let mut desc = TopFieldCollector::new(3, "value".to_string(), false, &reader);
        for (doc_id, _) in &values {
            desc.collect(*doc_id, 0.0).unwrap();
        }
        let desc_ids: Vec<u64> = desc.results().iter().map(|h| h.doc_id).collect();
        assert_eq!(desc_ids, vec![2, 1, 3]);
    }

    #[test]
    fn test_top_field_collector_zero_limit_returns_empty() {
        let docs: Vec<(u64, i64)> = vec![(1, 10)];
        let ids = collect_field_sorted(&docs, 0, true);
        assert!(ids.is_empty());
    }

    #[test]
    fn test_top_field_collector_reset() {
        use crate::lexical::core::field::FieldValue;

        let values: Vec<(u64, FieldValue)> = vec![(1, FieldValue::Int64(1))];
        let reader = FieldValueMockReader::new(&values);
        let mut collector = TopFieldCollector::new(3, "value".to_string(), true, &reader);

        collector.collect(1, 0.0).unwrap();
        assert_eq!(collector.total_hits(), 1);
        assert_eq!(collector.results().len(), 1);

        collector.reset();

        assert_eq!(collector.total_hits(), 0);
        assert_eq!(collector.results().len(), 0);
        assert!(collector.needs_more());
    }

    /// #945: `Int64` and `Float64` for the same sort field (dynamic
    /// schema can store `42` and `42.5` as different variants) must
    /// compare numerically, not fall to the mixed-type fallback.
    #[test]
    fn sort_key_compares_int_and_float_numerically() {
        use crate::lexical::core::field::FieldValue;

        assert_eq!(
            compare_sort_key(&FieldValue::Int64(1), &FieldValue::Float64(2.5)),
            Ordering::Less
        );
        assert_eq!(
            compare_sort_key(&FieldValue::Float64(2.5), &FieldValue::Int64(3)),
            Ordering::Less
        );
        assert_eq!(
            compare_sort_key(&FieldValue::Float64(3.5), &FieldValue::Int64(3)),
            Ordering::Greater
        );
        assert_eq!(
            compare_sort_key(&FieldValue::Int64(2), &FieldValue::Float64(2.0)),
            Ordering::Equal
        );
    }

    /// #945: mixed non-numeric type pairs must order by a deterministic
    /// type rank instead of collapsing to `Equal`.
    #[test]
    fn sort_key_orders_mixed_types_by_rank() {
        use crate::lexical::core::field::FieldValue;

        // numeric < Text
        assert_eq!(
            compare_sort_key(&FieldValue::Int64(999), &FieldValue::Text("a".into())),
            Ordering::Less
        );
        assert_eq!(
            compare_sort_key(&FieldValue::Text("a".into()), &FieldValue::Float64(999.0)),
            Ordering::Greater
        );
        // Bool < numeric
        assert_eq!(
            compare_sort_key(&FieldValue::Bool(true), &FieldValue::Int64(0)),
            Ordering::Less
        );
        // Text < Bytes
        assert_eq!(
            compare_sort_key(
                &FieldValue::Text("z".into()),
                &FieldValue::Bytes(vec![0], None)
            ),
            Ordering::Less
        );
    }

    /// #945: the documented `Null`-sorts-greatest contract (#608) must
    /// hold against mixed types too.
    #[test]
    fn sort_key_null_stays_greatest() {
        use crate::lexical::core::field::FieldValue;

        for other in [
            FieldValue::Bool(true),
            FieldValue::Int64(i64::MAX),
            FieldValue::Float64(f64::INFINITY),
            FieldValue::Text("zzz".into()),
            FieldValue::Bytes(vec![255], None),
        ] {
            assert_eq!(
                compare_sort_key(&FieldValue::Null, &other),
                Ordering::Greater,
                "Null must sort greatest vs {other:?}"
            );
            assert_eq!(compare_sort_key(&other, &FieldValue::Null), Ordering::Less);
        }
    }

    /// Reader with no DocValues at all, serving field values from stored
    /// documents instead (Issue #1053). Mirrors the shape of `DvMockReader`
    /// in `lexical::search::features::facet`, minus the per-field DocValues
    /// toggle -- `TopFieldCollector` tests here only need the
    /// no-DocValues-at-all case, since `has_dv` is resolved once for the
    /// single sort field, not per document.
    #[derive(Debug)]
    struct DocFallbackMockReader {
        docs: Vec<crate::Document>,
    }

    impl DocFallbackMockReader {
        fn new(docs: Vec<crate::Document>) -> Self {
            Self { docs }
        }
    }

    impl crate::lexical::reader::LexicalIndexReader for DocFallbackMockReader {
        fn doc_count(&self) -> u64 {
            self.docs.len() as u64
        }
        fn max_doc(&self) -> u64 {
            self.docs.len() as u64
        }
        fn is_deleted(&self, _doc_id: u64) -> bool {
            false
        }
        fn document(&self, doc_id: u64) -> Result<Option<crate::Document>> {
            Ok(self.docs.get(doc_id as usize).cloned())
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
            Ok(None)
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
        // `get_doc_value`/`has_doc_values` deliberately left at the
        // trait's defaults (`Ok(None)` / `false`): this reader simulates a
        // field with no DocValues column at all.
    }

    /// Issue #1053 regression: sorting by a `Bytes` field with no
    /// DocValues column must order by content, not silently degrade to
    /// doc-id order. Three documents hold content `[2]`, `[3]`, `[1]` at
    /// doc ids `0`, `1`, `2` respectively, so content order (`[1] < [2] <
    /// [3]`, i.e. doc ids `2, 0, 1`) differs from doc-id order (`0, 1,
    /// 2`) -- this one test is red before the stored-document fallback
    /// (every value resolves to `Null`, yielding doc-id order `[0, 1,
    /// 2]`) and green after (content order `[2, 0, 1]`), directly
    /// distinguishing the two behaviors.
    #[test]
    fn test_top_field_collector_bytes_sort_falls_back_to_stored_document() {
        let docs = vec![
            crate::Document::builder()
                .add_bytes("blob", vec![2])
                .build(), // doc_id 0
            crate::Document::builder()
                .add_bytes("blob", vec![3])
                .build(), // doc_id 1
            crate::Document::builder()
                .add_bytes("blob", vec![1])
                .build(), // doc_id 2
        ];
        let reader = DocFallbackMockReader::new(docs);
        let mut collector = TopFieldCollector::new(3, "blob".to_string(), true, &reader);
        for doc_id in 0..3 {
            collector.collect(doc_id, 0.0).unwrap();
        }
        let ids: Vec<u64> = collector.results().iter().map(|h| h.doc_id).collect();
        assert_eq!(
            ids,
            vec![2, 0, 1],
            "must order by content ([1] < [2] < [3]), not doc id"
        );
    }

    /// Issue #1053 acceptance criterion: `Vector` fields genuinely have no
    /// ordering (`compare_sort_key` falls through to `sort_type_rank`,
    /// which gives every `Vector` the same rank), so the stored-document
    /// fallback must not change their sort order -- it stays doc-id order
    /// either way.
    #[test]
    fn test_top_field_collector_vector_sort_unaffected_by_stored_document_fallback() {
        let docs = vec![
            crate::Document::builder()
                .add_vector("embedding", vec![3.0, 0.0])
                .build(), // doc_id 0
            crate::Document::builder()
                .add_vector("embedding", vec![1.0, 0.0])
                .build(), // doc_id 1
            crate::Document::builder()
                .add_vector("embedding", vec![2.0, 0.0])
                .build(), // doc_id 2
        ];
        let reader = DocFallbackMockReader::new(docs);
        let mut collector = TopFieldCollector::new(3, "embedding".to_string(), true, &reader);
        for doc_id in 0..3 {
            collector.collect(doc_id, 0.0).unwrap();
        }
        let ids: Vec<u64> = collector.results().iter().map(|h| h.doc_id).collect();
        assert_eq!(
            ids,
            vec![0, 1, 2],
            "Vector values always tie on rank, so order stays doc-id order"
        );
    }

    /// Reader where `has_doc_values` reports `true` (simulating "some
    /// segment has this column") but `get_doc_value` always misses
    /// (simulating THIS document's segment lacking the column) — the
    /// mixed-segment case Issue #1047 identified as unreachable via
    /// `DocFallbackMockReader` (which reports `has_doc_values = false`
    /// index-wide, the "no column anywhere" case #1053 already covered).
    #[derive(Debug)]
    struct DocValuesMissMockReader {
        docs: Vec<crate::Document>,
    }

    impl DocValuesMissMockReader {
        fn new(docs: Vec<crate::Document>) -> Self {
            Self { docs }
        }
    }

    impl crate::lexical::reader::LexicalIndexReader for DocValuesMissMockReader {
        fn doc_count(&self) -> u64 {
            self.docs.len() as u64
        }
        fn max_doc(&self) -> u64 {
            self.docs.len() as u64
        }
        fn is_deleted(&self, _doc_id: u64) -> bool {
            false
        }
        fn document(&self, doc_id: u64) -> Result<Option<crate::Document>> {
            Ok(self.docs.get(doc_id as usize).cloned())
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
            Ok(None)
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
        fn has_doc_values(&self, _field: &str) -> Result<bool> {
            Ok(true)
        }
        // `get_doc_value` deliberately left at the trait's default
        // (`Ok(None)`): every lookup misses, as if this doc's segment
        // never wrote the column despite another segment having it.
    }

    /// Issue #1047 regression: when `has_doc_values` is `true` index-wide
    /// but this document's segment misses (`get_doc_value` returns
    /// `Ok(None)`), `get_field_value` must fall back to the stored
    /// document instead of collapsing to `Null`. Before the fix every
    /// value resolved to `Null` (doc-id order `[0, 1, 2]`); after, content
    /// order (`[1] < [2] < [3]`, i.e. `[2, 0, 1]`).
    #[test]
    fn test_top_field_collector_falls_back_when_has_dv_is_true_but_the_value_is_missing() {
        let docs = vec![
            crate::Document::builder()
                .add_bytes("blob", vec![2])
                .build(), // doc_id 0
            crate::Document::builder()
                .add_bytes("blob", vec![3])
                .build(), // doc_id 1
            crate::Document::builder()
                .add_bytes("blob", vec![1])
                .build(), // doc_id 2
        ];
        let reader = DocValuesMissMockReader::new(docs);
        let mut collector = TopFieldCollector::new(3, "blob".to_string(), true, &reader);
        for doc_id in 0..3 {
            collector.collect(doc_id, 0.0).unwrap();
        }
        let ids: Vec<u64> = collector.results().iter().map(|h| h.doc_id).collect();
        assert_eq!(
            ids,
            vec![2, 0, 1],
            "a DocValues miss with has_dv=true must still fall back to the \
             stored document, ordering by content ([1] < [2] < [3]) not doc id"
        );
    }

    // --- FieldTopK (#1127): the reader-free core the fanout merges on ---

    /// Merging per-partition collectors through `FieldTopK` must order
    /// exactly like one collector over the union: mixed Int64/Float64
    /// (#945), Null-last, cross-partition ties and eviction all go
    /// through the same comparator either way. `limit == 4` exercises
    /// eviction in the merge; `limit == 12` keeps every hit so the Null
    /// and tie positions inside the full order are compared too.
    #[test]
    fn field_top_k_merge_matches_one_collector_over_the_union() {
        use crate::lexical::core::field::FieldValue;

        let values: Vec<(u64, FieldValue)> = vec![
            (1, FieldValue::Int64(7)),
            (2, FieldValue::Float64(7.5)),
            (3, FieldValue::Null),
            (4, FieldValue::Int64(7)), // ties with doc 1 across partitions
            (5, FieldValue::Int64(-3)),
            (6, FieldValue::Float64(-3.0)), // ties with doc 5 numerically
            (7, FieldValue::Int64(42)),
            (8, FieldValue::Null),
            (9, FieldValue::Int64(0)),
            (10, FieldValue::Int64(42)),
            (11, FieldValue::Float64(0.25)),
            (12, FieldValue::Int64(-10)),
        ];
        let reader = FieldValueMockReader::new(&values);

        for (ascending, limit) in [(true, 4), (false, 4), (true, 12), (false, 12)] {
            let mut whole = TopFieldCollector::new(limit, "value".to_string(), ascending, &reader);
            for (doc_id, _) in &values {
                whole.collect(*doc_id, 0.0).unwrap();
            }
            let expected: Vec<u64> = whole.results().iter().map(|h| h.doc_id).collect();

            let mut merged = FieldTopK::new(limit, &SortSpec::of_field("v", ascending));
            for partition in 0..3u64 {
                let mut part =
                    TopFieldCollector::new(limit, "value".to_string(), ascending, &reader);
                for (doc_id, _) in values.iter().filter(|(id, _)| id % 3 == partition) {
                    part.collect(*doc_id, 0.0).unwrap();
                }
                for hit in part.into_field_hits() {
                    merged.push(hit);
                }
            }
            let actual: Vec<u64> = merged
                .sorted_search_hits()
                .iter()
                .map(|h| h.doc_id)
                .collect();

            assert_eq!(actual, expected, "ascending = {ascending}, limit = {limit}");
        }
    }

    #[test]
    fn field_top_k_evicts_worst_in_both_directions() {
        use crate::lexical::core::field::FieldValue;

        let ids = |ascending: bool| -> Vec<u64> {
            let mut top_k = FieldTopK::new(3, &SortSpec::of_field("v", ascending));
            for i in 1..=5u64 {
                top_k.push(FieldHit {
                    doc_id: i,
                    score: 0.0,
                    value: FieldValue::Int64(i as i64),
                });
            }
            top_k
                .sorted_search_hits()
                .iter()
                .map(|h| h.doc_id)
                .collect()
        };

        assert_eq!(ids(true), vec![1, 2, 3], "ascending keeps the smallest");
        assert_eq!(ids(false), vec![5, 4, 3], "descending keeps the largest");
    }

    #[test]
    fn field_top_k_zero_capacity_accepts_nothing() {
        use crate::lexical::core::field::FieldValue;

        let mut top_k = FieldTopK::new(0, &SortSpec::of_field("v", true));
        top_k.push(FieldHit {
            doc_id: 1,
            score: 1.0,
            value: FieldValue::Int64(1),
        });

        assert!(top_k.sorted_search_hits().is_empty());
        assert!(top_k.into_sorted_hits().is_empty());
    }

    #[test]
    fn field_top_k_into_sorted_hits_is_best_first_and_keeps_values() {
        use crate::lexical::core::field::FieldValue;

        let mut top_k = FieldTopK::new(3, &SortSpec::of_field("v", true));
        for (doc_id, value) in [(1u64, 30i64), (2, 10), (3, 20), (4, 40)] {
            top_k.push(FieldHit {
                doc_id,
                score: doc_id as f32,
                value: FieldValue::Int64(value),
            });
        }

        let hits: Vec<(u64, f32, FieldValue)> = top_k
            .into_sorted_hits()
            .into_iter()
            .map(|h| (h.doc_id, h.score, h.value))
            .collect();
        assert_eq!(
            hits,
            vec![
                (2, 2.0, FieldValue::Int64(10)),
                (3, 3.0, FieldValue::Int64(20)),
                (1, 1.0, FieldValue::Int64(30)),
            ],
            "best-first, with score and the ranked value moved out intact"
        );
    }

    /// The value that reaches a downstream merge must be the one the
    /// collector actually ranked by -- including a stored-document
    /// fallback value -- not `Null`.
    #[test]
    fn top_field_collector_into_field_hits_carries_the_fallback_value() {
        use crate::lexical::core::field::FieldValue;

        let docs = vec![
            crate::Document::builder()
                .add_bytes("blob", vec![2])
                .build(), // doc_id 0
            crate::Document::builder()
                .add_bytes("blob", vec![3])
                .build(), // doc_id 1
            crate::Document::builder()
                .add_bytes("blob", vec![1])
                .build(), // doc_id 2
        ];
        let reader = DocFallbackMockReader::new(docs);
        let mut collector = TopFieldCollector::new(3, "blob".to_string(), true, &reader);
        for doc_id in 0..3 {
            collector.collect(doc_id, 0.0).unwrap();
        }

        let carried: Vec<(u64, Vec<u8>)> = collector
            .into_field_hits()
            .into_iter()
            .map(|h| match h.value {
                FieldValue::Bytes(content, _) => (h.doc_id, content),
                other => panic!("expected the fallback Bytes value to be carried, got {other:?}"),
            })
            .collect();
        assert_eq!(carried, vec![(2, vec![1]), (0, vec![2]), (1, vec![3])]);
    }

    /// Compile-time gate for #1127: a type holding `&'a dyn
    /// LexicalIndexReader` cannot be `'static`, so this only builds while
    /// `FieldTopK` carries no reader. `Send` is what the rayon fanout
    /// needs of it.
    #[test]
    fn field_top_k_is_reader_free() {
        fn assert_static_send<T: 'static + Send>() {}
        assert_static_send::<FieldTopK>();
    }

    // ── Counting up to a threshold (Issue #1472) ────────────────────────

    /// The `min_competitive` of `collector` after it collects `n`
    /// documents of descending scores, one value per document.
    fn floors_after_each(collector: &mut TopDocsCollector, n: u64) -> Vec<f32> {
        (0..n)
            .map(|i| {
                collector.collect(i, 10.0 - i as f32 * 0.1).unwrap();
                collector.min_competitive()
            })
            .collect()
    }

    #[test]
    fn without_a_threshold_the_floor_is_finite_once_the_heap_is_full() {
        let mut collector = TopDocsCollector::new(3);
        let floors = floors_after_each(&mut collector, 5);
        assert!(floors[..2].iter().all(|f| *f == f32::NEG_INFINITY));
        assert!(floors[2..].iter().all(|f| f.is_finite()), "{floors:?}");
    }

    #[test]
    fn a_threshold_keeps_the_floor_at_negative_infinity_until_it_is_counted() {
        let mut collector = TopDocsCollector::new(3).with_total_hits_threshold(Some(5));
        let floors = floors_after_each(&mut collector, 7);
        // Full after 3, but nothing may be skipped before 5 are counted.
        assert!(
            floors[..4].iter().all(|f| *f == f32::NEG_INFINITY),
            "{floors:?}"
        );
        assert!(floors[4..].iter().all(|f| f.is_finite()), "{floors:?}");
        assert_eq!(collector.total_hits(), 7);
    }

    #[test]
    fn an_exact_count_never_lets_the_searcher_skip() {
        let mut collector = TopDocsCollector::new(3).with_total_hits_threshold(Some(u64::MAX));
        let floors = floors_after_each(&mut collector, 50);
        assert!(floors.iter().all(|f| *f == f32::NEG_INFINITY));
    }

    #[test]
    fn a_threshold_below_the_heap_size_prunes_once_the_heap_is_full() {
        let mut collector = TopDocsCollector::new(3).with_total_hits_threshold(Some(1));
        let floors = floors_after_each(&mut collector, 4);
        assert!(floors[..2].iter().all(|f| *f == f32::NEG_INFINITY));
        assert!(floors[2..].iter().all(|f| f.is_finite()), "{floors:?}");
    }

    #[test]
    fn a_document_below_min_score_is_not_counted_towards_the_threshold() {
        let mut collector =
            TopDocsCollector::with_min_score(1, 0.5).with_total_hits_threshold(Some(2));
        collector.collect(1, 0.9).unwrap();
        collector.collect(2, 0.1).unwrap();
        collector.collect(3, 0.2).unwrap();
        assert_eq!(collector.total_hits(), 1);
        assert_eq!(collector.min_competitive(), f32::NEG_INFINITY);
        collector.collect(4, 0.8).unwrap();
        assert_eq!(collector.total_hits(), 2);
        assert!(collector.min_competitive().is_finite());
    }

    #[test]
    fn a_shared_count_holds_every_segment_until_the_segments_reach_the_threshold() {
        let total = Arc::new(AtomicU64::new(0));
        let new = || {
            TopDocsCollector::new(2)
                .with_total_hits_threshold(Some(SHARED_COUNT_EVERY * 2))
                .with_shared_total_hits(total.clone())
        };
        let mut first = new();
        let mut second = new();
        // Each segment's heap is full long before the threshold.
        for i in 0..SHARED_COUNT_EVERY {
            first.collect(i, 1.0).unwrap();
            assert_eq!(first.min_competitive(), f32::NEG_INFINITY);
        }
        assert_eq!(total.load(AtomicOrdering::Relaxed), SHARED_COUNT_EVERY);
        for i in 0..SHARED_COUNT_EVERY - 1 {
            second.collect(i, 1.0).unwrap();
            assert_eq!(second.min_competitive(), f32::NEG_INFINITY);
        }
        // The last document reaches the threshold, counted with what the
        // second segment has not added yet.
        second.collect(SHARED_COUNT_EVERY, 1.0).unwrap();
        assert!(second.min_competitive().is_finite());
        assert!(first.min_competitive().is_finite());
        assert_eq!(
            first.total_hits() + second.total_hits(),
            SHARED_COUNT_EVERY * 2
        );
    }

    // ── A floor shared by the segments of a fanout (Issue #1866) ─────────

    /// The shared floor keeps `TopDocsCollector` `Send` and `Sync`, as it
    /// was before: a `Cell` for the floor's copy made it `!Sync`.
    #[test]
    fn a_top_docs_collector_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<TopDocsCollector>();
    }

    /// A collector of the `k` best documents sharing `floor`.
    fn sharing(floor: &Arc<SharedFloor>, k: usize) -> TopDocsCollector {
        TopDocsCollector::new(k).with_shared_floor(Arc::clone(floor))
    }

    /// A segment prunes with the k-th best score another has reached, from
    /// its first document on: the floor is the next float below it, so a
    /// tie passes. Once the segment's own k-th best score is higher, that
    /// is its floor.
    #[test]
    fn a_collector_prunes_with_the_kth_best_score_another_reached() {
        let floor = Arc::new(SharedFloor::default());
        let mut first = sharing(&floor, 2);
        first.collect(1, 5.0).unwrap();
        assert_eq!(
            floor.get(),
            f32::NEG_INFINITY,
            "nothing before the heap is full"
        );
        first.collect(2, 4.0).unwrap();

        let mut second = sharing(&floor, 2);
        assert_eq!(second.min_competitive(), 4.0f32.next_down());
        second.collect(3, 6.0).unwrap();
        second.collect(4, 7.0).unwrap();
        assert_eq!(second.min_competitive(), 6.0);
        assert_eq!(floor.get(), 6.0f32.next_down());
    }

    /// The floor never falls, and a collector reads it again only after
    /// answering [`FLOOR_READ_EVERY`] asks from the copy it read.
    #[test]
    fn the_shared_floor_never_falls_and_is_read_every_so_many_asks() {
        let floor = Arc::new(SharedFloor::default());
        let reader = sharing(&floor, 2);
        assert_eq!(reader.min_competitive(), f32::NEG_INFINITY);

        let mut high = sharing(&floor, 1);
        high.collect(1, 4.0).unwrap();
        let mut low = sharing(&floor, 1);
        low.collect(2, 1.0).unwrap();
        assert_eq!(
            floor.get(),
            4.0f32.next_down(),
            "a lower score raises nothing"
        );

        for _ in 1..FLOOR_READ_EVERY {
            assert_eq!(reader.min_competitive(), f32::NEG_INFINITY);
        }
        assert_eq!(reader.min_competitive(), 4.0f32.next_down());
    }

    /// With a total asked for, the shared floor waits, as the segments' own
    /// floors do, until the count they share reaches the threshold (Issue
    /// #1472); a segment that ends its search adds what it counted.
    #[test]
    fn the_shared_floor_waits_for_the_threshold() {
        let floor = Arc::new(SharedFloor::default());
        let total = Arc::new(AtomicU64::new(0));
        let new = || {
            TopDocsCollector::new(2)
                .with_total_hits_threshold(Some(4))
                .with_shared_total_hits(total.clone())
                .with_shared_floor(floor.clone())
        };
        let mut first = new();
        first.collect(1, 5.0).unwrap();
        first.collect(2, 4.0).unwrap();
        first.collect(3, 3.0).unwrap();
        assert_eq!(floor.get(), 4.0f32.next_down());

        let second = new();
        assert_eq!(
            second.min_competitive(),
            f32::NEG_INFINITY,
            "3 of 4 counted"
        );
        first.collect(4, 2.0).unwrap();
        assert_eq!(second.min_competitive(), f32::NEG_INFINITY, "not added yet");
        first.flush_shared_count();
        assert_eq!(total.load(AtomicOrdering::Relaxed), 4);
        assert_eq!(second.min_competitive(), 4.0f32.next_down());
    }

    /// A k-th best score of 0, or one that is not a number, raises nothing.
    /// The next float below 0 is negative, and its bits, with the sign bit
    /// set, would win every later `fetch_max`, holding the floor below 0,
    /// where it skips nothing and only makes the searchers look the scorers'
    /// bounds up.
    #[test]
    fn a_kth_best_score_of_zero_or_nan_raises_no_floor() {
        let floor = Arc::new(SharedFloor::default());
        let mut zero = sharing(&floor, 1);
        zero.collect(1, 0.0).unwrap();
        let mut nan = sharing(&floor, 1);
        nan.collect(2, f32::NAN).unwrap();
        assert_eq!(floor.get(), f32::NEG_INFINITY);
        assert_eq!(sharing(&floor, 1).min_competitive(), f32::NEG_INFINITY);
    }

    /// A collector that starts over stops sharing the floor, which cannot
    /// fall back with it.
    #[test]
    fn a_reset_collector_stops_sharing_the_floor() {
        let floor = Arc::new(SharedFloor::default());
        let mut other = sharing(&floor, 1);
        other.collect(1, 9.0).unwrap();
        let mut collector = sharing(&floor, 2);
        assert_eq!(collector.min_competitive(), 9.0f32.next_down());

        collector.reset();
        assert_eq!(collector.min_competitive(), f32::NEG_INFINITY);
        collector.collect(2, 3.0).unwrap();
        collector.collect(3, 2.0).unwrap();
        assert_eq!(collector.min_competitive(), 2.0);
        assert_eq!(floor.get(), 9.0f32.next_down(), "it raises nothing either");
    }

    #[test]
    fn set_total_hits_replaces_the_count() {
        let mut collector = TopDocsCollector::new(3).with_total_hits_threshold(Some(10));
        collector.collect(1, 1.0).unwrap();
        collector.set_total_hits(42);
        assert_eq!(collector.total_hits(), 42);
    }

    #[test]
    fn a_top_field_collector_counts_only_documents_at_or_above_min_score() {
        use crate::lexical::core::field::FieldValue;

        let values: Vec<(u64, FieldValue)> =
            (1..=3).map(|i| (i, FieldValue::Int64(i as i64))).collect();
        let reader = FieldValueMockReader::new(&values);
        let mut collector =
            TopFieldCollector::with_min_score(0, 0.5, "value".to_string(), true, &reader);
        collector.collect(1, 0.9).unwrap();
        collector.collect(2, 0.1).unwrap();
        collector.collect(3, 0.6).unwrap();
        // A zero limit still counts the matches.
        assert_eq!(collector.total_hits(), 2);
    }
}
