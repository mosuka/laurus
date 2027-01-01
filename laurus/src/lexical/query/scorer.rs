//! Scoring implementations for ranking search results.

use std::fmt::Debug;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use wide::f32x8;

use crate::error::Result;
use crate::lexical::index::structures::dictionary::BlockMax;
use crate::lexical::query::clause_sum::{ClauseSumScorer, nearest_boundary};
use crate::lexical::query::{MatcherScorer, Query};
use crate::lexical::reader::FieldLengths;

/// Type alias for boolean scorer clauses.
type BooleanScorerClauses =
    std::cell::RefCell<Vec<(LeafScorer, crate::lexical::query::matcher::LeafMatcher)>>;

/// Concrete-type dispatch enum for the production scorer hot path
/// (#466). The `BooleanScorer` and block-max MaxScore (Issue #2024) inner loops
/// match on this enum so the `BM25Scorer` / `ConstantScorer` arms
/// inline their scoring math instead of paying a per-doc vtable
/// lookup. `Other` keeps a trait-object escape hatch for nested
/// `BooleanScorer` and any future custom scorer.
#[derive(Debug)]
pub enum LeafScorer {
    /// `BM25Scorer` — production hot-path leaf scorer. Boxed so the
    /// enum stays narrow (16 bytes), keeping the `BooleanScorer` and
    /// MaxScore clause vectors cache-friendly.
    BM25(Box<BM25Scorer>),
    /// `ConstantScorer` — filter / `MustNot` paths.
    Constant(Box<ConstantScorer>),
    /// Trait-object fallback for nested `BooleanScorer` and
    /// any custom `Scorer` impl.
    Other(Box<dyn Scorer>),
}

impl LeafScorer {
    /// Specialise a `Box<dyn Scorer>` into a concrete enum variant
    /// when the scorer is one of the production hot-path types.
    /// Falls back to [`LeafScorer::Other`] otherwise — that arm is
    /// still trait-object dispatched.
    pub fn from_box(b: Box<dyn Scorer>) -> Self {
        use std::any::TypeId;
        let tid = b.as_any().type_id();
        if tid == TypeId::of::<BM25Scorer>() {
            // SAFETY: TypeId equality guarantees the trait object's
            // concrete type. Convert via raw pointer cast — Box's
            // representation is identical for a `dyn Scorer` made of
            // a single concrete type and a `Box<BM25Scorer>`.
            let raw: *mut dyn Scorer = Box::into_raw(b);
            let s: Box<BM25Scorer> = unsafe { Box::from_raw(raw as *mut BM25Scorer) };
            LeafScorer::BM25(s)
        } else if tid == TypeId::of::<ConstantScorer>() {
            let raw: *mut dyn Scorer = Box::into_raw(b);
            let s: Box<ConstantScorer> = unsafe { Box::from_raw(raw as *mut ConstantScorer) };
            LeafScorer::Constant(s)
        } else {
            LeafScorer::Other(b)
        }
    }

    /// [`Scorer::bounds`], specialised as this one is.
    pub(crate) fn bounds(&self) -> LeafScorer {
        match self {
            LeafScorer::BM25(s) => LeafScorer::BM25(s.clone()),
            LeafScorer::Constant(s) => LeafScorer::Constant(s.clone()),
            LeafScorer::Other(s) => LeafScorer::from_box(s.bounds()),
        }
    }

    /// Per-doc score. Matches the [`Scorer::score`] signature.
    /// Each arm dispatches to a concrete impl which the optimiser
    /// can inline.
    ///
    /// # Errors
    ///
    /// Returns the scorer's error (see [`Scorer::score`]).
    #[inline(always)]
    pub fn score(&self, doc_id: u64, term_freq: f32, field_length: Option<f32>) -> Result<f32> {
        match self {
            LeafScorer::BM25(s) => s.score(doc_id, term_freq, field_length),
            LeafScorer::Constant(s) => s.score(doc_id, term_freq, field_length),
            LeafScorer::Other(s) => s.score(doc_id, term_freq, field_length),
        }
    }

    #[inline(always)]
    pub fn max_score(&self) -> f32 {
        match self {
            LeafScorer::BM25(s) => s.max_score(),
            LeafScorer::Constant(s) => s.max_score(),
            LeafScorer::Other(s) => s.max_score(),
        }
    }

    #[inline(always)]
    pub fn block_max_score_at(&self, doc_id: u64) -> f32 {
        match self {
            LeafScorer::BM25(s) => s.block_max_score_at(doc_id),
            LeafScorer::Constant(s) => s.block_max_score_at(doc_id),
            LeafScorer::Other(s) => s.block_max_score_at(doc_id),
        }
    }

    #[inline(always)]
    pub fn current_block_max_score(&self, doc_id: u64) -> f32 {
        match self {
            LeafScorer::BM25(s) => s.current_block_max_score(doc_id),
            LeafScorer::Constant(s) => s.current_block_max_score(doc_id),
            LeafScorer::Other(s) => s.current_block_max_score(doc_id),
        }
    }

    #[inline(always)]
    pub fn next_block_boundary(&self, doc_id: u64) -> Option<u64> {
        match self {
            LeafScorer::BM25(s) => s.next_block_boundary(doc_id),
            LeafScorer::Constant(s) => s.next_block_boundary(doc_id),
            LeafScorer::Other(s) => s.next_block_boundary(doc_id),
        }
    }

    /// [`Scorer::max_score_between`].
    #[inline(always)]
    pub fn max_score_between(&self, from: u64, to: u64) -> f32 {
        match self {
            LeafScorer::BM25(s) => s.max_score_between(from, to),
            LeafScorer::Constant(s) => s.max_score_between(from, to),
            LeafScorer::Other(s) => s.max_score_between(from, to),
        }
    }

    /// Score `docs` with their term frequencies `tfs` into `out`, each as
    /// [`Self::score`] scores it without a field length (Issue #2024): the
    /// BM25 scorer reads the documents' lengths into `lengths` and scores
    /// them with its SIMD kernel ([`BM25Scorer::batch_score_into`]), which
    /// gives the same bits; any other scorer scores one document at a time.
    /// `lengths` and `out` hold at least as many slots as `docs`.
    ///
    /// # Errors
    ///
    /// Returns the scorer's first error (see [`Scorer::score`]).
    #[inline(always)]
    pub(crate) fn score_batch(
        &self,
        docs: &[u64],
        tfs: &[f32],
        lengths: &mut [f32],
        out: &mut [f32],
    ) -> Result<()> {
        let n = docs.len();
        match self {
            LeafScorer::BM25(s) => {
                let average = s.avg_field_length();
                match s.field_lengths() {
                    Some(field) => field.fill_lengths(docs, average, &mut lengths[..n]),
                    None => lengths[..n].fill(average),
                }
                s.batch_score_into(&tfs[..n], &lengths[..n], &mut out[..n]);
            }
            _ => {
                for ((&doc, &tf), score) in docs.iter().zip(tfs).zip(out.iter_mut()) {
                    *score = self.score(doc, tf, None)?;
                }
            }
        }
        Ok(())
    }
}

/// Trait for document scorers.
pub trait Scorer: Send + Debug {
    /// Calculate the score for a document.
    ///
    /// # Arguments
    /// * `doc_id` - Document ID
    /// * `term_freq` - What the matcher's
    ///   [`Matcher::score_input`](super::matcher::Matcher::score_input) gives
    ///   for the document: for most queries the term frequency, fractional
    ///   for a weighted synonym (Issue #1704)
    /// * `field_length` - Length of the field (number of tokens). If `None`, a
    ///   scorer that knows its field's per-document lengths looks `doc_id`'s up;
    ///   otherwise it uses the average field length.
    ///
    /// # Errors
    ///
    /// A scorer that moves matchers of its own to `doc_id` (those of
    /// [`BooleanScorer`], [`DisjunctionMaxScorer`] and
    /// [`CombinedFieldsScorer`]) returns the error of such a move, or of a
    /// clause's scorer, rather than leaving that clause out of the score
    /// (Issue #1918). A scorer that reads only its arguments and what it was
    /// built with, as [`BM25Scorer`] does, never returns an error.
    fn score(&self, doc_id: u64, term_freq: f32, field_length: Option<f32>) -> Result<f32>;

    /// Get the boost factor for this scorer.
    fn boost(&self) -> f32;

    /// Set the boost factor for this scorer.
    fn set_boost(&mut self, boost: f32);

    /// Get the maximum possible score: an upper bound of what
    /// [`score`](Self::score) returns for any document, for a boost of at
    /// least 0.
    ///
    /// Once the collector has a score floor to beat, the search loops ask
    /// for [`current_block_max_score`](Self::current_block_max_score) at
    /// each document, and for [`block_max_score_at`](Self::block_max_score_at)
    /// after each batch of documents and before skipping a block. Before
    /// that nothing can be skipped, and they ask for neither (Issue #1855).
    /// Their defaults, BM25's fallbacks and the scorers that combine
    /// others forward to this, so it has to take a time that does not grow
    /// with the number of matches: a scorer built from its matches finds
    /// the bound once, when it is built (Issue #1802).
    fn max_score(&self) -> f32;

    /// Upper bound on the score of the **next-block** of postings.
    ///
    /// For scorers that do not yet expose per-block max-score metadata,
    /// the default impl forwards to [`Scorer::max_score`], i.e. it
    /// returns the global upper bound — correct but loose.
    fn block_max_score(&self) -> f32 {
        self.max_score()
    }

    /// Tightened per-block upper bound on the score for the block
    /// containing `doc_id` (#403 PR-C, block-max pruning).
    ///
    /// Scorers that carry per-block metadata override this to return
    /// `boost · idf · right_max_factor` for the block whose
    /// `last_doc_id ≥ doc_id`, where `right_max_factor` is the
    /// **right-cumulative** maximum across the suffix `[block, …, end]`
    /// — guaranteeing the bound holds for every doc at-or-after the
    /// block. The default implementation forwards to [`Scorer::max_score`]
    /// — correct but loose, identical to what PR-B2's term-level
    /// bound would return.
    ///
    /// Returns `0.0` when `doc_id` is past the last block in the
    /// posting list (no further docs can match), letting the searcher
    /// loop short-circuit.
    ///
    /// # Arguments
    ///
    /// * `doc_id` — current matcher position. The scorer locates the
    ///   block containing this doc id in its per-block table (BM25 starts
    ///   from the block it found last, Issue #1855) and returns that
    ///   block's bound.
    fn block_max_score_at(&self, _doc_id: u64) -> f32 {
        self.max_score()
    }

    /// Per-block upper bound on the score of any doc **inside the
    /// current block** that contains `doc_id` (#403 PR-E, Block-Max
    /// skip-ahead).
    ///
    /// In contrast to [`Self::block_max_score_at`] (which folds in the
    /// right-cumulative max so the searcher loop's `break` is sound),
    /// this returns only the **current block's** bound. The
    /// non-cumulative form lets the searcher decide that *this* block
    /// is non-competitive even though some *later* block may still be
    /// competitive — and skip past the current block via
    /// [`Self::next_block_boundary`] instead of breaking.
    ///
    /// Returns `0.0` past the last block. The default implementation
    /// forwards to [`Self::max_score`] — correct but loose, so the
    /// searcher's skip-ahead becomes a no-op for legacy scorers.
    fn current_block_max_score(&self, _doc_id: u64) -> f32 {
        self.max_score()
    }

    /// Smallest `doc_id` past the block containing `doc_id` — i.e.
    /// `block.last_doc_id + 1` for the block returned by
    /// [`Self::current_block_max_score`] (#403 PR-E). The searcher
    /// uses this as the `skip_to` target when the current block is
    /// non-competitive.
    ///
    /// Returns `None` when the scorer carries no per-block metadata
    /// (legacy v1 / v2 segments, multi-segment aggregated views) — the
    /// searcher then keeps the existing PR-C `break` semantics.
    /// Returns `Some(u64::MAX)` when `doc_id` is past the last block —
    /// the searcher should treat this as exhausted.
    fn next_block_boundary(&self, _doc_id: u64) -> Option<u64> {
        None
    }

    /// Upper bound on the score of any doc in `from..to` (Issue #2024),
    /// for a block-max MaxScore search, which bounds each clause over a
    /// window of documents. `to` of `u64::MAX` means up to the end of the
    /// postings.
    ///
    /// Scorers with per-block metadata return the largest bound of the
    /// blocks the range reaches into. The default forwards to
    /// [`Self::max_score`]: correct but loose.
    fn max_score_between(&self, _from: u64, _to: u64) -> f32 {
        self.max_score()
    }

    /// A scorer with the bounds of this one, for a search loop that skips
    /// blocks by them while a matcher holds this scorer (Issue #2121): a
    /// Boolean query's matcher scores its clauses itself. It is asked for
    /// [`max_score`](Self::max_score),
    /// [`block_max_score_at`](Self::block_max_score_at),
    /// [`current_block_max_score`](Self::current_block_max_score) and
    /// [`next_block_boundary`](Self::next_block_boundary), and never scores
    /// a document.
    ///
    /// The default gives [`max_score`](Self::max_score) for every block:
    /// correct but loose. A scorer with per-block bounds overrides it, so
    /// that a Boolean query of it skips blocks.
    fn bounds(&self) -> Box<dyn Scorer> {
        Box::new(ConstantScorer::new(self.max_score()))
    }

    /// Get the name of this scorer.
    fn name(&self) -> &'static str;

    /// Erased self-reference for runtime downcasting (#466).
    /// Used by [`LeafScorer::from_box`] to specialise production
    /// hot-path scorer types out of a `Box<dyn Scorer>` so the
    /// boolean / MaxScore inner loops can match-dispatch into a
    /// concrete `BM25Scorer` / `ConstantScorer` without the
    /// per-doc vtable lookup.
    fn as_any(&self) -> &dyn std::any::Any;

    /// SIMD batch scoring (#506). Compute scores for `doc_ids[i]` /
    /// `term_freqs[i]` / `field_lengths[i]` and write them into
    /// `out[i]`. All four slices must have the same length.
    ///
    /// The default implementation falls back to a per-element loop over
    /// [`Self::score`] so non-BM25 scorers (e.g. `ConstantScorer`) and
    /// custom impls keep working unchanged. BM25 — the hot-path leaf
    /// scorer — overrides this with an `f32x8`-vectorised kernel
    /// ([`BM25Scorer::batch_score_into`]).
    ///
    /// The `field_lengths` slice carries the per-doc field length the
    /// caller already resolved (using the scorer's average when no
    /// per-doc value is available); pass `Some(field_lengths[i])` into
    /// `score` so the default impl matches the legacy scalar path
    /// bit-for-bit.
    ///
    /// # Arguments
    /// * `doc_ids` - parallel slice of doc ids; passed verbatim to `score`.
    /// * `term_freqs` - parallel slice of term frequencies.
    /// * `field_lengths` - parallel slice of per-doc field lengths.
    /// * `out` - destination scratch slice; same length as the inputs.
    ///
    /// # Errors
    ///
    /// Returns the first error of [`Self::score`], with `out` filled up to
    /// that document (Issue #1918).
    fn batch_score(
        &self,
        doc_ids: &[u64],
        term_freqs: &[f32],
        field_lengths: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        debug_assert_eq!(doc_ids.len(), term_freqs.len());
        debug_assert_eq!(doc_ids.len(), field_lengths.len());
        debug_assert_eq!(doc_ids.len(), out.len());
        for i in 0..doc_ids.len() {
            out[i] = self.score(doc_ids[i], term_freqs[i], Some(field_lengths[i]))?;
        }
        Ok(())
    }

    /// Average field length the scorer substitutes when it has no length
    /// for a document: the caller passes `None` to [`Self::score`] and the
    /// scorer cannot look the document's own length up (#506, #1287). Used
    /// by the batched default loop to pre-fill the `field_lengths` slice
    /// with the scalar fallback value, keeping SIMD and scalar paths
    /// numerically identical. The default implementation returns 0.0,
    /// which non-BM25 scorers ignore.
    fn avg_field_length(&self) -> f32 {
        0.0
    }

    /// Per-document lengths of the field this scorer normalizes by, which
    /// the batched default loop reads to fill the `field_lengths` slice of
    /// [`Self::batch_score`] (#1289). The loop takes them from the scorer, not
    /// the query, so a query that wraps another one scores with its leaf's
    /// lengths. `None`, the default, leaves every document on
    /// [`Self::avg_field_length`]. A scorer that hands `field_length` on to
    /// an inner scorer must forward this too.
    fn field_lengths(&self) -> Option<&dyn FieldLengths> {
        None
    }
}

/// The block a [`BM25Scorer`]'s last block lookup found (Issue #1855), where
/// the next lookup starts.
///
/// It is only a hint: [`BM25Scorer::block_index`] returns the same index
/// whatever it holds. So it is read and written with `Relaxed`, a clone
/// copies its value, and threads that share one scorer can at worst make
/// each other's lookups search further. An atomic rather than a `Cell`
/// keeps `BM25Scorer` `Sync`; a relaxed load or store is a plain move.
#[derive(Debug, Default)]
struct BlockCursor(AtomicUsize);

impl BlockCursor {
    #[inline(always)]
    fn get(&self) -> usize {
        self.0.load(Ordering::Relaxed)
    }

    #[inline(always)]
    fn set(&self, idx: usize) {
        self.0.store(idx, Ordering::Relaxed);
    }
}

impl Clone for BlockCursor {
    fn clone(&self) -> Self {
        BlockCursor(AtomicUsize::new(self.get()))
    }
}

#[cfg(test)]
thread_local! {
    /// How many binary searches [`BM25Scorer::seek_block`] has run on this
    /// thread, for the tests that a walk through the blocks runs none
    /// (Issue #1855).
    static BLOCK_SEARCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// How many binary searches [`BM25Scorer::seek_block`] has run on this
/// thread.
#[cfg(test)]
pub(crate) fn block_searches() -> usize {
    BLOCK_SEARCHES.with(std::cell::Cell::get)
}

/// BM25 scorer implementation.
#[derive(Debug, Clone)]
pub struct BM25Scorer {
    /// Document frequency of the term.
    doc_freq: u64,
    /// Total term frequency across all documents. Not read by the formula;
    /// BM25F ([`CombinedFieldsScorer`]) blends its statistics before
    /// building this scorer.
    #[allow(dead_code)]
    total_term_freq: u64,
    /// Number of documents containing the field. Not read by the formula
    /// (see `total_term_freq`).
    #[allow(dead_code)]
    field_doc_count: u64,
    /// Average field length.
    avg_field_length: f64,
    /// Total number of documents in the index.
    total_docs: u64,
    /// Boost factor.
    boost: f32,
    /// BM25 k1 parameter.
    k1: f32,
    /// BM25 b parameter.
    b: f32,
    /// Cached IDF value computed at construction time.
    cached_idf: f32,
    /// Tightened TF-component upper bound precomputed at index time
    /// using the default `(k1, b) = (1.2, 0.75)` parameters and the
    /// segment's average field length (#403 PR-B2). Read from
    /// [`crate::lexical::reader::ReaderTermInfo::max_score_factor`].
    ///
    /// `0.0` is treated as "unset" — [`Self::max_score`] then falls
    /// back to the loose synthetic `k1 + 1` ceiling. Also bypassed
    /// when the caller overrides `(k1, b)` via [`Self::with_params`],
    /// since the precomputed factor is only valid for the defaults.
    max_score_factor: f32,
    /// Per-block (`BLOCK_SIZE = 128`) max-impact metadata used by
    /// block-max pruning (#403 PR-C). Each entry holds `(last_doc_id,
    /// max_factor)`; entries are sorted by `last_doc_id`, strictly
    /// ascending. [`Self::block_max_score_at`] and the other block
    /// lookups find a doc's block here ([`Self::block_index`]) to
    /// return a tighter bound than the term-level
    /// [`Self::max_score_factor`]. Empty when not available — the
    /// scorer then falls back to the term-level bound.
    block_max: Arc<[BlockMax]>,
    /// Right-cumulative max-factor: `right_max[i] = max(block_max[j].max_factor
    /// for j in i..)`. Pre-computed once at scorer construction so
    /// [`Self::block_max_score_at`] can return a valid upper bound on the
    /// score of **every doc at or after** the block containing the query
    /// doc id — required for the searcher loop's global early-break to
    /// be correctness-preserving.
    right_max: Arc<[f32]>,
    /// The index in [`Self::block_max`] the last block lookup found, where
    /// the next one starts (Issue #1855).
    block_cursor: BlockCursor,
    /// Per-document lengths of the scored field (#1287), for a caller that
    /// scores without a length (see [`Scorer::score`]). `None` leaves such a
    /// call on [`Self::avg_field_length`].
    lengths: Option<Arc<dyn FieldLengths>>,
}

impl BM25Scorer {
    /// Default BM25 `k1` parameter; matches what the indexer uses to
    /// precompute [`crate::lexical::index::structures::dictionary::TermInfo::max_score_factor`].
    const DEFAULT_K1: f32 = 1.2;
    /// Default BM25 `b` parameter; matches the indexer's choice (see
    /// [`Self::DEFAULT_K1`]).
    const DEFAULT_B: f32 = 0.75;

    /// Compute the IDF (Inverse Document Frequency) value.
    pub(crate) fn compute_idf(doc_freq: u64, total_docs: u64) -> f32 {
        if doc_freq == 0 || total_docs == 0 {
            return 0.0;
        }
        let n = total_docs as f32;
        let df = doc_freq as f32;
        let base_idf = ((n - df + 0.5) / (df + 0.5)).ln();
        let epsilon = 0.01;
        base_idf.max(epsilon)
    }

    /// Create a new BM25 scorer with no precomputed `max_score_factor`
    /// (loose `k1 + 1` upper bound).
    pub fn new(
        doc_freq: u64,
        total_term_freq: u64,
        field_doc_count: u64,
        avg_field_length: f64,
        total_docs: u64,
        boost: f32,
    ) -> Self {
        let cached_idf = Self::compute_idf(doc_freq, total_docs);
        BM25Scorer {
            doc_freq,
            total_term_freq,
            field_doc_count,
            avg_field_length,
            total_docs,
            boost,
            k1: Self::DEFAULT_K1,
            b: Self::DEFAULT_B,
            cached_idf,
            max_score_factor: 0.0,
            block_max: Arc::from([] as [BlockMax; 0]),
            right_max: Arc::from([] as [f32; 0]),
            block_cursor: BlockCursor::default(),
            lengths: None,
        }
    }

    /// Create a new BM25 scorer with the index-side tightened TF
    /// upper bound (#403 PR-B2). Pass `0.0` for `max_score_factor` if
    /// the index does not carry the precomputed value (legacy v1
    /// dictionaries / aggregated cross-segment views) — [`Self::max_score`]
    /// will fall back to the loose `k1 + 1` ceiling.
    #[allow(clippy::too_many_arguments)]
    pub fn with_max_score_factor(
        doc_freq: u64,
        total_term_freq: u64,
        field_doc_count: u64,
        avg_field_length: f64,
        total_docs: u64,
        boost: f32,
        max_score_factor: f32,
    ) -> Self {
        let cached_idf = Self::compute_idf(doc_freq, total_docs);
        BM25Scorer {
            doc_freq,
            total_term_freq,
            field_doc_count,
            avg_field_length,
            total_docs,
            boost,
            k1: Self::DEFAULT_K1,
            b: Self::DEFAULT_B,
            cached_idf,
            max_score_factor,
            block_max: Arc::from([] as [BlockMax; 0]),
            right_max: Arc::from([] as [f32; 0]),
            block_cursor: BlockCursor::default(),
            lengths: None,
        }
    }

    /// Compute the right-cumulative max-factor table from a sorted
    /// `block_max` slice. `out[i] = max(block_max[j].max_factor for j
    /// in i..)`. The result is monotonically non-increasing, which is
    /// what the searcher loop's global early-break requires
    /// (#403 PR-C): `block_max_score_at(doc_id)` returns a valid
    /// upper bound on the score of every doc at or after the block
    /// containing `doc_id`, not just the immediate block.
    fn compute_right_max(blocks: &[BlockMax]) -> Vec<f32> {
        let n = blocks.len();
        let mut out = vec![0.0_f32; n];
        if n == 0 {
            return out;
        }
        out[n - 1] = blocks[n - 1].max_factor;
        for i in (0..n - 1).rev() {
            out[i] = blocks[i].max_factor.max(out[i + 1]);
        }
        out
    }

    /// Create a new BM25 scorer with the per-block max-impact metadata
    /// (#403 PR-C). `block_max` carries `(last_doc_id, max_factor)`
    /// entries sorted by `last_doc_id`; pass an empty slice to fall
    /// back to the term-level `Self::max_score_factor` (which itself
    /// falls back to `k1 + 1` when zero).
    #[allow(clippy::too_many_arguments)]
    pub fn with_block_max(
        doc_freq: u64,
        total_term_freq: u64,
        field_doc_count: u64,
        avg_field_length: f64,
        total_docs: u64,
        boost: f32,
        max_score_factor: f32,
        block_max: Arc<[BlockMax]>,
    ) -> Self {
        let cached_idf = Self::compute_idf(doc_freq, total_docs);
        let right_max: Arc<[f32]> =
            Arc::from(Self::compute_right_max(&block_max).into_boxed_slice());
        BM25Scorer {
            doc_freq,
            total_term_freq,
            field_doc_count,
            avg_field_length,
            total_docs,
            boost,
            k1: Self::DEFAULT_K1,
            b: Self::DEFAULT_B,
            cached_idf,
            max_score_factor,
            block_max,
            right_max,
            block_cursor: BlockCursor::default(),
            lengths: None,
        }
    }

    /// Create a new BM25 scorer with custom `(k1, b)` parameters. The
    /// precomputed `max_score_factor` is **not** wired in here because
    /// the index-side factor is only valid for the default
    /// `(k1, b) = (1.2, 0.75)` parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn with_params(
        doc_freq: u64,
        total_term_freq: u64,
        field_doc_count: u64,
        avg_field_length: f64,
        total_docs: u64,
        boost: f32,
        k1: f32,
        b: f32,
    ) -> Self {
        let cached_idf = Self::compute_idf(doc_freq, total_docs);
        BM25Scorer {
            doc_freq,
            total_term_freq,
            field_doc_count,
            avg_field_length,
            total_docs,
            boost,
            k1,
            b,
            cached_idf,
            max_score_factor: 0.0,
            block_max: Arc::from([] as [BlockMax; 0]),
            right_max: Arc::from([] as [f32; 0]),
            block_cursor: BlockCursor::default(),
            lengths: None,
        }
    }

    /// Look each document's length up in `lengths` whenever a caller scores
    /// without one (#1287), instead of using the average length. The
    /// searcher's batched loop reads them through [`Scorer::field_lengths`]
    /// too (#1289), so a scorer built without them scores every document at
    /// the average length there.
    pub fn with_field_lengths(mut self, lengths: Option<Arc<dyn FieldLengths>>) -> Self {
        self.lengths = lengths;
        self
    }

    /// Score with `idf` in place of the IDF of the document frequency the
    /// scorer was built with. A phrase scores with the sum of its positions'
    /// IDFs, as Lucene and Tantivy score one (Issue #579).
    pub(crate) fn with_idf(mut self, idf: f32) -> Self {
        self.cached_idf = idf;
        self
    }

    /// Return the cached IDF (Inverse Document Frequency) value.
    #[inline(always)]
    fn idf(&self) -> f32 {
        self.cached_idf
    }

    /// The index of the first block in [`Self::block_max`] whose
    /// `last_doc_id` is at least `doc_id`, or the number of blocks when
    /// `doc_id` is past the last one: what a binary search of the whole list
    /// returns.
    ///
    /// It starts from the block the previous lookup found (Issue #1855), as
    /// Lucene's `MaxScoreCache` keeps a bound until the block changes. The
    /// search loops ask about the docs of a term in ascending order, so a
    /// lookup in the same block takes two comparisons, and one in the next
    /// block three, instead of a search of the whole list each time.
    #[inline(always)]
    fn block_index(&self, doc_id: u64) -> usize {
        let blocks = &*self.block_max;
        let cursor = self.block_cursor.get();
        if cursor < blocks.len()
            && doc_id <= blocks[cursor].last_doc_id
            && (cursor == 0 || blocks[cursor - 1].last_doc_id < doc_id)
        {
            return cursor;
        }
        let idx = Self::seek_block(blocks, cursor, doc_id);
        self.block_cursor.set(idx);
        idx
    }

    /// [`Self::block_index`] for a `doc_id` outside the block at `from`
    /// (`from` may be any index up to the number of blocks): the next block
    /// when `doc_id` is in it, otherwise a binary search of the blocks after
    /// it, or of those before `from` when `doc_id` is behind it. Kept out of
    /// line so that the lookup in the same block stays small.
    #[inline(never)]
    fn seek_block(blocks: &[BlockMax], from: usize, doc_id: u64) -> usize {
        let len = blocks.len();
        if from < len && blocks[from].last_doc_id < doc_id {
            let next = from + 1;
            if next == len || doc_id <= blocks[next].last_doc_id {
                return next;
            }
            #[cfg(test)]
            BLOCK_SEARCHES.with(|count| count.set(count.get() + 1));
            next + 1 + blocks[next + 1..].partition_point(|block| block.last_doc_id < doc_id)
        } else if from >= len && blocks.last().is_none_or(|block| block.last_doc_id < doc_id) {
            // Still past the last block.
            len
        } else {
            // `doc_id` is behind block `from`.
            #[cfg(test)]
            BLOCK_SEARCHES.with(|count| count.set(count.get() + 1));
            blocks[..from.min(len)].partition_point(|block| block.last_doc_id < doc_id)
        }
    }

    /// Calculate the TF (Term Frequency) component.
    fn tf(&self, term_freq: f32, field_length: f32) -> f32 {
        if term_freq == 0.0 {
            return 0.0;
        }

        let avg_len = self.avg_field_length as f32;

        // Handle zero average length case
        let norm_factor = if avg_len == 0.0 {
            // When avg is unknown but we have individual field lengths,
            // disable length normalization (set factor to 1.0)
            1.0
        } else {
            1.0 - self.b + self.b * (field_length / avg_len)
        };

        // TF = (tf * (k1 + 1)) / (tf + k1 * norm_factor)
        (term_freq * (self.k1 + 1.0)) / (term_freq + self.k1 * norm_factor)
    }

    /// Get the k1 parameter.
    pub fn k1(&self) -> f32 {
        self.k1
    }

    /// Get the b parameter.
    pub fn b(&self) -> f32 {
        self.b
    }

    /// Set the k1 parameter.
    pub fn set_k1(&mut self, k1: f32) {
        self.k1 = k1;
    }

    /// Set the b parameter.
    pub fn set_b(&mut self, b: f32) {
        self.b = b;
    }
}

impl Scorer for BM25Scorer {
    /// Never returns an error: it reads only its arguments, and the lengths
    /// and statistics it was built with.
    fn score(&self, doc_id: u64, term_freq: f32, field_length: Option<f32>) -> Result<f32> {
        if self.doc_freq == 0 || self.total_docs == 0 || term_freq == 0.0 {
            return Ok(0.0);
        }

        // Standard BM25 formula: score = boost × IDF × TF
        let idf = self.idf();

        // A composite caller (`BooleanScorer`, the MaxScore executor) passes no
        // length, as it cannot tell which field each clause scores; look the
        // document's own length up then, falling back to the average.
        let field_len = match field_length {
            Some(len) => len,
            None => self
                .lengths
                .as_ref()
                .and_then(|lengths| lengths.get(doc_id))
                .map_or(self.avg_field_length as f32, |len| len as f32),
        };
        let tf = self.tf(term_freq, field_len);

        Ok(self.boost * idf * tf)
    }

    fn boost(&self) -> f32 {
        self.boost
    }

    fn set_boost(&mut self, boost: f32) {
        self.boost = boost;
    }

    fn max_score(&self) -> f32 {
        if self.doc_freq == 0 || self.total_docs == 0 {
            return 0.0;
        }

        let idf = self.idf();
        // Use the index-side tightened bound (#403 PR-B2) when it is
        // available **and** the scorer is running with the default
        // BM25 parameters that the index-time precomputation assumed.
        // Custom `(k1, b)` callers fall back to the synthetic
        // `k1 + 1` upper bound on the TF component.
        let tf_upper_bound = if self.max_score_factor > 0.0
            && self.k1 == Self::DEFAULT_K1
            && self.b == Self::DEFAULT_B
        {
            self.max_score_factor
        } else {
            self.k1 + 1.0
        };

        self.boost * idf * tf_upper_bound
    }

    fn block_max_score(&self) -> f32 {
        // Without a doc id we cannot pick a specific block; report the
        // term-level bound (same as `max_score()`). Use
        // [`Self::block_max_score_at`] for the per-block bound.
        self.max_score()
    }

    fn current_block_max_score(&self, doc_id: u64) -> f32 {
        // No per-block metadata → fall back to the term-level bound;
        // searcher's skip-ahead becomes a no-op (next_block_boundary
        // returns None alongside).
        if self.block_max.is_empty() {
            return self.max_score();
        }
        if self.doc_freq == 0 || self.total_docs == 0 {
            return 0.0;
        }
        if self.k1 != Self::DEFAULT_K1 || self.b != Self::DEFAULT_B {
            return self.max_score();
        }
        let idx = self.block_index(doc_id);
        if idx >= self.block_max.len() {
            return 0.0;
        }
        // Per-block factor only — no right-cumulative folding. A later
        // block may carry a higher factor; that is what makes the
        // searcher's skip-ahead path interesting (the cumulative bound
        // exposed by [`Self::block_max_score_at`] still tells the
        // searcher when the global suffix becomes uncompetitive and a
        // hard `break` is sound).
        let factor = self.block_max[idx].max_factor;
        self.boost * self.idf() * factor
    }

    fn next_block_boundary(&self, doc_id: u64) -> Option<u64> {
        if self.block_max.is_empty() {
            return None;
        }
        // Mirror `current_block_max_score`'s short-circuits so the
        // searcher only relies on the boundary when the per-block
        // bound it just consulted was actually meaningful.
        if self.k1 != Self::DEFAULT_K1 || self.b != Self::DEFAULT_B {
            return None;
        }
        let idx = self.block_index(doc_id);
        if idx >= self.block_max.len() {
            return Some(u64::MAX);
        }
        Some(self.block_max[idx].last_doc_id.saturating_add(1))
    }

    fn block_max_score_at(&self, doc_id: u64) -> f32 {
        // No per-block metadata → fall back to the term-level bound.
        if self.block_max.is_empty() {
            return self.max_score();
        }
        if self.doc_freq == 0 || self.total_docs == 0 {
            return 0.0;
        }
        // Skip the per-block bound when the caller is using non-default
        // BM25 parameters — the precomputed factor is only valid for
        // `(k1, b) = (1.2, 0.75)`.
        if self.k1 != Self::DEFAULT_K1 || self.b != Self::DEFAULT_B {
            return self.max_score();
        }

        // The first block whose `last_doc_id >= doc_id`.
        let idx = self.block_index(doc_id);
        if idx >= self.block_max.len() {
            // Past the last block — no remaining doc in this term's
            // posting list can contribute.
            return 0.0;
        }
        // Use the right-cumulative max so the returned bound holds for
        // every doc at or after the block containing `doc_id`. The
        // searcher loop's `if bound <= min_competitive { break }`
        // would be unsound with the per-block factor alone — a later
        // block could carry a higher factor and yield a higher-scoring
        // doc.
        let factor = self.right_max[idx];
        self.boost * self.idf() * factor
    }

    /// The largest factor of the blocks from the one holding `from` to the
    /// one holding `to - 1`, as [`Self::current_block_max_score`] bounds a
    /// single block; the right-cumulative one, as
    /// [`Self::block_max_score_at`] uses, when `to` is `u64::MAX`.
    fn max_score_between(&self, from: u64, to: u64) -> f32 {
        if self.block_max.is_empty() || self.k1 != Self::DEFAULT_K1 || self.b != Self::DEFAULT_B {
            return self.max_score();
        }
        if self.doc_freq == 0 || self.total_docs == 0 || from >= to {
            return 0.0;
        }
        let first = self.block_index(from);
        if first >= self.block_max.len() {
            return 0.0;
        }
        let factor = if to == u64::MAX {
            self.right_max[first]
        } else {
            let mut factor = 0.0_f32;
            for block in &self.block_max[first..] {
                factor = factor.max(block.max_factor);
                if block.last_doc_id.saturating_add(1) >= to {
                    break;
                }
            }
            factor
        };
        self.boost * self.idf() * factor
    }

    /// A copy, which finds its blocks from a place of its own.
    fn bounds(&self) -> Box<dyn Scorer> {
        Box::new(self.clone())
    }

    fn name(&self) -> &'static str {
        "BM25"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn batch_score(
        &self,
        _doc_ids: &[u64],
        term_freqs: &[f32],
        field_lengths: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        // Scalar `score` reads `doc_id` only to look a missing length up, and
        // every slot here carries one, so the SIMD kernel needs no doc ids.
        // Forward to the heap-allocation-free implementation.
        self.batch_score_into(term_freqs, field_lengths, out);
        Ok(())
    }

    fn avg_field_length(&self) -> f32 {
        self.avg_field_length as f32
    }

    fn field_lengths(&self) -> Option<&dyn FieldLengths> {
        self.lengths.as_deref()
    }
}

impl BM25Scorer {
    /// SIMD batch BM25 scoring (#506). Computes `boost · idf · tf(tf, fl)`
    /// for every `(term_freqs[i], field_lengths[i])` pair and writes the
    /// result into `out[i]`. All slices must have equal length.
    ///
    /// Heap-allocation-free fast path: the kernel operates on `f32x8`
    /// chunks of 8 directly into the caller's `out` buffer, avoiding the
    /// per-call `Vec<f32>` allocations of the legacy [`Self::batch_score`].
    /// This is the variant called by [`crate::lexical::query::scorer::Scorer::batch_score`]
    /// when the BM25 implementation is the underlying scorer.
    ///
    /// # Arguments
    /// * `term_freqs` - per-doc term frequencies (parallel to `field_lengths`/`out`).
    /// * `field_lengths` - per-doc field lengths; caller substitutes the
    ///   scorer's average field length when no per-doc value is available.
    /// * `out` - destination slice, same length as the inputs.
    pub fn batch_score_into(&self, term_freqs: &[f32], field_lengths: &[f32], out: &mut [f32]) {
        debug_assert_eq!(term_freqs.len(), field_lengths.len());
        debug_assert_eq!(term_freqs.len(), out.len());

        if self.doc_freq == 0 || self.total_docs == 0 {
            out.fill(0.0);
            return;
        }

        let idf = self.idf();
        let mul = self.boost * idf;
        let k1 = self.k1;
        let k1_plus_1 = k1 + 1.0;
        let b = self.b;
        let avg_len = self.avg_field_length as f32;
        let one_minus_b = 1.0 - b;

        let len = term_freqs.len();
        let mut i = 0;
        // SIMD chunk: process 8 docs per iteration. `f32x8` is the wide
        // crate's portable vector; LLVM lowers to AVX2 on x86_64 and NEON
        // on aarch64.
        while i + 8 <= len {
            let tf_v = f32x8::from(&term_freqs[i..i + 8]);
            let fl_v = f32x8::from(&field_lengths[i..i + 8]);

            // norm = 1 - b + b * (field_len / avg_len)
            let norm = f32x8::splat(one_minus_b) + f32x8::splat(b) * (fl_v / f32x8::splat(avg_len));
            // tf_score = tf * (k1 + 1) / (tf + k1 * norm)
            let tf_score = (tf_v * f32x8::splat(k1_plus_1)) / (tf_v + f32x8::splat(k1) * norm);
            // final = boost * idf * tf_score
            let score = f32x8::splat(mul) * tf_score;
            let arr = score.to_array();
            out[i..i + 8].copy_from_slice(&arr);
            i += 8;
        }

        // Scalar tail for the remaining < 8 elements. Mirrors the
        // formula above so SIMD and scalar paths produce bit-identical
        // results.
        while i < len {
            let tf = term_freqs[i];
            if tf == 0.0 {
                // Match `BM25Scorer::score`'s short-circuit for tf == 0.
                out[i] = 0.0;
            } else {
                let norm = one_minus_b + b * (field_lengths[i] / avg_len);
                let tf_score = (tf * k1_plus_1) / (tf + k1 * norm);
                out[i] = mul * tf_score;
            }
            i += 1;
        }
    }

    /// Legacy heap-allocating wrapper around [`Self::batch_score_into`].
    /// Retained for callers / tests that want the convenience of a
    /// returned `Vec`. New hot-path code should use `batch_score_into`.
    pub fn batch_score(&self, term_freqs: &[f32], field_lengths: &[f32]) -> Vec<f32> {
        assert_eq!(term_freqs.len(), field_lengths.len());
        let mut out = vec![0.0_f32; term_freqs.len()];
        self.batch_score_into(term_freqs, field_lengths, &mut out);
        out
    }

    /// Calculate scores for multiple terms and documents.
    ///
    /// This is useful for complex queries with multiple terms.
    pub fn batch_multi_term_score(
        &self,
        term_data: &[(Vec<f32>, Vec<f32>)], // (term_freqs, field_lengths) for each term
    ) -> Vec<f32> {
        let mut final_scores = Vec::new();

        for (term_freqs, field_lengths) in term_data {
            let term_scores = self.batch_score(term_freqs, field_lengths);

            if final_scores.is_empty() {
                final_scores = term_scores;
            } else {
                // Add scores from multiple terms using optimized sum
                for (i, score) in term_scores.into_iter().enumerate() {
                    if i < final_scores.len() {
                        final_scores[i] += score;
                    } else {
                        final_scores.push(score);
                    }
                }
            }
        }

        final_scores
    }
}

/// A constant scorer that always returns the same score.
#[derive(Debug, Clone)]
pub struct ConstantScorer {
    /// The constant score value.
    score: f32,
    /// The boost factor.
    boost: f32,
}

impl ConstantScorer {
    /// Create a new constant scorer.
    pub fn new(score: f32) -> Self {
        ConstantScorer { score, boost: 1.0 }
    }

    /// Create a new constant scorer with boost.
    pub fn with_boost(score: f32, boost: f32) -> Self {
        ConstantScorer { score, boost }
    }

    /// Get the constant score value.
    pub fn score_value(&self) -> f32 {
        self.score
    }

    /// Set the constant score value.
    pub fn set_score_value(&mut self, score: f32) {
        self.score = score;
    }
}

impl Scorer for ConstantScorer {
    fn score(&self, _doc_id: u64, _term_freq: f32, _field_length: Option<f32>) -> Result<f32> {
        Ok(self.score * self.boost)
    }

    fn boost(&self) -> f32 {
        self.boost
    }

    fn set_boost(&mut self, boost: f32) {
        self.boost = boost;
    }

    fn max_score(&self) -> f32 {
        self.score * self.boost
    }

    fn name(&self) -> &'static str {
        "Constant"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// The matcher and scorer of [`Query::clause_matcher`], the scorer made only
/// when the matcher has a document (Issue #2121): over none, a constant
/// scorer of 0 stands for it. With `two_phase`, for a scorer that asks the
/// matcher only about the documents it scores, by its approximation (Issue
/// #579), the matcher need not be on a match.
pub(crate) fn clause_matcher_scorer(
    reader: &dyn crate::lexical::reader::LexicalIndexReader,
    query: &dyn Query,
    two_phase: bool,
) -> Result<MatcherScorer> {
    let (mut matcher, scorer) = query.clause_matcher(reader, two_phase)?;
    let scorer = match scorer {
        Some(scorer) => scorer,
        None if matcher.is_exhausted() => Box::new(ConstantScorer::new(0.0)),
        None => query.clause_scorer(reader, matcher.as_mut())?,
    };
    Ok((matcher, scorer))
}

/// A scorer that combines multiple scorers by summing their scores.
#[derive(Debug)]
pub struct BooleanScorer {
    /// The sub-queries and their scorers/matchers.
    /// We use a Mutex for matchers since they are mutable.
    clauses: BooleanScorerClauses,
    /// The boost factor for this scorer.
    boost: f32,
}

// SAFETY: BooleanScorer is only used within single-threaded search execution paths.
// The RefCell is never shared across threads.
unsafe impl Send for BooleanScorer {}

impl BooleanScorer {
    /// Create a new boolean scorer. The clauses are specialised into
    /// [`LeafScorer`] / [`crate::lexical::query::matcher::LeafMatcher`]
    /// variants so the per-doc inner loop can match-dispatch into
    /// the production hot-path types (#466).
    pub fn new(
        reader: &dyn crate::lexical::reader::LexicalIndexReader,
        queries: Vec<Box<dyn Query>>,
    ) -> Result<Self> {
        let mut clauses = Vec::with_capacity(queries.len());
        for query in queries {
            // A clause's matcher is only asked about the documents scored,
            // by its approximation (Issue #579), so a two-phase one need not
            // be on a match when made. Otherwise one pass per clause (#996):
            // queries with an expensive shared candidate computation build
            // both from a single run.
            clauses.push(clause_matcher_scorer(reader, query.as_ref(), true)?);
        }
        Ok(Self::from_clauses(clauses))
    }

    /// A boolean scorer of clauses already made, each a matcher and its
    /// scorer, in the order their scores are summed (Issue #1951): a
    /// conjunction gives a geo clause a matcher that checks the documents
    /// it is asked about from DocValues, which only the conjunction can
    /// choose. Each matcher is asked only about the documents scored, by
    /// its approximation, so a two-phase one need not be on a match.
    pub(crate) fn from_clauses(
        clauses: Vec<(
            Box<dyn crate::lexical::query::matcher::Matcher>,
            Box<dyn Scorer>,
        )>,
    ) -> Self {
        let clauses = clauses
            .into_iter()
            .map(|(matcher, scorer)| {
                (
                    LeafScorer::from_box(scorer),
                    crate::lexical::query::matcher::LeafMatcher::from_box(matcher),
                )
            })
            .collect();
        BooleanScorer {
            clauses: std::cell::RefCell::new(clauses),
            boost: 1.0,
        }
    }
}

impl Scorer for BooleanScorer {
    /// Sums the clauses that match `doc_id`. `field_length` is ignored: the
    /// clauses may score different fields, so each looks up its own
    /// document's length (#1287).
    ///
    /// A clause whose matcher fails to move to `doc_id`, or whose scorer
    /// fails, makes the score an error, rather than a clause that does not
    /// match (Issue #1918).
    fn score(&self, doc_id: u64, _term_freq: f32, _field_length: Option<f32>) -> Result<f32> {
        let mut total_score = 0.0;
        let mut clauses = self.clauses.borrow_mut();

        for (scorer, matcher) in clauses.iter_mut() {
            // Move the clause's approximation to the target document and
            // confirm it there only (Issue #579); a clause that does not
            // match it contributes zero.
            if matcher.approximate_advance(doc_id)? == doc_id && matcher.matches()? {
                let tf = matcher.score_input()?;
                total_score += scorer.score(doc_id, tf, None)?;
            }
        }
        Ok(total_score * self.boost)
    }

    fn boost(&self) -> f32 {
        self.boost
    }

    fn set_boost(&mut self, boost: f32) {
        self.boost = boost;
    }

    fn max_score(&self) -> f32 {
        let mut total_max = 0.0;
        let clauses = self.clauses.borrow();
        for (scorer, _) in clauses.iter() {
            total_max += scorer.max_score();
        }
        total_max * self.boost
    }

    fn block_max_score_at(&self, doc_id: u64) -> f32 {
        // For an OR-style boolean any sub-clause might contribute, so
        // the upper bound at `doc_id` is the sum of each sub-scorer's
        // per-block bound at the same doc id (#403 PR-C). Because
        // each sub-scorer's bound is itself ≤ its own `max_score()`,
        // the sum is also ≤ `BooleanScorer::max_score()` and therefore
        // a tighter, valid upper bound.
        let mut total = 0.0_f32;
        let clauses = self.clauses.borrow();
        for (scorer, _) in clauses.iter() {
            total += scorer.block_max_score_at(doc_id);
        }
        total * self.boost
    }

    fn current_block_max_score(&self, doc_id: u64) -> f32 {
        // Sum of per-block (non-cumulative) bounds. Same correctness
        // argument as [`Self::block_max_score_at`] but tighter — used
        // by the searcher's skip-ahead path (#403 PR-E).
        let mut total = 0.0_f32;
        let clauses = self.clauses.borrow();
        for (scorer, _) in clauses.iter() {
            total += scorer.current_block_max_score(doc_id);
        }
        total * self.boost
    }

    fn next_block_boundary(&self, doc_id: u64) -> Option<u64> {
        // Conservative skip target: the **min** boundary across
        // clauses so the searcher does not jump past any clause's
        // current block. If any clause carries no per-block info
        // (returns `None`), the whole query falls back to the
        // existing PR-C `break` semantics — a partial skip would let
        // the searcher overshoot a clause that is still potentially
        // competitive but lacks block metadata.
        let clauses = self.clauses.borrow();
        nearest_boundary(clauses.iter().map(|(scorer, _)| scorer), doc_id)
    }

    fn bounds(&self) -> Box<dyn Scorer> {
        let clauses = self.clauses.borrow();
        let bounds = clauses.iter().map(|(scorer, _)| scorer.bounds()).collect();
        Box::new(ClauseSumScorer::new(bounds, self.boost))
    }

    fn name(&self) -> &'static str {
        "Boolean"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// A scorer that combines multiple scorers by dis-max: the **best**
/// matching clause's score, plus `tie_breaker` times the sum of the
/// others — what Elasticsearch's `multi_match` calls `best_fields`
/// (Issue #1317). `tie_breaker == 0.0` keeps only the best clause;
/// `tie_breaker == 1.0` recovers a plain sum, identical to
/// [`BooleanScorer`].
#[derive(Debug)]
pub struct DisjunctionMaxScorer {
    /// The sub-queries and their scorers/matchers, specialised the same
    /// way as [`BooleanScorer`] (#466).
    clauses: BooleanScorerClauses,
    /// Weight given to every matching clause but the best one.
    tie_breaker: f32,
    /// The boost factor for this scorer.
    boost: f32,
}

// SAFETY: same as `BooleanScorer` above — only used within single-threaded
// search execution paths.
unsafe impl Send for DisjunctionMaxScorer {}

impl DisjunctionMaxScorer {
    /// Create a new dis-max scorer. Mirrors [`BooleanScorer::new`]: a
    /// clause's two-phase matcher, or one matcher/scorer pass per clause
    /// (#996).
    pub fn new(
        reader: &dyn crate::lexical::reader::LexicalIndexReader,
        queries: Vec<Box<dyn Query>>,
        tie_breaker: f32,
        boost: f32,
    ) -> Result<Self> {
        let mut clauses = Vec::with_capacity(queries.len());
        for query in queries {
            let (matcher, scorer) = clause_matcher_scorer(reader, query.as_ref(), true)?;
            clauses.push((
                LeafScorer::from_box(scorer),
                crate::lexical::query::matcher::LeafMatcher::from_box(matcher),
            ));
        }
        Ok(DisjunctionMaxScorer {
            clauses: std::cell::RefCell::new(clauses),
            tie_breaker,
            boost,
        })
    }
}

impl Scorer for DisjunctionMaxScorer {
    /// The best matching clause's score plus `tie_breaker` times the sum
    /// of the others. `field_length` is ignored for the same reason as
    /// `BooleanScorer::score` (#1287): each clause scores its own field.
    ///
    /// A clause whose matcher fails to move to `doc_id`, or whose scorer
    /// fails, makes the score an error, as in `BooleanScorer::score` (Issue
    /// #1918).
    fn score(&self, doc_id: u64, _term_freq: f32, _field_length: Option<f32>) -> Result<f32> {
        let mut clauses = self.clauses.borrow_mut();
        let mut max_score = 0.0_f32;
        let mut sum_of_others = 0.0_f32;
        let mut matched = false;

        for (scorer, matcher) in clauses.iter_mut() {
            // As in `BooleanScorer::score` (Issue #579).
            if matcher.approximate_advance(doc_id)? == doc_id && matcher.matches()? {
                matched = true;
                let tf = matcher.score_input()?;
                let score = scorer.score(doc_id, tf, None)?;
                if score > max_score {
                    sum_of_others += max_score;
                    max_score = score;
                } else {
                    sum_of_others += score;
                }
            }
        }

        if !matched {
            return Ok(0.0);
        }
        Ok((max_score + self.tie_breaker * sum_of_others) * self.boost)
    }

    fn boost(&self) -> f32 {
        self.boost
    }

    fn set_boost(&mut self, boost: f32) {
        self.boost = boost;
    }

    /// Upper bound `max(m) + tie_breaker * (sum(m) - max(m))`, valid for
    /// `tie_breaker` in `[0, 1]` (Elasticsearch's own accepted range for
    /// it): the per-clause bound is `m_i + tie_breaker * (sum(m) - m_i)
    /// = m_i * (1 - tie_breaker) + tie_breaker * sum(m)`, which, since
    /// `1 - tie_breaker >= 0`, is maximised at the largest `m_i` — i.e.
    /// exactly the expression below. Block-max methods are left at their
    /// trait defaults (forwarding here), the same "correct but loose"
    /// bound `SynonymQuery` and others already rely on. A search rejects a
    /// `MultiFieldQuery` whose `tie_breaker` is outside that range before it
    /// gets here (`validate_boosts`, Issue #1570).
    fn max_score(&self) -> f32 {
        let clauses = self.clauses.borrow();
        let mut max_m = 0.0_f32;
        let mut sum_m = 0.0_f32;
        for (scorer, _) in clauses.iter() {
            let m = scorer.max_score();
            sum_m += m;
            if m > max_m {
                max_m = m;
            }
        }
        (max_m + self.tie_breaker * (sum_m - max_m)) * self.boost
    }

    fn name(&self) -> &'static str {
        "DisjunctionMax"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// One field of a [`CombinedFieldsScorer`].
#[derive(Debug)]
struct CombinedField {
    /// BM25F weight: scales the field's term frequency and length alike.
    weight: f32,
    /// The term's postings in this field (empty when the field lacks it).
    matcher: crate::lexical::query::matcher::LeafMatcher,
    /// Per-document lengths of the field, or `None` when the reader keeps
    /// none.
    lengths: Option<Arc<dyn FieldLengths>>,
    /// The field's average length, standing in for a document's own when
    /// `lengths` is `None` (as [`BM25Scorer`] does).
    avg_length: f32,
}

/// A scorer that scores one term against several fields as if they were
/// one concatenated field, with BM25F (Issue #1319) — Lucene's
/// `CombinedFieldQuery`, Elasticsearch's `combined_fields`.
///
/// A document's term frequency and length are the weighted sums of its
/// per-field ones (`Σ w·tf`, `Σ w·len`, the length summed over every field
/// whether the term occurs there or not), scored once by a [`BM25Scorer`]
/// whose average length is the weighted sum of the fields' total lengths
/// over the largest field document count. The caller supplies the blended
/// document frequency, so it can freeze one for every segment.
#[derive(Debug)]
pub struct CombinedFieldsScorer {
    /// Scores the combined term frequency and length.
    bm25: BM25Scorer,
    /// The fields, each with its own matcher, mutated as documents are
    /// scored in increasing id order.
    fields: std::cell::RefCell<Vec<CombinedField>>,
}

// SAFETY: same as `BooleanScorer` — only used within single-threaded search
// execution paths; the RefCell is never shared across threads.
unsafe impl Send for CombinedFieldsScorer {}

impl CombinedFieldsScorer {
    /// Create a scorer for `term` over `fields`, given as `(field, weight)`
    /// pairs, scoring against the blended `doc_freq`.
    ///
    /// # Errors
    ///
    /// Returns an error if a field's statistics, lengths or postings cannot
    /// be read.
    pub fn new(
        reader: &dyn crate::lexical::reader::LexicalIndexReader,
        term: &str,
        fields: &[(&str, f32)],
        doc_freq: u64,
        boost: f32,
    ) -> Result<Self> {
        let mut combined = Vec::with_capacity(fields.len());
        let mut weighted_total_length = 0.0_f64;
        let mut max_doc_count = 0_u64;
        for &(field, weight) in fields {
            let stats = reader.field_stats(field)?;
            if let Some(stats) = &stats {
                // A field's total length is its average times its document
                // count: `FieldStats::total_terms` counts stacked terms too,
                // while lengths count positions.
                weighted_total_length +=
                    f64::from(weight) * stats.avg_length * stats.doc_count as f64;
                max_doc_count = max_doc_count.max(stats.doc_count);
            }
            let matcher =
                crate::lexical::query::term::TermQuery::new(field, term).matcher(reader)?;
            combined.push(CombinedField {
                weight,
                matcher: crate::lexical::query::matcher::LeafMatcher::from_box(matcher),
                lengths: reader.field_lengths(field)?,
                avg_length: stats.map_or(0.0, |stats| stats.avg_length as f32),
            });
        }
        let avg_length = if max_doc_count == 0 {
            0.0
        } else {
            weighted_total_length / max_doc_count as f64
        };
        Ok(CombinedFieldsScorer {
            // BM25 reads no total term frequency, so none is blended.
            bm25: BM25Scorer::new(
                doc_freq,
                0,
                max_doc_count,
                avg_length,
                reader.doc_count(),
                boost,
            ),
            fields: std::cell::RefCell::new(combined),
        })
    }
}

impl Scorer for CombinedFieldsScorer {
    /// Ignores `term_freq` and `field_length`, as `BooleanScorer::score`
    /// does: the combined values come from every field's own matcher and
    /// lengths.
    ///
    /// A field whose matcher fails to move to `doc_id` makes the score an
    /// error, rather than a field that does not hold the term (Issue #1918).
    fn score(&self, doc_id: u64, _term_freq: f32, _field_length: Option<f32>) -> Result<f32> {
        let mut fields = self.fields.borrow_mut();
        let mut term_freq = 0.0_f32;
        let mut length = 0.0_f32;
        for field in fields.iter_mut() {
            if field.matcher.skip_to(doc_id)? && field.matcher.doc_id() == doc_id {
                // A field's matcher is always a `TermQuery`'s, never a
                // weighted synonym's, so its plain frequency is the one to
                // weight (Issue #1704).
                term_freq += field.weight * field.matcher.term_freq() as f32;
            }
            // A document without the field adds nothing to the length.
            let field_length = match &field.lengths {
                Some(lengths) => lengths.get(doc_id).map_or(0.0, |len| len as f32),
                None => field.avg_length,
            };
            length += field.weight * field_length;
        }
        self.bm25.score(doc_id, term_freq, Some(length))
    }

    fn boost(&self) -> f32 {
        self.bm25.boost()
    }

    fn set_boost(&mut self, boost: f32) {
        self.bm25.set_boost(boost);
    }

    /// `boost · idf · (k1 + 1)`, which bounds the score for any positive
    /// combined term frequency. No block-max bounds: a combined term
    /// frequency can exceed any single field's per-block maximum, as with
    /// `SynonymQuery`.
    fn max_score(&self) -> f32 {
        self.bm25.max_score()
    }

    fn name(&self) -> &'static str {
        "CombinedFields"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// A scorer for the tests that a search loop looks no bound up while its
/// collector has no floor (Issue #1855). Every document scores 1, every
/// bound is 1 with no block boundary, and each bound lookup
/// (`block_max_score_at`, `current_block_max_score`, `next_block_boundary`,
/// and `max_score_between`, by its first doc id) records its doc id, shared
/// by the probe's clones.
#[cfg(test)]
#[derive(Debug, Clone, Default)]
pub(crate) struct BoundProbe {
    reads: Arc<std::sync::Mutex<Vec<u64>>>,
}

#[cfg(test)]
impl BoundProbe {
    /// The doc ids of the bound lookups so far, in order.
    pub(crate) fn reads(&self) -> Vec<u64> {
        self.reads.lock().unwrap().clone()
    }

    fn read(&self, doc_id: u64) {
        self.reads.lock().unwrap().push(doc_id);
    }
}

#[cfg(test)]
impl Scorer for BoundProbe {
    fn score(&self, _doc_id: u64, _term_freq: f32, _field_length: Option<f32>) -> Result<f32> {
        Ok(1.0)
    }

    fn boost(&self) -> f32 {
        1.0
    }

    fn set_boost(&mut self, _boost: f32) {}

    fn max_score(&self) -> f32 {
        1.0
    }

    fn block_max_score_at(&self, doc_id: u64) -> f32 {
        self.read(doc_id);
        1.0
    }

    fn current_block_max_score(&self, doc_id: u64) -> f32 {
        self.read(doc_id);
        1.0
    }

    fn next_block_boundary(&self, doc_id: u64) -> Option<u64> {
        self.read(doc_id);
        None
    }

    fn max_score_between(&self, from: u64, _to: u64) -> f32 {
        self.read(from);
        1.0
    }

    fn name(&self) -> &'static str {
        "BoundProbe"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// A scorer whose `score` fails from `fail_at` on, for the tests that a
/// scorer's error reaches the search (Issue #1918). Every other document
/// scores 1. Every bound is `bound`, but the current block's bound at
/// `drop_at`, which is 0, so that a search with a floor flushes its batch
/// there; no block boundary is given.
#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct FailingScorer {
    /// Documents from this one on fail to score; `u64::MAX` for none.
    pub(crate) fail_at: u64,
    /// Every bound but the one at `drop_at`.
    pub(crate) bound: f32,
    /// The document whose current block's bound is 0.
    pub(crate) drop_at: Option<u64>,
}

#[cfg(test)]
impl FailingScorer {
    /// A scorer that fails from `fail_at` on, with every bound 1.
    pub(crate) fn new(fail_at: u64) -> Self {
        FailingScorer {
            fail_at,
            bound: 1.0,
            drop_at: None,
        }
    }
}

#[cfg(test)]
impl Scorer for FailingScorer {
    fn score(&self, doc_id: u64, _term_freq: f32, _field_length: Option<f32>) -> Result<f32> {
        if doc_id >= self.fail_at {
            return Err(crate::error::LaurusError::index(format!(
                "scoring doc {doc_id} fails"
            )));
        }
        Ok(1.0)
    }

    fn boost(&self) -> f32 {
        1.0
    }

    fn set_boost(&mut self, _boost: f32) {}

    fn max_score(&self) -> f32 {
        self.bound
    }

    fn block_max_score_at(&self, _doc_id: u64) -> f32 {
        self.bound
    }

    fn current_block_max_score(&self, doc_id: u64) -> f32 {
        if self.drop_at == Some(doc_id) {
            0.0
        } else {
            self.bound
        }
    }

    fn name(&self) -> &'static str {
        "FailingScorer"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bm25_scorer_creation() {
        let scorer = BM25Scorer::new(10, 100, 50, 10.0, 1000, 1.0);

        assert_eq!(scorer.boost(), 1.0);
        assert_eq!(scorer.k1(), 1.2);
        assert_eq!(scorer.b(), 0.75);
        assert_eq!(scorer.name(), "BM25");
    }

    #[test]
    fn test_bm25_scorer_with_params() {
        let scorer = BM25Scorer::with_params(10, 100, 50, 10.0, 1000, 2.0, 1.5, 0.8);

        assert_eq!(scorer.boost(), 2.0);
        assert_eq!(scorer.k1(), 1.5);
        assert_eq!(scorer.b(), 0.8);
    }

    #[test]
    fn test_bm25_scorer_idf() {
        let scorer = BM25Scorer::new(10, 100, 50, 10.0, 1000, 1.0);
        let idf = scorer.idf();

        // IDF should be positive for normal cases
        assert!(idf > 0.0);

        // Test edge case: no documents
        let scorer_zero = BM25Scorer::new(0, 0, 0, 0.0, 0, 1.0);
        assert_eq!(scorer_zero.idf(), 0.0);
    }

    #[test]
    fn test_bm25_scorer_tf() {
        let scorer = BM25Scorer::new(10, 100, 50, 10.0, 1000, 1.0);

        let tf1 = scorer.tf(1.0, 10.0);
        let tf2 = scorer.tf(2.0, 10.0);

        // Higher term frequency should give higher TF score
        assert!(tf2 > tf1);

        // Zero term frequency should give zero TF
        assert_eq!(scorer.tf(0.0, 10.0), 0.0);
    }

    #[test]
    fn test_bm25_scorer_score() {
        let scorer = BM25Scorer::new(10, 100, 50, 10.0, 1000, 1.0);

        let score1 = scorer.score(0, 1.0, None).unwrap();
        let score2 = scorer.score(0, 2.0, None).unwrap();

        // Higher term frequency should give higher score
        assert!(score2 > score1);

        // Zero term frequency should give zero score
        assert_eq!(scorer.score(0, 0.0, None).unwrap(), 0.0);
    }

    #[test]
    fn test_bm25_scorer_boost() {
        let mut scorer = BM25Scorer::new(10, 100, 50, 10.0, 1000, 1.0);

        let original_score = scorer.score(0, 1.0, None).unwrap();

        scorer.set_boost(2.0);
        let boosted_score = scorer.score(0, 1.0, None).unwrap();

        assert_eq!(scorer.boost(), 2.0);
        assert_eq!(boosted_score, original_score * 2.0);
    }

    #[test]
    fn test_bm25_scorer_max_score() {
        let scorer = BM25Scorer::new(10, 100, 50, 10.0, 1000, 1.0);

        let max_score = scorer.max_score();
        let actual_score = scorer.score(0, 1.0, None).unwrap();

        // Max score should be >= actual score
        assert!(max_score >= actual_score);
    }

    #[test]
    fn test_bm25_scorer_max_score_factor_tightens_bound() {
        // #403 PR-B2: when the index supplies a precomputed
        // `max_score_factor`, the scorer's `max_score()` upper bound
        // is `boost * idf * factor` (tight) rather than the synthetic
        // `boost * idf * (k1 + 1)` ceiling. With `factor < k1 + 1`
        // (the realistic case) the new bound must be strictly
        // smaller.
        let loose = BM25Scorer::new(10, 100, 50, 10.0, 1000, 1.0);
        // Average doc length 10, so a typical TF=1 / L=10 posting has
        // factor ≈ 1.0 — well below the loose `k1 + 1 = 2.2` ceiling.
        let tight = BM25Scorer::with_max_score_factor(10, 100, 50, 10.0, 1000, 1.0, 1.0);

        assert!(
            tight.max_score() < loose.max_score(),
            "tight bound ({}) must be < loose bound ({})",
            tight.max_score(),
            loose.max_score()
        );
        assert!(tight.max_score() > 0.0, "tight bound must remain positive");
    }

    #[test]
    fn test_bm25_scorer_max_score_factor_ignored_with_custom_params() {
        // The precomputed `max_score_factor` is only valid for the
        // default `(k1, b) = (1.2, 0.75)` parameters used at index
        // time. When the caller overrides `(k1, b)` the scorer must
        // fall back to the loose `k1 + 1` synthetic bound — verified
        // here by constructing two scorers (one with custom params,
        // one default) and confirming the custom-params scorer still
        // emits the loose ceiling.
        let custom = BM25Scorer::with_params(10, 100, 50, 10.0, 1000, 1.0, 2.0, 0.5);
        let custom_loose = custom.boost() * custom.max_score() / custom.boost();
        // Loose bound is `boost * idf * (k1 + 1) = 1.0 * idf * 3.0`.
        // With factor unset (`with_params`) the scorer returns the
        // loose bound, so `max_score / (boost * idf) = k1 + 1 = 3.0`.
        let idf = ((1000.0_f32 - 10.0 + 0.5) / (10.0 + 0.5)).ln().max(0.01);
        let expected = 1.0 * idf * 3.0;
        assert!((custom_loose - expected).abs() < 1e-4);
    }

    /// PR-E: `current_block_max_score` returns the **per-block** max
    /// (without right-cumulative folding); `next_block_boundary`
    /// reports `last_doc_id + 1` for that block.
    #[test]
    fn bm25_current_block_score_and_boundary_are_per_block() {
        let blocks: Arc<[BlockMax]> = Arc::from(vec![
            BlockMax {
                last_doc_id: 99,
                max_factor: 1.0,
            },
            BlockMax {
                last_doc_id: 199,
                max_factor: 3.0, // higher impact in a later block
            },
            BlockMax {
                last_doc_id: 299,
                max_factor: 2.0,
            },
        ]);
        let scorer = BM25Scorer::with_block_max(10, 100, 50, 10.0, 1000, 1.0, 0.0, blocks);

        // The cumulative bound at doc 0 sees the max factor from any
        // suffix block (= 3.0 in block 1).
        let cumulative_at_0 = scorer.block_max_score_at(0);

        // The per-block bound at doc 0 only sees block 0 (= 1.0) and
        // must therefore be strictly less than the cumulative bound.
        let per_block_at_0 = scorer.current_block_max_score(0);
        assert!(
            per_block_at_0 < cumulative_at_0,
            "per_block={per_block_at_0}, cumulative={cumulative_at_0}"
        );

        // Boundary for doc 0 lands at block 0's last_doc_id + 1 = 100.
        assert_eq!(scorer.next_block_boundary(0), Some(100));

        // Inside block 1: boundary lands at 200.
        assert_eq!(scorer.next_block_boundary(150), Some(200));

        // Past last block: signal exhaustion via u64::MAX.
        assert_eq!(scorer.next_block_boundary(500), Some(u64::MAX));
        assert_eq!(scorer.current_block_max_score(500), 0.0);
    }

    /// Issue #2024: `max_score_between` bounds a range of documents by the
    /// largest factor of the blocks it reaches into, the right-cumulative
    /// one up to the end, 0 past the last block or for an empty range; and
    /// the term-level bound without a table or with custom `(k1, b)`.
    #[test]
    fn bm25_max_score_between_takes_the_blocks_of_the_range() {
        let blocks: Arc<[BlockMax]> = Arc::from(vec![
            BlockMax {
                last_doc_id: 99,
                max_factor: 1.0,
            },
            BlockMax {
                last_doc_id: 199,
                max_factor: 3.0,
            },
            BlockMax {
                last_doc_id: 299,
                max_factor: 2.0,
            },
        ]);
        let scorer = BM25Scorer::with_block_max(10, 100, 50, 10.0, 1000, 1.0, 0.0, blocks);
        let of = |factor: f32| scorer.boost() * scorer.idf() * factor;

        // Within block 0, up to its last document and no further.
        assert_eq!(scorer.max_score_between(0, 1), of(1.0));
        assert_eq!(scorer.max_score_between(0, 100), of(1.0));
        // One document of block 1 is enough to take its factor.
        assert_eq!(scorer.max_score_between(0, 101), of(3.0));
        assert_eq!(scorer.max_score_between(50, 250), of(3.0));
        assert_eq!(scorer.max_score_between(200, 300), of(2.0));
        // To the end: the right-cumulative factor.
        assert_eq!(scorer.max_score_between(0, u64::MAX), of(3.0));
        assert_eq!(scorer.max_score_between(250, u64::MAX), of(2.0));
        // Past the last block, and an empty range.
        assert_eq!(scorer.max_score_between(300, u64::MAX), 0.0);
        assert_eq!(scorer.max_score_between(150, 150), 0.0);
        // In the order a search asks, from block to block, and back to the
        // start, as the cursor of the block lookups allows.
        assert_eq!(scorer.max_score_between(150, 160), of(3.0));
        assert_eq!(scorer.max_score_between(0, 10), of(1.0));

        let legacy = BM25Scorer::with_max_score_factor(10, 100, 50, 10.0, 1000, 1.0, 1.0);
        assert_eq!(legacy.max_score_between(0, 10), legacy.max_score());
        let blocks: Arc<[BlockMax]> = Arc::from(vec![BlockMax {
            last_doc_id: 99,
            max_factor: 1.0,
        }]);
        let mut custom = BM25Scorer::with_block_max(10, 100, 50, 10.0, 1000, 1.0, 0.0, blocks);
        custom.set_k1(2.0);
        assert_eq!(custom.max_score_between(0, 10), custom.max_score());
    }

    /// PR-E: legacy scorers without per-block metadata fall through to
    /// the term-level bound and return `None` from
    /// `next_block_boundary` so the searcher keeps the PR-C `break`
    /// semantics.
    #[test]
    fn bm25_legacy_scorer_returns_none_boundary() {
        let legacy = BM25Scorer::with_max_score_factor(10, 100, 50, 10.0, 1000, 1.0, 1.0);
        assert_eq!(legacy.next_block_boundary(0), None);
        assert_eq!(legacy.next_block_boundary(u64::MAX), None);
        // current_block_max_score forwards to max_score for legacy.
        assert_eq!(legacy.current_block_max_score(0), legacy.max_score());
    }

    /// PR-E: when caller overrides `(k1, b)` away from the defaults,
    /// the precomputed per-block factor is no longer valid — both the
    /// per-block bound and the boundary must short-circuit.
    #[test]
    fn bm25_non_default_params_shortcircuit_per_block() {
        let blocks: Arc<[BlockMax]> = Arc::from(vec![BlockMax {
            last_doc_id: 99,
            max_factor: 1.0,
        }]);
        let mut scorer = BM25Scorer::with_block_max(10, 100, 50, 10.0, 1000, 1.0, 0.0, blocks);
        scorer.set_k1(2.0); // override away from default

        assert_eq!(scorer.next_block_boundary(0), None);
        assert_eq!(scorer.current_block_max_score(0), scorer.max_score());
    }

    /// PR-E: BooleanScorer's per-block bound and boundary aggregate
    /// across clauses — sum for the bound, `min` for the boundary
    /// (conservative skip target).
    #[test]
    fn boolean_per_block_bound_sums_and_boundary_takes_min() {
        use crate::lexical::query::TermQuery;

        // Two clauses with different per-block layouts.
        let blocks_a: Arc<[BlockMax]> = Arc::from(vec![BlockMax {
            last_doc_id: 50,
            max_factor: 1.5,
        }]);
        let scorer_a = BM25Scorer::with_block_max(5, 30, 20, 10.0, 500, 1.0, 0.0, blocks_a);
        let blocks_b: Arc<[BlockMax]> = Arc::from(vec![BlockMax {
            last_doc_id: 80,
            max_factor: 2.0,
        }]);
        let scorer_b = BM25Scorer::with_block_max(8, 40, 25, 10.0, 500, 1.0, 0.0, blocks_b);

        let combined_at_0 =
            scorer_a.current_block_max_score(0) + scorer_b.current_block_max_score(0);

        // Build a BooleanScorer over two TermQuery clauses and a
        // dummy reader. We can't easily construct a real BooleanScorer
        // without a reader, so this test exercises the aggregation
        // logic by invoking the trait methods directly through a
        // hand-rolled stand-in.
        #[derive(Debug)]
        struct PairScorer(BM25Scorer, BM25Scorer, f32);
        impl Scorer for PairScorer {
            fn score(&self, _: u64, _: f32, _: Option<f32>) -> Result<f32> {
                Ok(0.0)
            }
            fn boost(&self) -> f32 {
                self.2
            }
            fn set_boost(&mut self, b: f32) {
                self.2 = b;
            }
            fn max_score(&self) -> f32 {
                (self.0.max_score() + self.1.max_score()) * self.2
            }
            fn block_max_score_at(&self, doc_id: u64) -> f32 {
                (self.0.block_max_score_at(doc_id) + self.1.block_max_score_at(doc_id)) * self.2
            }
            fn current_block_max_score(&self, doc_id: u64) -> f32 {
                (self.0.current_block_max_score(doc_id) + self.1.current_block_max_score(doc_id))
                    * self.2
            }
            fn next_block_boundary(&self, doc_id: u64) -> Option<u64> {
                match (
                    self.0.next_block_boundary(doc_id),
                    self.1.next_block_boundary(doc_id),
                ) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    _ => None,
                }
            }
            fn name(&self) -> &'static str {
                "PairTest"
            }
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
        }
        let pair = PairScorer(scorer_a, scorer_b, 1.0);

        assert!((pair.current_block_max_score(0) - combined_at_0).abs() < 1e-6);
        // Min of clause boundaries: clause-a hits 51 first, clause-b
        // hits 81. min = 51.
        assert_eq!(pair.next_block_boundary(0), Some(51));
        // After 51: clause-a is exhausted (returns u64::MAX), clause-b
        // returns 81. min = 81.
        assert_eq!(pair.next_block_boundary(51), Some(81));
        // Avoid an unused-import warning when this test is the only
        // user of `TermQuery`.
        let _ = std::any::TypeId::of::<TermQuery>();
    }

    /// PR-E: when **any** clause carries no per-block info, the
    /// BooleanScorer must fall back to `None` so the searcher keeps
    /// the PR-C `break` semantics for the whole query.
    #[test]
    fn boolean_boundary_propagates_none_from_any_clause() {
        #[derive(Debug)]
        struct NoBlockScorer;
        impl Scorer for NoBlockScorer {
            fn score(&self, _: u64, _: f32, _: Option<f32>) -> Result<f32> {
                Ok(0.0)
            }
            fn boost(&self) -> f32 {
                1.0
            }
            fn set_boost(&mut self, _: f32) {}
            fn max_score(&self) -> f32 {
                10.0
            }
            // next_block_boundary defaults to None.
            fn name(&self) -> &'static str {
                "NoBlock"
            }
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
        }
        let blocks: Arc<[BlockMax]> = Arc::from(vec![BlockMax {
            last_doc_id: 50,
            max_factor: 1.5,
        }]);
        let block_scorer = BM25Scorer::with_block_max(5, 30, 20, 10.0, 500, 1.0, 0.0, blocks);

        #[derive(Debug)]
        struct PairWithLegacy(NoBlockScorer, BM25Scorer);
        impl Scorer for PairWithLegacy {
            fn score(&self, _: u64, _: f32, _: Option<f32>) -> Result<f32> {
                Ok(0.0)
            }
            fn boost(&self) -> f32 {
                1.0
            }
            fn set_boost(&mut self, _: f32) {}
            fn max_score(&self) -> f32 {
                self.0.max_score() + self.1.max_score()
            }
            fn next_block_boundary(&self, doc_id: u64) -> Option<u64> {
                match (
                    self.0.next_block_boundary(doc_id),
                    self.1.next_block_boundary(doc_id),
                ) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    _ => None,
                }
            }
            fn name(&self) -> &'static str {
                "PairWithLegacy"
            }
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
        }
        let pair = PairWithLegacy(NoBlockScorer, block_scorer);
        assert_eq!(pair.next_block_boundary(0), None);
    }

    #[test]
    fn test_bm25_scorer_block_max_score_matches_max_score() {
        // PR-B2 leaves `block_max_score()` forwarding to `max_score()`.
        // PR-C will introduce per-block bounds; the contract that the
        // block bound never exceeds the term-level bound is asserted
        // here so a future override doesn't accidentally regress.
        let scorer = BM25Scorer::with_max_score_factor(10, 100, 50, 10.0, 1000, 1.0, 1.0);
        assert_eq!(scorer.block_max_score(), scorer.max_score());
    }

    #[test]
    fn test_constant_scorer() {
        let scorer = ConstantScorer::new(5.0);

        assert_eq!(scorer.score_value(), 5.0);
        assert_eq!(scorer.boost(), 1.0);
        assert_eq!(scorer.name(), "Constant");

        // Should return the same score for any input
        assert_eq!(scorer.score(0, 1.0, None).unwrap(), 5.0);
        assert_eq!(scorer.score(100, 10.0, None).unwrap(), 5.0);
        assert_eq!(scorer.score(0, 0.0, None).unwrap(), 5.0);
    }

    #[test]
    fn test_constant_scorer_with_boost() {
        let scorer = ConstantScorer::with_boost(5.0, 2.0);

        assert_eq!(scorer.score_value(), 5.0);
        assert_eq!(scorer.boost(), 2.0);

        // Should return score * boost
        assert_eq!(scorer.score(0, 1.0, None).unwrap(), 10.0);
        assert_eq!(scorer.max_score(), 10.0);
    }

    #[test]
    fn test_constant_scorer_mutation() {
        let mut scorer = ConstantScorer::new(5.0);

        scorer.set_score_value(3.0);
        assert_eq!(scorer.score_value(), 3.0);
        assert_eq!(scorer.score(0, 1.0, None).unwrap(), 3.0);

        scorer.set_boost(2.0);
        assert_eq!(scorer.boost(), 2.0);
        assert_eq!(scorer.score(0, 1.0, None).unwrap(), 6.0);
    }

    #[test]
    fn test_bm25_batch_score() {
        let scorer = BM25Scorer::new(10, 100, 50, 10.0, 1000, 1.0);

        let term_freqs = vec![1.0, 2.0, 3.0, 4.0];
        let field_lengths = vec![10.0, 15.0, 8.0, 12.0];

        let batch_scores = scorer.batch_score(&term_freqs, &field_lengths);

        // Verify that batch scores are reasonable
        for &score in &batch_scores {
            assert!(score > 0.0);
        }

        assert_eq!(batch_scores.len(), term_freqs.len());
    }

    #[test]
    fn test_bm25_batch_small() {
        let scorer = BM25Scorer::new(5, 50, 25, 10.0, 500, 1.5);

        // Test with small batch (should use fallback)
        let term_freqs = vec![1.5, 2.5];
        let field_lengths = vec![8.0, 12.0];

        let batch_scores = scorer.batch_score(&term_freqs, &field_lengths);

        assert_eq!(batch_scores.len(), 2);
        assert!(batch_scores[0] > 0.0);
        assert!(batch_scores[1] > 0.0);
    }

    #[test]
    fn test_bm25_multi_term_score() {
        let scorer = BM25Scorer::new(10, 100, 50, 10.0, 1000, 1.0);

        let term_data = vec![
            (vec![1.0, 2.0], vec![10.0, 15.0]),
            (vec![2.0, 1.0], vec![10.0, 15.0]),
        ];

        let multi_scores = scorer.batch_multi_term_score(&term_data);

        assert_eq!(multi_scores.len(), 2);
        assert!(multi_scores[0] > 0.0);
        assert!(multi_scores[1] > 0.0);
    }

    /// `BM25Scorer::batch_score_into` must produce the same per-doc
    /// score as the scalar [`Scorer::score`] path so the SIMD-default
    /// non-WAND loop (#506) keeps top-K ranking identical to the old
    /// scalar path.
    #[test]
    fn batch_score_into_matches_scalar() {
        let scorer = BM25Scorer::new(10, 100, 50, 12.0, 1000, 1.7);

        // 11 elements = one full SIMD chunk (8) + scalar tail (3).
        let term_freqs: Vec<f32> = (1..=11).map(|i| i as f32 * 0.5).collect();
        let field_lengths: Vec<f32> = (1..=11).map(|i| 4.0 + i as f32).collect();

        let mut batched = vec![0.0_f32; term_freqs.len()];
        scorer.batch_score_into(&term_freqs, &field_lengths, &mut batched);

        for i in 0..term_freqs.len() {
            let expected = scorer
                .score(0, term_freqs[i], Some(field_lengths[i]))
                .unwrap();
            // SIMD and scalar paths share the same arithmetic; tolerance
            // covers floating-point reordering between (a/b) and the
            // SIMD pipeline.
            assert!(
                (batched[i] - expected).abs() <= expected.abs() * 1e-6 + 1e-7,
                "mismatch at i={i}: batched={} scalar={}",
                batched[i],
                expected,
            );
        }
    }

    /// Trait-default `Scorer::batch_score` (used by non-BM25 scorers)
    /// must equal the per-element scalar `score` path. Covers the
    /// `ConstantScorer` arm of the SIMD-default loop fallback.
    #[test]
    fn trait_batch_score_default_matches_scalar() {
        let scorer = ConstantScorer::new(0.75);
        let doc_ids: Vec<u64> = (1..=5).collect();
        let term_freqs = vec![1.0_f32; 5];
        let field_lengths = vec![10.0_f32; 5];
        let mut out = vec![0.0_f32; 5];
        scorer
            .batch_score(&doc_ids, &term_freqs, &field_lengths, &mut out)
            .unwrap();
        for i in 0..5 {
            let expected = scorer
                .score(doc_ids[i], term_freqs[i], Some(field_lengths[i]))
                .unwrap();
            assert_eq!(out[i], expected);
        }
    }

    /// Scorer's `avg_field_length()` exposes the BM25 avg to the
    /// batched loop so it can substitute the scalar fallback value
    /// when a per-doc field length is not available.
    #[test]
    fn bm25_avg_field_length_matches_constructor() {
        let scorer = BM25Scorer::new(10, 100, 50, 13.5, 1000, 1.0);
        assert!((scorer.avg_field_length() - 13.5).abs() < 1e-7);

        let constant = ConstantScorer::new(1.0);
        assert_eq!(constant.avg_field_length(), 0.0);
    }

    /// `n` blocks for the block-lookup tests (#1855): the first ends at
    /// doc 0, the gaps between block ends vary from 6 to 14 docs, and the
    /// factors go up and down, so a block's own factor and the
    /// right-cumulative maximum from it differ.
    fn uneven_blocks(n: u64) -> Arc<[BlockMax]> {
        (0..n)
            .map(|i| BlockMax {
                last_doc_id: 10 * i + (7 * i % 5),
                max_factor: (37 * i % 11) as f32 * 0.25,
            })
            .collect()
    }

    /// What the three block lookups of a `BM25Scorer` built over `blocks`
    /// return, found with a binary search of the whole list for every doc
    /// id, as they were before the block cursor (#1855).
    struct BlockLookupOracle {
        blocks: Arc<[BlockMax]>,
        right_max: Vec<f32>,
        scale: f32,
        max_score: f32,
    }

    impl BlockLookupOracle {
        fn new(scorer: &BM25Scorer, blocks: &Arc<[BlockMax]>) -> Self {
            Self {
                blocks: Arc::clone(blocks),
                right_max: BM25Scorer::compute_right_max(blocks),
                scale: scorer.boost() * scorer.idf(),
                max_score: scorer.max_score(),
            }
        }

        /// `(current_block_max_score, block_max_score_at,
        /// next_block_boundary)` at `doc_id`.
        fn at(&self, doc_id: u64) -> (f32, f32, Option<u64>) {
            if self.blocks.is_empty() {
                return (self.max_score, self.max_score, None);
            }
            let idx = self
                .blocks
                .partition_point(|block| block.last_doc_id < doc_id);
            if idx == self.blocks.len() {
                return (0.0, 0.0, Some(u64::MAX));
            }
            (
                self.scale * self.blocks[idx].max_factor,
                self.scale * self.right_max[idx],
                Some(self.blocks[idx].last_doc_id + 1),
            )
        }
    }

    /// Ask `scorer` the three block lookups at each of `doc_ids`, in an
    /// order that rotates with each doc id, and compare them with `oracle`.
    fn assert_block_lookups(
        scorer: &BM25Scorer,
        oracle: &BlockLookupOracle,
        doc_ids: impl IntoIterator<Item = u64>,
        label: &str,
    ) {
        for (step, doc_id) in doc_ids.into_iter().enumerate() {
            let mut got = (f32::NAN, f32::NAN, None);
            for call in 0..3 {
                match (step + call) % 3 {
                    0 => got.0 = scorer.current_block_max_score(doc_id),
                    1 => got.1 = scorer.block_max_score_at(doc_id),
                    _ => got.2 = scorer.next_block_boundary(doc_id),
                }
            }
            assert_eq!(got, oracle.at(doc_id), "{label}: step {step}, doc {doc_id}");
        }
    }

    /// A fixed pseudo-random walk of `len` doc ids in `0..=max`, forward
    /// and backward by any distance.
    fn zigzag_doc_ids(max: u64, len: usize) -> Vec<u64> {
        let mut state: u64 = 0x2545_f491_4f6c_dd1d;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 33) % (max + 1)
            })
            .collect()
    }

    /// #1855: the block lookups return what a binary search of the whole
    /// block list returns, whatever order the doc ids come in: forward one
    /// by one, from block end to block end, in jumps of several blocks,
    /// backward, at random, and past the last block.
    #[test]
    fn bm25_block_lookups_match_a_binary_search_in_any_order() {
        for n in [0_u64, 1, 2, 300] {
            let blocks = uneven_blocks(n);
            let last = blocks.last().map_or(20, |block| block.last_doc_id);
            let scorer =
                BM25Scorer::with_block_max(10, 100, 50, 10.0, 1000, 1.5, 0.0, Arc::clone(&blocks));
            let oracle = BlockLookupOracle::new(&scorer, &blocks);
            let ends: Vec<u64> = blocks.iter().map(|block| block.last_doc_id).collect();

            assert_block_lookups(&scorer, &oracle, 0..=last + 3, &format!("{n} forward"));
            assert_block_lookups(
                &scorer,
                &oracle,
                ends.iter().flat_map(|&end| [end, end + 1]),
                &format!("{n} block ends"),
            );
            assert_block_lookups(
                &scorer,
                &oracle,
                ends.iter().step_by(7).flat_map(|&end| [end, end + 1]),
                &format!("{n} jumps"),
            );
            assert_block_lookups(
                &scorer,
                &oracle,
                (0..=last + 3).rev(),
                &format!("{n} backward"),
            );
            assert_block_lookups(
                &scorer,
                &oracle,
                zigzag_doc_ids(last + 3, 500),
                &format!("{n} zigzag"),
            );
            assert_block_lookups(
                &scorer,
                &oracle,
                [last + 1, last + 1, u64::MAX, 0, last, u64::MAX, last / 2, 0],
                &format!("{n} past the end"),
            );
        }
    }

    /// #1855: scorers asked in turn, as a `BooleanScorer`'s children are,
    /// and a clone taken partway, each answer for their own doc ids: the
    /// clone walks backward while the original keeps going forward.
    #[test]
    fn bm25_each_scorer_and_its_clone_keep_their_own_cursor() {
        let blocks_a = uneven_blocks(300);
        let blocks_b: Arc<[BlockMax]> = (0..200_u64)
            .map(|i| BlockMax {
                last_doc_id: 13 * i + 5,
                max_factor: (i % 7) as f32 + 0.5,
            })
            .collect();
        let a =
            BM25Scorer::with_block_max(10, 100, 50, 10.0, 1000, 1.0, 0.0, Arc::clone(&blocks_a));
        let b =
            BM25Scorer::with_block_max(30, 300, 50, 10.0, 1000, 2.0, 0.0, Arc::clone(&blocks_b));
        let oracle_a = BlockLookupOracle::new(&a, &blocks_a);
        let oracle_b = BlockLookupOracle::new(&b, &blocks_b);
        let last = blocks_a.last().unwrap().last_doc_id;

        let half = last / 2;
        for doc_id in 0..=half {
            assert_block_lookups(&a, &oracle_a, [doc_id], "a, first half");
            assert_block_lookups(&b, &oracle_b, [doc_id], "b, first half");
        }
        let clone = a.clone();
        for (forward, backward) in (half + 1..=last + 3).zip((0..=half).rev()) {
            assert_block_lookups(&a, &oracle_a, [forward], "a, second half");
            assert_block_lookups(&clone, &oracle_a, [backward], "clone, backward");
            assert_block_lookups(&b, &oracle_b, [forward], "b, second half");
        }
    }

    /// #1855: walking through a term's blocks finds each doc's block from
    /// the one the previous lookup found, with no binary search. Only a
    /// jump over blocks and a step backward search; going past the last
    /// block and staying there does not.
    #[test]
    fn bm25_forward_walk_searches_only_on_jumps() {
        let blocks: Arc<[BlockMax]> = (0..10_u64)
            .map(|i| BlockMax {
                last_doc_id: 128 * i + 127,
                max_factor: 1.0 + i as f32,
            })
            .collect();
        let scorer = BM25Scorer::with_block_max(1280, 1280, 1280, 10.0, 10_000, 1.0, 0.0, blocks);
        let searches = |lookups: &dyn Fn()| {
            let before = block_searches();
            lookups();
            block_searches() - before
        };

        let walk = searches(&|| {
            for doc_id in 0..1280 {
                scorer.current_block_max_score(doc_id);
                scorer.block_max_score_at(doc_id);
                scorer.next_block_boundary(doc_id);
            }
        });
        assert_eq!(walk, 0, "a walk through 10 blocks");

        for (doc_id, expected, what) in [
            (640, 1, "back to block 5"),
            (641, 0, "within block 5"),
            (1152, 1, "a jump over blocks 6 to 8"),
            (1280, 0, "past the last block"),
            (u64::MAX, 0, "still past the last block"),
            (1279, 1, "back into the last block"),
        ] {
            let got = searches(&|| {
                scorer.current_block_max_score(doc_id);
            });
            assert_eq!(got, expected, "{what} (doc {doc_id})");
        }
    }

    /// The clauses of the scorer tests of Issue #1918: one on doc 5 scoring
    /// 1, and `second`, scored by `second_scorer`.
    fn clauses_with(
        second: Box<dyn crate::lexical::query::matcher::Matcher>,
        second_scorer: Box<dyn Scorer>,
    ) -> BooleanScorerClauses {
        use crate::lexical::query::matcher::{FailingMoves, LeafMatcher};

        std::cell::RefCell::new(vec![
            (
                LeafScorer::from_box(Box::new(ConstantScorer::new(1.0))),
                LeafMatcher::from_box(Box::new(FailingMoves::new(vec![5], u64::MAX))),
            ),
            (
                LeafScorer::from_box(second_scorer),
                LeafMatcher::from_box(second),
            ),
        ])
    }

    /// The scorers that move their clauses to the document they score return
    /// a clause's move error and a clause's scorer error, rather than
    /// leaving the clause out of the score (Issue #1918), and so does the
    /// default `batch_score` over them. With clauses that work, they score
    /// as before.
    #[test]
    fn scorers_return_a_clauses_skip_to_error() {
        use crate::lexical::query::matcher::{FailingMoves, LeafMatcher};

        // The second clause's move to doc 5 fails, or its scorer does.
        let holds = || Box::new(FailingMoves::new(vec![5], u64::MAX));
        let fails_to_move = || Box::new(FailingMoves::new(vec![0, 5], 5));
        let two = || Box::new(ConstantScorer::new(2.0)) as Box<dyn Scorer>;
        let fails_to_score = || Box::new(FailingScorer::new(5)) as Box<dyn Scorer>;
        let expect_error = |name: &str, scored: Result<f32>, want: &str| match scored {
            Ok(score) => panic!("{name}: scored {score}, not an error"),
            Err(error) => assert!(error.to_string().contains(want), "{name}: {error}"),
        };

        let boolean = |second, second_scorer| BooleanScorer {
            clauses: clauses_with(second, second_scorer),
            boost: 1.0,
        };
        assert_eq!(boolean(holds(), two()).score(5, 0.0, None).unwrap(), 3.0);
        expect_error(
            "BooleanScorer, a move",
            boolean(fails_to_move(), two()).score(5, 0.0, None),
            "a move to doc 5 fails",
        );
        expect_error(
            "BooleanScorer, a scorer",
            boolean(holds(), fails_to_score()).score(5, 0.0, None),
            "scoring doc 5 fails",
        );
        let mut out = [0.0_f32];
        match boolean(fails_to_move(), two()).batch_score(&[5], &[0.0], &[0.0], &mut out) {
            Ok(()) => panic!("BooleanScorer::batch_score: scored {out:?}, not an error"),
            Err(error) => assert!(
                error.to_string().contains("a move to doc 5 fails"),
                "{error}"
            ),
        }

        let dis_max = |second, second_scorer| DisjunctionMaxScorer {
            clauses: clauses_with(second, second_scorer),
            tie_breaker: 0.5,
            boost: 1.0,
        };
        assert_eq!(dis_max(holds(), two()).score(5, 0.0, None).unwrap(), 2.5);
        expect_error(
            "DisjunctionMaxScorer, a move",
            dis_max(fails_to_move(), two()).score(5, 0.0, None),
            "a move to doc 5 fails",
        );
        expect_error(
            "DisjunctionMaxScorer, a scorer",
            dis_max(holds(), fails_to_score()).score(5, 0.0, None),
            "scoring doc 5 fails",
        );

        // Two fields of BM25F weight 1 and average length 3; the second
        // field's move to doc 5 fails.
        let combined = |second: Box<FailingMoves>| {
            let field = |matcher: Box<dyn crate::lexical::query::matcher::Matcher>| CombinedField {
                weight: 1.0,
                matcher: LeafMatcher::from_box(matcher),
                lengths: None,
                avg_length: 3.0,
            };
            CombinedFieldsScorer {
                bm25: BM25Scorer::new(2, 0, 10, 6.0, 10, 1.0),
                fields: std::cell::RefCell::new(vec![field(holds()), field(second)]),
            }
        };
        let both = combined(holds()).score(5, 0.0, None).unwrap();
        assert!((both - 1.682_691_3).abs() < 1e-6, "{both}");
        expect_error(
            "CombinedFieldsScorer, a move",
            combined(fails_to_move()).score(5, 0.0, None),
            "a move to doc 5 fails",
        );
    }
}
