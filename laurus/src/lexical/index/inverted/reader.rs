//! Inverted index reader implementation.
//!
//! This module provides a production-ready inverted index reader that efficiently
//! handles multiple segments, caching, and optimized posting list access.

use std::collections::binary_heap::PeekMut;
use std::collections::{BTreeMap, BinaryHeap};
use std::io::{Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use ahash::AHashMap;
use bytes::Bytes;
use parking_lot::Mutex;
use roaring::RoaringTreemap;

use crate::analysis::analyzer::analyzer::Analyzer;
use crate::analysis::analyzer::standard::StandardAnalyzer;
use crate::error::{LaurusError, Result};
use crate::lexical::core::document::Document;
use crate::lexical::core::field::FieldValue;
use crate::lexical::index::inverted::block_postings::BlockPostingList;
use crate::lexical::index::inverted::byte_lru::ByteLru;
use crate::lexical::index::inverted::cache_budget::CacheBudget;
use crate::lexical::index::inverted::core::automaton::{Automaton, TermCheck};
use crate::lexical::index::inverted::core::posting::{DecodedPostingList, Posting};
use crate::lexical::index::inverted::core::posting_blocks::{BLOCK_LEN, PostingBlocks};
use crate::lexical::index::inverted::core::terms::{
    InvertedIndexTerms, MergedInvertedIndexTerms, TermDictionaryAccess, Terms,
};
use crate::lexical::index::inverted::deleted_docs::DeletedDocs;
use crate::lexical::index::inverted::filter_docs::FilterDocs;
use crate::lexical::index::inverted::id_filter::{
    CommittedIdFilter, ID_FIELD, IdCheck, SegmentIdFilter, id_key_hash,
};
use crate::lexical::index::inverted::liveness::{LexicalLiveness, SegmentLiveness};
use crate::lexical::index::inverted::posting_cache::PostingCache;
use crate::lexical::index::inverted::query_cache::{
    CachedFilter, OnMiss, QueryFilterCache, SearchFilters,
};
use crate::lexical::index::inverted::segment::{Membership, SegmentInfo, SegmentKey};
use crate::lexical::index::inverted::segment_reader_cache::{SegmentLease, SegmentReaderCache};
use crate::lexical::index::structures::bkd_tree::{
    BKDReader, BKDTree, CellDistance, NearestLeaves,
};
use crate::lexical::index::structures::dictionary::BlockMax;
use crate::lexical::index::structures::dictionary::BlockTermDictionary;
use crate::lexical::index::structures::dictionary::TermCursor;
use crate::lexical::index::structures::dictionary::TermInfo;
use crate::lexical::index::structures::dictionary::term_key;
use crate::lexical::index::structures::doc_bit_set::MatchingDocsBuilder;
use crate::lexical::index::structures::doc_values::{DocValuesReader, verify_doc_values};
use crate::lexical::index::structures::highlight_offsets::{
    HIGHLIGHT_OFFSETS_SUFFIX, HighlightOffsetsReader, decode_record,
};
use crate::lexical::index::structures::norms::{NormsColumn, NormsReader};
use crate::lexical::index::structures::readings::ReadingsReader;
use crate::lexical::query::Query;
use crate::lexical::reader::BlendedDocs;
use crate::lexical::reader::FieldStats;
use crate::lexical::reader::MatchingDocs;
use crate::lexical::reader::PostingIterator;
use crate::lexical::search::searcher::{DocValueLookup, HighlightTokensLookup};
use crate::maintenance::deletion::DeletionBitmap;
use crate::storage::in_place::{Content, content_in_place};
use crate::storage::structured::{
    ChecksumStatus, StructReader, ends_in_footer, verify_file_checksum,
};
use crate::storage::{LoadingMode, Storage};

/// Default [`InvertedIndexReaderConfig::max_cache_memory`] (512 MiB), shared
/// with `InvertedIndexConfig` so the index-level default cannot drift from
/// the reader's (Issue #1200). It is for all the segments together. Until
/// Issue #2105, the default was 128 MiB for each segment.
pub(crate) const DEFAULT_MAX_CACHE_MEMORY: usize = 512 * 1024 * 1024;

/// Default [`InvertedIndexReaderConfig::max_filter_cache_memory`] (128 MiB),
/// shared with `InvertedIndexConfig` as [`DEFAULT_MAX_CACHE_MEMORY`] is.
pub(crate) const DEFAULT_MAX_FILTER_CACHE_MEMORY: usize = 128 * 1024 * 1024;

/// The most matching terms of a segment whose posting lists a top-k search
/// of a constant-score multi-term query keeps unread (Issue #2045): those
/// with the most documents. The number of Lucene's blended rewrite, which
/// also bounds the lists a search walks together with the gathered set.
const KEEP_UNREAD: usize = 16;

/// The most documents a matching term may hold for a top-k search of a
/// constant-score multi-term query to gather its list, not keep it unread
/// (Issue #2045). A shorter list costs little to gather, and walking it
/// beside the others would cost more. The number of Lucene's blended
/// rewrite.
const READ_AT_MOST: u64 = 512;

/// Advanced index reader configuration.
#[derive(Clone)]
pub struct InvertedIndexReaderConfig {
    /// Maximum memory for caching (in heap bytes), shared by the reader's
    /// term-info cache and the posting caches of all its segments (Issue
    /// #2105). The caches grow as they fill; none of the budget is reserved
    /// up front. `0` disables them. Default: 512 MiB.
    pub max_cache_memory: usize,

    /// Enable the posting caches. The term-info cache has the whole
    /// [`Self::max_cache_memory`] otherwise.
    pub enable_posting_cache: bool,

    /// Preload segments on open.
    pub preload_segments: bool,

    /// Maximum memory for the snapshot-scoped query / filter result cache
    /// (Issue #578), in heap bytes. It is a budget of its own, beside
    /// [`Self::max_cache_memory`], and none of it is reserved up front. `0`
    /// disables the cache. Default: 128 MiB. See [`QueryFilterCache`].
    pub max_filter_cache_memory: usize,

    /// Analyzer for query term analysis.
    pub analyzer: Arc<dyn Analyzer>,
}

impl InvertedIndexReaderConfig {
    /// How [`Self::max_cache_memory`] is split among the caches it bounds.
    fn cache_budget(&self) -> CacheBudget {
        CacheBudget::new(self.max_cache_memory, self.enable_posting_cache)
    }
}

impl std::fmt::Debug for InvertedIndexReaderConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InvertedIndexReaderConfig")
            .field("max_cache_memory", &self.max_cache_memory)
            .field("enable_posting_cache", &self.enable_posting_cache)
            .field("preload_segments", &self.preload_segments)
            .field("max_filter_cache_memory", &self.max_filter_cache_memory)
            .field("analyzer", &self.analyzer.name())
            .finish()
    }
}

impl Default for InvertedIndexReaderConfig {
    fn default() -> Self {
        InvertedIndexReaderConfig {
            max_cache_memory: DEFAULT_MAX_CACHE_MEMORY,
            enable_posting_cache: true,
            preload_segments: false,
            max_filter_cache_memory: DEFAULT_MAX_FILTER_CACHE_MEMORY,
            analyzer: Arc::new(
                StandardAnalyzer::new().expect("StandardAnalyzer should be creatable"),
            ),
        }
    }
}

/// Advanced posting iterator for efficiently reading postings from the index.
///
/// # Purpose
/// Used when executing queries against the actual index.
///
/// # Storage layout
///
/// Internally backed by **structure-of-arrays** parallel slices
/// (`doc_ids: Vec<u32>`, `frequencies: Vec<u32>`, optional positions
/// sidecar). This avoids the AoS `Vec<Posting>` reassembly that
/// `PostingList::decode` previously paid: 4 bytes per doc-id instead of a
/// 40-byte `Posting` struct, and `next()` advances a single integer cursor
/// over a dense `&[u32]` slice. Per-segment doc-ids fit in `u32` by the same
/// invariant the encoder enforces.
///
/// # Implemented Traits
/// - `reader::PostingIterator` trait
///
/// # Features
/// - `next()`: Move to the next document
/// - `skip_to(target)`: Gallop from the cursor to a specified document ID
///   (Issue #1854)
/// - Position information retrieval
/// - Cost calculation for optimization
///
/// # Use Cases
/// - Returned as `Box<dyn reader::PostingIterator>` for a list held whole in
///   memory: the postings a segment without a `.post` part builds from its
///   stored documents. A segment's `.post` lists are read through
///   `BlockPostingIterator`, block by block (Issue #589).
/// - Used during query execution (BooleanQuery, FuzzyQuery, etc.)
///
/// # Difference from `posting::PostingIterator`
/// - `posting::PostingIterator`: Simple in-memory iteration
/// - `InvertedIndexPostingIterator`: Advanced iterator for index queries
#[derive(Debug)]
pub struct InvertedIndexPostingIterator {
    /// Shared, immutable decoded posting list backing this iterator. Holds the
    /// SoA arrays (`doc_ids` / `frequencies` / `positions`), which the
    /// iterator only adds a cursor over. It holds no skip table: `skip_to`
    /// gallops over `doc_ids` (Issue #1854).
    ///
    /// Shared through an `Arc`, so that iterators over one list copy none of
    /// its arrays (#576).
    data: Arc<DecodedPostingList>,

    /// Current position in the parallel arrays.
    position: usize,

    /// Whether the posting at `position` has been consumed: set by the
    /// first `next()`, which stays at position 0, and by `skip_to`.
    started: bool,
}

/// Parallel-array form returned by [`InvertedIndexPostingIterator::soa_from_aos`].
/// Tuple is `(doc_ids, frequencies, optional positions sidecar)`.
type SoaArrays = (Vec<u32>, Vec<u32>, Option<Vec<Option<Vec<u32>>>>);

impl InvertedIndexPostingIterator {
    /// Create a new advanced posting iterator from an AoS [`Vec<Posting>`].
    /// Performs an AoS→SoA conversion eagerly; prefer
    /// [`Self::from_decoded_soa`] in the query hot path to skip this copy.
    pub fn new(postings: Vec<Posting>) -> Self {
        let (doc_ids, frequencies, positions) = Self::soa_from_aos(&postings);
        // Wrap the AoS-derived arrays in a `DecodedPostingList` so the iterator
        // shares one representation with the SoA hot path. `weights` / `term` /
        // the frequency aggregates are not read by the iterator, so they are
        // left at their defaults.
        let doc_frequency = doc_ids.len() as u64;
        Self::from_decoded_soa(DecodedPostingList {
            term: String::new(),
            doc_ids,
            frequencies,
            weights: Vec::new(),
            positions,
            total_frequency: 0,
            doc_frequency,
        })
    }

    /// Create a posting iterator from AoS postings.
    ///
    /// The `_block_size` argument is kept for source compatibility with
    /// callers that previously tuned the legacy single-level
    /// `block_cache`; `skip_to` gallops over the decoded doc ids and uses
    /// no block layout (Issue #1854), so this argument is ignored. Prefer
    /// [`Self::from_decoded_soa_with_blocks`]
    /// in the query hot path to skip the AoS→SoA copy.
    pub fn with_blocks(postings: Vec<Posting>, _block_size: usize) -> Self {
        Self::new(postings)
    }

    /// Construct an iterator directly from a SoA-decoded posting list, such
    /// as [`PostingBlocks::decode_all`](crate::lexical::index::inverted::core::posting_blocks::PostingBlocks::decode_all)
    /// produces, without paying an AoS reassembly. A segment's postings are
    /// read through a block iterator instead (Issue #589).
    ///
    /// # Arguments
    ///
    /// * `decoded` - SoA-decoded posting data.
    pub fn from_decoded_soa(decoded: DecodedPostingList) -> Self {
        Self::from_decoded_soa_arc(Arc::new(decoded))
    }

    /// Construct an iterator that shares an already-`Arc`-wrapped decoded
    /// posting list, so that no SoA array is copied (#576).
    ///
    /// # Arguments
    ///
    /// * `data` - Shared SoA-decoded posting data.
    pub fn from_decoded_soa_arc(data: Arc<DecodedPostingList>) -> Self {
        InvertedIndexPostingIterator {
            data,
            position: 0,
            started: false,
        }
    }

    /// Like [`Self::from_decoded_soa`]. The `_block_size` argument is
    /// kept for source compatibility but ignored: `skip_to` uses no block
    /// layout (Issue #1854).
    ///
    /// # Arguments
    ///
    /// * `decoded` - SoA-decoded posting data.
    /// * `_block_size` - Ignored; retained for source-level compat.
    pub fn from_decoded_soa_with_blocks(decoded: DecodedPostingList, _block_size: usize) -> Self {
        Self::from_decoded_soa(decoded)
    }

    /// Convert AoS postings to parallel SoA arrays; the positions sidecar is
    /// allocated only when at least one posting carries position data.
    fn soa_from_aos(postings: &[Posting]) -> SoaArrays {
        let n = postings.len();
        let mut doc_ids = Vec::with_capacity(n);
        let mut frequencies = Vec::with_capacity(n);
        let any_positions = postings.iter().any(|p| p.positions.is_some());
        let mut positions: Option<Vec<Option<Vec<u32>>>> = if any_positions {
            Some(Vec::with_capacity(n))
        } else {
            None
        };
        for p in postings {
            doc_ids.push(p.doc_id as u32);
            frequencies.push(p.frequency);
            if let Some(out) = positions.as_mut() {
                out.push(p.positions.clone());
            }
        }
        (doc_ids, frequencies, positions)
    }
}

/// The index of the first doc id at or after `from` that is at least
/// `target`, or `doc_ids.len()` when there is none (Issue #1854).
///
/// It gallops from `from`: it probes `from + 1, from + 2, from + 4, …`
/// while the doc id there is below `target`, then binary-searches the last
/// interval. A target `d` postings ahead costs about `2 · log2(d)`
/// comparisons, which suits a conjunction whose targets are mostly a few
/// postings ahead, and stays `O(log N)` for a far one. Lucene's postings
/// `advance` likewise searches the current block from its position, and
/// reaches for skip data only past it.
///
/// It relies on `doc_ids` strictly ascending, which the decoder checks
/// (`check_ascending_doc_ids`, Issue #1235).
///
/// `from` must be below `doc_ids.len()`, and `doc_ids[from]` is returned
/// as is when it is already at least `target`.
///
/// Inlined because the posting iterators' `skip_to` calls it every time,
/// mostly to stay where it is. The block iterator calls it from another
/// module, where it was left out of line, and warm searches over a large
/// segment took 3% (ORs) to 10% (ANDs) more instructions than with the
/// flat iterator that inlined it (Issue #2028).
#[inline]
pub(crate) fn first_at_or_after(doc_ids: &[u32], from: usize, target: u32) -> usize {
    let rest = &doc_ids[from..];
    if rest[0] >= target {
        return from;
    }
    // Invariant: `rest[lo] < target`, and `hi` is the next probe. `hi`
    // only doubles while it is below `rest.len()`, which a slice keeps
    // within `isize::MAX`, so the doubling cannot overflow.
    let (mut lo, mut hi) = (0usize, 1usize);
    while hi < rest.len() && rest[hi] < target {
        lo = hi;
        hi *= 2;
    }
    let hi = hi.min(rest.len());
    from + lo + 1 + rest[lo + 1..hi].partition_point(|&d| d < target)
}

impl crate::lexical::reader::PostingIterator for InvertedIndexPostingIterator {
    fn doc_id(&self) -> u64 {
        if self.position < self.data.doc_ids.len() {
            self.data.doc_ids[self.position] as u64
        } else {
            u64::MAX // Convention for exhausted iterator
        }
    }

    fn term_freq(&self) -> u64 {
        if self.position < self.data.frequencies.len() {
            self.data.frequencies[self.position] as u64
        } else {
            0
        }
    }

    fn positions(&self) -> Result<Vec<u64>> {
        if self.position >= self.data.doc_ids.len() {
            return Ok(Vec::new());
        }
        match &self.data.positions {
            Some(per_doc) => match &per_doc[self.position] {
                Some(p) => Ok(p.iter().map(|&v| v as u64).collect()),
                None => Ok(Vec::new()),
            },
            None => Ok(Vec::new()),
        }
    }

    fn positions_into(&self, out: &mut Vec<u64>) -> Result<()> {
        if self.position >= self.data.doc_ids.len() {
            return Ok(());
        }
        if let Some(per_doc) = &self.data.positions
            && let Some(positions) = &per_doc[self.position]
        {
            out.extend(positions.iter().map(|&v| v as u64));
        }
        Ok(())
    }

    fn next(&mut self) -> Result<bool> {
        if self.data.doc_ids.is_empty() {
            return Ok(false);
        }

        if !self.started {
            // First call - position at first document
            self.started = true;
            Ok(true)
        } else {
            // Move to next document
            self.position += 1;
            Ok(self.position < self.data.doc_ids.len())
        }
    }

    /// Advance to the first posting at or after the cursor whose doc id is
    /// at least `target_doc_id`, staying put when the current one already
    /// is; return whether there is one.
    ///
    /// It gallops over the decoded doc ids from the cursor (Issue #1854;
    /// see the module's `first_at_or_after`), so a target `d` postings ahead costs
    /// about `2 · log2(d)` comparisons, and never more than `O(log N)`. It
    /// never moves backwards.
    fn skip_to(&mut self, target_doc_id: u64) -> Result<bool> {
        // Mark as started
        self.started = true;

        let n = self.data.doc_ids.len();
        if n == 0 {
            return Ok(false);
        }

        // Per-segment doc ids are bounded to u32::MAX (matches
        // `PostingList::encode`). A target beyond u32::MAX cannot match
        // any posting in this segment, so we exhaust the iterator
        // straight away.
        let target_u32 = match u32::try_from(target_doc_id) {
            Ok(t) => t,
            Err(_) => {
                self.position = n;
                return Ok(false);
            }
        };

        // An exhausted cursor (after `next()` returned false) stays so.
        if self.position >= n {
            return Ok(false);
        }

        self.position = first_at_or_after(&self.data.doc_ids, self.position, target_u32);
        Ok(self.position < n)
    }

    fn cost(&self) -> u64 {
        self.data.doc_ids.len() as u64
    }

    /// Copies the postings at once from the decoded doc ids and frequencies,
    /// up to the first doc id at or past `upto`, and moves the cursor past
    /// them (Issues #588, #2024). Over a list whose frequencies do not match
    /// its doc ids, it reads one posting at a time, as the trait's default
    /// does. So it does before the first `next()`, where the trait leaves
    /// `doc_id()` undefined and no caller reads.
    fn fill_until(
        &mut self,
        upto: u64,
        docs: &mut [u64],
        tfs: &mut [f32],
    ) -> Result<(usize, bool)> {
        let len = self.data.doc_ids.len();
        if !self.started || self.data.frequencies.len() != len {
            return crate::lexical::reader::fill_postings_one_at_a_time(self, upto, docs, tfs);
        }
        let start = self.position;
        if start >= len {
            return Ok((0, false));
        }
        let mut n = docs.len().min(tfs.len()).min(len - start);
        // Doc ids are `u32`, so a limit past them takes them all.
        if n > 0
            && let Ok(upto) = u32::try_from(upto)
            && upto <= self.data.doc_ids[start + n - 1]
        {
            n = first_at_or_after(&self.data.doc_ids, start, upto) - start;
        }
        let ids = &self.data.doc_ids[start..start + n];
        let freqs = &self.data.frequencies[start..start + n];
        for ((doc, tf), (&id, &freq)) in docs
            .iter_mut()
            .zip(tfs.iter_mut())
            .zip(ids.iter().zip(freqs))
        {
            *doc = u64::from(id);
            *tf = freq as f32;
        }
        self.position = start + n;
        Ok((n, self.position < len))
    }
}

/// The parts of a segment that its files alone decide (Issue #1423).
///
/// A segment's files never change once written, except its `.delmap`, so
/// everything read from them can serve every reader of the segment, whatever
/// its snapshot. [`SegmentReader`] holds one of these in an `Arc` beside the
/// state its snapshot decides (the deletions and what depends on them), the
/// split Lucene makes between `SegmentCoreReaders` and `SegmentReader`. Each
/// part is loaded on first use.
#[derive(Debug)]
pub(crate) struct SegmentCore {
    /// Which segment this is. Holds only what the files decide: a reader's
    /// own [`SegmentInfo`] also says whether the segment has deletions.
    key: SegmentKey,

    /// The segment's id, shared with the posting lists opened over it, whose
    /// corruption errors name it.
    name: Arc<str>,

    /// Storage backend: the compound facade for a compound segment.
    storage: Arc<dyn Storage>,

    /// The compound-container facade when this segment is a `.cfs`
    /// (#554); `None` for loose segments. Kept typed alongside the
    /// type-erased `storage` clone so part enumeration (`bkd_field_names`)
    /// can consult the table.
    compound: Option<Arc<crate::lexical::index::inverted::compound::CompoundSegmentStorage>>,

    /// Term dictionary for efficient term lookup.
    term_dictionary: RwLock<Option<Arc<BlockTermDictionary>>>,

    /// Cached stored documents, deleted ones included.
    stored_documents: RwLock<Option<BTreeMap<u64, Document>>>,

    /// Cached field-length/statistics source for this segment (#555): its
    /// `.norms` part. See [`Self::load_norms`].
    norms: RwLock<Option<Arc<NormsReader>>>,

    /// DocValues reader for this segment.
    doc_values: RwLock<Option<Arc<DocValuesReader>>>,

    /// The segment's `.hlo` part (Issue #596), loaded on first use: the
    /// outer `None` until then, the inner `None` when the segment has no
    /// part. See [`Self::highlight_offsets`].
    highlight_offsets: RwLock<Option<Option<Arc<HighlightOffsetsReader>>>>,

    /// The segment's `.rdg` part (Issue #2019), loaded on first use, as
    /// [`Self::highlight_offsets`] is. See [`Self::readings`].
    readings: RwLock<Option<Option<Arc<ReadingsReader>>>>,

    /// Cached BKD trees: field -> tree. Unfiltered; a reader applies its
    /// deletions when it hands one out.
    bkd_trees: RwLock<AHashMap<String, Arc<dyn BKDTree>>>,

    /// Whether the segment is loaded.
    loaded: AtomicBool,

    /// What the segment holds, resolved once (Issue #1211) — see
    /// [`Self::membership`]. It depends only on the segment's files, so the
    /// answer cannot go stale. Left empty while the doc-id set cannot be
    /// read (Issue #1909).
    membership: OnceLock<Membership>,

    /// Whether a failure to read the doc-id set has been warned about, so
    /// that the calls that read it again do not warn again (Issue #1909).
    membership_warned: AtomicBool,

    /// A Bloom filter over the segment's `_id` keys, built from its term
    /// dictionary on the first `_id` lookup that reaches it (Issue #550), or
    /// by the thread that writes the segment (Issue #2059) — see
    /// [`Self::id_filter`].
    id_filter: OnceLock<Arc<SegmentIdFilter>>,

    /// How the segment's `.post` part is read, found on first use (Issue
    /// #589) — see [`Self::postings_part`].
    postings_part: OnceLock<PostingsPart>,

    /// The segment's lease when the index's reader cache opened this core
    /// (Issue #1680): a merge that replaces the segment leaves its files
    /// until every core holding the lease is dropped, since the parts above
    /// are read from them on first use. A term dictionary that reads `.dict`
    /// in place holds the lease too, so the files also stay until it is
    /// dropped (Issue #550). `None` for a core opened outside the cache (a
    /// merge's own reads, a writer's unpublished segments).
    lease: Option<Arc<SegmentLease>>,
}

/// Reader for a single segment (schema-less mode).
///
/// Describes the segment as of one snapshot: its deletions are read when the
/// reader opens and fixed for its life. What the segment's files decide lives
/// in a shared `SegmentCore`. An index hands the same segment reader to
/// every reader it builds until the segment's deletions change, and then a
/// new one over the same core (Issue #1423).
#[derive(Debug)]
pub struct SegmentReader {
    /// Segment information.
    info: SegmentInfo,

    /// The parts the segment's files decide.
    core: Arc<SegmentCore>,

    /// The segment's deleted documents, read by [`Self::open`] and fixed for
    /// the reader's life, so a check takes no lock (Issue #1301); `None` when
    /// the segment has no deletions.
    deleted_docs: Option<Arc<DeletedDocs>>,

    /// Cache of opened posting lists (Issue #612). Disabled by default
    /// (`open` builds it with a zero budget); query readers enable it via
    /// [`Self::with_posting_cache_bytes`]. It holds lists with this reader's
    /// deletions applied, so it belongs to the reader, not to the core, and
    /// stays warm across commits that leave the segment unchanged.
    posting_cache: PostingCache,

    /// Index-time analyzer used by the `.post`-less scan fallback (Issue
    /// #1196). `None` (the state `open` leaves) falls back to
    /// `StandardAnalyzer`; query and merge readers chain
    /// [`Self::with_analyzer`] so the scan analyzes stored values exactly
    /// like the writer did — including per-field analyzers and the
    /// `_id → KeywordAnalyzer` mapping the engine installs.
    analyzer: Option<Arc<dyn Analyzer>>,

    /// Set once the first `postings` call found no `.post` file and logged
    /// the warning (Issue #1196), so a damaged segment warns once per reader
    /// instance instead of once per term.
    warned_missing_postings: AtomicBool,

    /// The live document count, computed once per reader (Issue #1211) —
    /// see [`Self::doc_count`].
    live_doc_count: OnceLock<u64>,
}

/// How a segment's `.post` part is read (Issue #589).
#[derive(Debug)]
enum PostingsPart {
    /// In place: a list is a slice of these bytes, which hold the part's
    /// input (a mapped file, a compound container's part over one, or an
    /// in-memory file) and the segment's lease.
    InPlace(Bytes),
    /// Through the storage: a list is read on its own, as a file read
    /// without mmap must be.
    ByRead,
    /// The segment has no `.post` part (Issue #1196).
    Missing,
}

impl SegmentCore {
    /// How this segment's `.post` part is read, found the first time.
    ///
    /// # Errors
    ///
    /// Returns an error if whether the part exists cannot be told, or it
    /// exists but cannot be opened. Nothing is stored then, so the next call
    /// tries again.
    fn postings_part(&self) -> Result<&PostingsPart> {
        if let Some(part) = self.postings_part.get() {
            return Ok(part);
        }
        let file = format!("{}.post", self.key.segment_id);
        let part = if !self.storage.try_file_exists(&file)? {
            PostingsPart::Missing
        } else {
            match content_in_place(self.storage.open_input(&file)?, self.lease.clone())? {
                Content::InPlace(bytes) => PostingsPart::InPlace(bytes),
                Content::Input(_) => PostingsPart::ByRead,
            }
        };
        Ok(self.postings_part.get_or_init(|| part))
    }

    /// The bytes of the posting list `info` locates in `part`: a slice of the
    /// part read in place, or the list read on its own.
    ///
    /// # Errors
    ///
    /// Returns a corruption error when the list's range falls outside the
    /// part, and an error when the part cannot be read.
    fn posting_bytes(&self, part: &PostingsPart, info: &TermInfo) -> Result<Bytes> {
        let range = |len: u64| {
            info.posting_offset
                .checked_add(info.posting_length)
                .filter(|&end| end <= len)
                .and_then(|end| {
                    Some((
                        usize::try_from(info.posting_offset).ok()?,
                        usize::try_from(end).ok()?,
                    ))
                })
                .ok_or_else(|| {
                    LaurusError::index(format!(
                        "posting list: the dictionary places the list at byte {} with {} bytes, \
                         past the {len} bytes of the postings part — segment is corrupted",
                        info.posting_offset, info.posting_length
                    ))
                })
        };
        match part {
            PostingsPart::InPlace(bytes) => {
                let (start, end) = range(bytes.len() as u64)?;
                Ok(bytes.slice(start..end))
            }
            PostingsPart::ByRead => {
                let file = format!("{}.post", self.key.segment_id);
                let mut input = self.storage.open_input(&file)?;
                let (start, end) = range(input.size()?)?;
                input.seek(SeekFrom::Start(start as u64))?;
                let mut buf = vec![0u8; end - start];
                input.read_exact(&mut buf)?;
                Ok(Bytes::from(buf))
            }
            PostingsPart::Missing => Err(LaurusError::index(format!(
                "segment {} has no .post part to read a posting list from",
                self.key.segment_id
            ))),
        }
    }

    /// Open the core of the segment `info` describes, holding `lease` (see
    /// [`Self::lease`]). Reads nothing but the compound container's part
    /// table; every part loads on first use.
    fn open(
        info: &SegmentInfo,
        storage: Arc<dyn Storage>,
        lease: Option<Arc<SegmentLease>>,
    ) -> Result<Self> {
        // Layout detection (#554): a `{segment_id}.cfs` container routes
        // every part read through a windowed facade; its absence means a
        // loose (pre-#554) segment and the storage is used as-is. Loose
        // and compound segments therefore coexist freely in one index.
        let compound = crate::lexical::index::inverted::compound::CompoundSegmentStorage::try_open(
            Arc::clone(&storage),
            &info.segment_id,
        )?;
        let storage: Arc<dyn Storage> = match &compound {
            Some(facade) => Arc::clone(facade) as Arc<dyn Storage>,
            None => storage,
        };
        Ok(SegmentCore {
            key: SegmentKey::of(info),
            name: info.segment_id.as_str().into(),
            storage,
            compound,
            term_dictionary: RwLock::new(None),
            stored_documents: RwLock::new(None),
            norms: RwLock::new(None),
            doc_values: RwLock::new(None),
            highlight_offsets: RwLock::new(None),
            readings: RwLock::new(None),
            bkd_trees: RwLock::new(AHashMap::new()),
            loaded: AtomicBool::new(false),
            membership: OnceLock::new(),
            membership_warned: AtomicBool::new(false),
            id_filter: OnceLock::new(),
            postings_part: OnceLock::new(),
            lease,
        })
    }

    /// See [`SegmentReader::bkd_field_names`].
    fn bkd_field_names(&self) -> Result<Vec<String>> {
        if let Some(facade) = &self.compound {
            return Ok(facade.bkd_field_names());
        }
        let prefix = format!("{}.", self.key.segment_id);
        Ok(self
            .storage
            .list_files()?
            .into_iter()
            .filter_map(|file| {
                file.strip_prefix(&prefix)
                    .and_then(|rest| rest.strip_suffix(".bkd"))
                    .map(str::to_string)
            })
            .collect())
    }

    /// See [`SegmentReader::check_integrity`].
    fn check_integrity(&self, strict: bool) -> Result<()> {
        let segment_id = &self.key.segment_id;
        let mut parts = vec![format!("{segment_id}.post")];
        parts.extend(
            self.bkd_field_names()?
                .into_iter()
                .map(|field| format!("{segment_id}.{field}.bkd")),
        );
        if strict {
            // `.hlo` (Issue #596) is checked only where a segment has one.
            parts.extend(
                ["dict", "docs", "norms", "ids", HIGHLIGHT_OFFSETS_SUFFIX]
                    .map(|s| format!("{segment_id}.{s}")),
            );
        }

        let dict = format!("{segment_id}.dict");
        let mut footed = strict
            || (self.storage.try_file_exists(&dict)?
                && ends_in_footer(self.storage.open_input(&dict)?)?);
        let mut legacy_part = None;
        for part in parts {
            if !self.storage.try_file_exists(&part)? {
                continue;
            }
            match verify_file_checksum(self.storage.open_input(&part)?)? {
                ChecksumStatus::Verified => footed = true,
                ChecksumStatus::Legacy(_) => {
                    legacy_part.get_or_insert(part);
                }
                ChecksumStatus::Mismatch => {
                    return Err(LaurusError::index(format!(
                        "{part}: checksum mismatch — the file is corrupted"
                    )));
                }
            }
        }
        // `.dv` is read by random access too, and nothing else in a merge
        // reads its values. Its footer is part of its format, so it is
        // checked apart from the trailers above (Issue #1978).
        verify_doc_values(self.storage.as_ref(), segment_id)?;
        match legacy_part {
            Some(part) if footed => Err(LaurusError::index(format!(
                "{part}: has no checksum footer, though its segment was written with them — the \
                 file is corrupted"
            ))),
            _ => Ok(()),
        }
    }

    /// Load the term dictionary, the stored documents and the doc values.
    fn load(&self) -> Result<()> {
        if self.loaded.load(Ordering::Acquire) {
            return Ok(());
        }
        self.load_term_dictionary()?;
        self.load_stored_documents()?;
        self.load_doc_values()?;
        self.loaded.store(true, Ordering::Release);
        Ok(())
    }

    /// Load the term dictionary for this segment, unless it has no `.dict`.
    ///
    /// Whether `.dict` exists is asked first, so that a `.dict` that exists
    /// but fails to open is an error, not a segment without a dictionary
    /// (Issue #1905): a merge would carry none of such a segment's terms.
    ///
    /// # Errors
    ///
    /// Returns an error if `.dict` exists but cannot be opened or parsed.
    /// Nothing is stored then, so the next call tries again.
    fn load_term_dictionary(&self) -> Result<()> {
        let dict_file = format!("{}.dict", self.key.segment_id);
        if !self.storage.try_file_exists(&dict_file)? {
            return Ok(());
        }
        let input = self.storage.open_input(&dict_file)?;

        // Bounded by the documents the segment holds, deleted ones included,
        // as the posting decode is (Issue #1235). Not
        // `SegmentReader::doc_count`, which is the live count.
        //
        // Under `Lazy` loading the file is mapped, and the dictionary reads it
        // in place, holding the segment's lease while it can read it (Issue
        // #550). An `Eager` storage's dictionary copies the bytes, as the
        // vector rerank sidecar's load does.
        let dictionary = if self.storage.loading_mode() == LoadingMode::Lazy {
            BlockTermDictionary::read_from_input_for_segment(
                input,
                self.key.doc_count,
                self.lease.clone(),
            )
        } else {
            let mut reader = StructReader::new(input)?;
            BlockTermDictionary::read_from_storage_for_segment(&mut reader, self.key.doc_count)
        }
        .map_err(|e| {
            LaurusError::index(format!(
                "Failed to read term dictionary from {dict_file}: {e}"
            ))
        })?;
        *self.term_dictionary.write().unwrap() = Some(Arc::new(dictionary));
        Ok(())
    }

    /// This segment's term dictionary, loaded on first use (Issues #1420,
    /// #1423). Once loaded, or once the segment has been loaded whole,
    /// `.dict` is not read again.
    ///
    /// # Returns
    ///
    /// `None` when the segment has no `.dict`.
    ///
    /// # Errors
    ///
    /// Returns an error if `.dict` exists but cannot be opened or parsed
    /// (Issue #1905).
    fn loaded_term_dictionary(&self) -> Result<Option<Arc<BlockTermDictionary>>> {
        self.ensure_term_dictionary()?;
        Ok(self.term_dictionary.read().unwrap().clone())
    }

    /// The filter over this segment's `_id` keys (Issue #550), built from
    /// its term dictionary the first time. Shared by every reader of the
    /// segment, since the core is.
    ///
    /// # Returns
    ///
    /// `None` when the segment has no term dictionary: it may then hold any
    /// key.
    ///
    /// # Errors
    ///
    /// Returns an error if `.dict` exists but cannot be opened or parsed, or
    /// the walk over its `_id` keys fails, which it does not on a dictionary
    /// that loaded. Nothing is built then, so the next call tries again.
    fn id_filter(&self) -> Result<Option<Arc<SegmentIdFilter>>> {
        if let Some(filter) = self.id_filter.get() {
            return Ok(Some(Arc::clone(filter)));
        }
        let Some(dictionary) = self.loaded_term_dictionary()? else {
            return Ok(None);
        };
        // Built before it is stored, so that an error is returned and the
        // next call tries again. Two first calls made at once would both
        // build it, and one would be kept; the engine's upserts make theirs
        // under the lexical writer's lock (`LexicalStore::find_doc_ids_by_term`),
        // one at a time, and the thread that writes a segment makes its own
        // before anything else has a reader over the segment.
        let built = Arc::new(SegmentIdFilter::from_dictionary(&dictionary)?);
        let filter = self.id_filter.get_or_init(|| built);
        Ok(Some(Arc::clone(filter)))
    }

    /// Load the term dictionary unless it is loaded already, or the segment
    /// has been loaded whole.
    fn ensure_term_dictionary(&self) -> Result<()> {
        if self.term_dictionary.read().unwrap().is_none() && !self.loaded.load(Ordering::Acquire) {
            self.load_term_dictionary()?;
        }
        Ok(())
    }

    /// Load stored documents for this segment into the
    /// `stored_documents` cache.
    ///
    /// Callers gate on the cache being `None`; after this returns `Ok` the
    /// cache is always `Some` (an empty map when the segment has no
    /// stored-documents file), so misses stay O(1) instead of re-probing
    /// storage on every lookup.
    ///
    /// Whether each file exists is asked first, so that one that exists but
    /// fails to open is an error, not a segment without stored documents
    /// (Issue #1905): a merge or a field rebuild would carry none of such a
    /// segment's documents, and a dry run would find none of them.
    ///
    /// # Errors
    ///
    /// Returns an error if a stored-documents file exists but cannot be
    /// opened or read. Nothing is cached then, so the next call opens it
    /// again.
    fn load_stored_documents(&self) -> Result<()> {
        // Primary: typed, chunked, LZ4-compressed `.docs` (Issue #548), which
        // records the real doc_id per document (correct for non-contiguous
        // ids, e.g. merged segments). See
        // `crate::lexical::index::structures::stored_fields` for the format.
        let docs_file = format!("{}.docs", self.key.segment_id);
        if self.storage.try_file_exists(&docs_file)? {
            let mut reader = StructReader::new(self.storage.open_input(&docs_file)?)?;
            let documents =
                crate::lexical::index::structures::stored_fields::StoredFieldsReader::load(
                    &mut reader,
                )?;
            *self.stored_documents.write().unwrap() = Some(documents);
            return Ok(());
        }

        // Legacy fallback: segments written before the binary `.docs` format
        // stored fields as a positional JSON mirror (Issue #756 stopped writing
        // it). Doc ids are assigned positionally — valid only for the
        // contiguous ids those legacy segments used.
        let json_file = format!("{}.json", self.key.segment_id);
        if self.storage.try_file_exists(&json_file)? {
            let mut input = self.storage.open_input(&json_file)?;
            let mut json_data = String::new();
            std::io::Read::read_to_string(&mut input, &mut json_data)?;

            let docs: Vec<Document> = serde_json::from_str(&json_data)
                .map_err(|e| LaurusError::index(format!("Failed to parse JSON documents: {e}")))?;

            let mut documents = BTreeMap::new();
            for (idx, doc) in docs.into_iter().enumerate() {
                let doc_id = self.key.min_doc_id + idx as u64;
                documents.insert(doc_id, doc);
            }

            *self.stored_documents.write().unwrap() = Some(documents);
        }

        // No stored-documents file: cache an empty map so later lookups
        // don't re-probe storage per call.
        let mut docs = self.stored_documents.write().unwrap();
        if docs.is_none() {
            *docs = Some(BTreeMap::new());
        }

        Ok(())
    }

    /// Load the stored documents unless they are loaded already.
    fn ensure_stored_documents(&self) -> Result<()> {
        if self.stored_documents.read().unwrap().is_none() {
            self.load_stored_documents()?;
        }
        Ok(())
    }

    /// Load DocValues for this segment.
    fn load_doc_values(&self) -> Result<()> {
        // Load DocValues file (required for field sorting)
        let reader = DocValuesReader::load(self.storage.clone(), &self.key.segment_id)?;

        let mut doc_values = self.doc_values.write().unwrap();
        *doc_values = Some(Arc::new(reader));

        Ok(())
    }

    /// See [`SegmentReader::membership`].
    fn membership(&self) -> &Membership {
        /// What a call answers while the doc-id set cannot be read.
        static UNREADABLE: Membership = Membership::Unknown;

        if let Some(membership) = self.membership.get() {
            return membership;
        }
        let key = &self.key;
        let membership = match Membership::from_shape(key.min_doc_id, key.max_doc_id, key.doc_count)
        {
            Some(membership) => membership,
            None => {
                let loaded =
                    crate::lexical::index::structures::doc_id_set::load_doc_ids_from_segment_storage(
                        self.storage.as_ref(),
                        &key.segment_id,
                    );
                // A set the storage cannot open or read now is not kept as
                // unknown: the next call reads it again (Issue #1909).
                if let Err(err) = &loaded
                    && Membership::load_error_may_pass(err)
                {
                    if !self.membership_warned.swap(true, Ordering::Relaxed) {
                        Membership::warn_unreadable(&key.segment_id, err);
                    }
                    return &UNREADABLE;
                }
                Membership::from_loaded(
                    &key.segment_id,
                    key.min_doc_id,
                    key.max_doc_id,
                    key.doc_count,
                    loaded,
                )
            }
        };
        self.membership.get_or_init(|| membership)
    }

    /// Whether [`Self::membership`] has settled: false while the doc-id set
    /// cannot be read, so that a value derived from it then is not kept
    /// either (Issue #1909).
    fn membership_is_settled(&self) -> bool {
        self.membership.get().is_some()
    }

    /// Load this segment's field-length/statistics source (#555), its
    /// `.norms` part, and return what it stored. A segment with no `.norms`
    /// and no `.lens`/`.fstats` either gets empty norms, as a segment with
    /// any other part missing still opens.
    ///
    /// # Errors
    ///
    /// Returns an error when `.norms` is corrupt, or when it is missing but
    /// `.lens` or `.fstats` exists: the segment predates `.norms` (written
    /// by v0.13.2 or earlier), and its lengths are no longer read (#1121).
    fn load_norms(&self) -> Result<Arc<NormsReader>> {
        let segment_id = &self.key.segment_id;
        if let Some(reader) = NormsReader::load(self.storage.as_ref(), segment_id)? {
            return Ok(self.store_norms(reader));
        }
        let mut legacy = false;
        for suffix in ["lens", "fstats"] {
            legacy |= self
                .storage
                .try_file_exists(&format!("{segment_id}.{suffix}"))?;
        }
        if legacy {
            return Err(LaurusError::index(format!(
                "Segment {segment_id} stores its field lengths in .lens/.fstats, the format \
                 before .norms (v0.13.2 or earlier). Pre-release format changes do not support \
                 older revisions; rebuild the index."
            )));
        }
        Ok(self.store_norms(NormsReader::empty()))
    }

    fn store_norms(&self, norms: NormsReader) -> Arc<NormsReader> {
        let norms = Arc::new(norms);
        *self.norms.write().unwrap() = Some(Arc::clone(&norms));
        norms
    }

    /// This segment's field-length source, loaded on first use.
    fn norms(&self) -> Result<Arc<NormsReader>> {
        if let Some(norms) = self.norms.read().unwrap().as_ref() {
            return Ok(Arc::clone(norms));
        }
        self.load_norms()
    }

    /// This segment's `.hlo` part (Issue #596), loaded on first use, or
    /// `None` when the segment has none: no field of it stores its tokens,
    /// or it was written before the option existed.
    ///
    /// # Errors
    ///
    /// Returns an error when the part is corrupt.
    fn highlight_offsets(&self) -> Result<Option<Arc<HighlightOffsetsReader>>> {
        if let Some(loaded) = self.highlight_offsets.read().unwrap().as_ref() {
            return Ok(loaded.clone());
        }
        let loaded = HighlightOffsetsReader::load(self.storage.as_ref(), &self.key.segment_id)?
            .map(Arc::new);
        *self.highlight_offsets.write().unwrap() = Some(loaded.clone());
        Ok(loaded)
    }

    /// This segment's `.rdg` part (Issue #2019), loaded on first use, or
    /// `None` when the segment has none: no field of it records readings.
    ///
    /// # Errors
    ///
    /// Returns an error when the part is corrupt.
    fn readings(&self) -> Result<Option<Arc<ReadingsReader>>> {
        if let Some(loaded) = self.readings.read().unwrap().as_ref() {
            return Ok(loaded.clone());
        }
        let loaded =
            ReadingsReader::load(self.storage.as_ref(), &self.key.segment_id)?.map(Arc::new);
        *self.readings.write().unwrap() = Some(loaded.clone());
        Ok(loaded)
    }

    /// See [`SegmentReader::stored_doc_count`].
    fn stored_doc_count(&self) -> Result<Option<u64>> {
        let docs_file = format!("{}.docs", self.key.segment_id);
        if !self.storage.try_file_exists(&docs_file)? {
            return Ok(None);
        }
        let input = self.storage.open_input(&docs_file)?;
        let mut reader = StructReader::new(input)?;
        Ok(Some(
            crate::lexical::index::structures::stored_fields::StoredFieldsReader::read_doc_count(
                &mut reader,
            )?,
        ))
    }

    /// See [`SegmentReader::get_bkd_tree`].
    fn get_bkd_tree(&self, field: &str) -> Result<Option<Arc<dyn BKDTree>>> {
        // Check cache
        if let Some(tree) = self.bkd_trees.read().unwrap().get(field) {
            return Ok(Some(tree.clone()));
        }

        // Try to open file
        let bkd_file = format!("{}.{}.bkd", self.key.segment_id, field);
        if self.storage.try_file_exists(&bkd_file)? {
            let reader = BKDReader::open(self.storage.clone(), &bkd_file)?;
            let tree: Arc<dyn BKDTree> = Arc::new(reader);

            // Update cache
            self.bkd_trees
                .write()
                .unwrap()
                .insert(field.to_string(), tree.clone());

            return Ok(Some(tree));
        }

        Ok(None)
    }
}

impl SegmentReader {
    /// Return a reference to the segment metadata.
    ///
    /// This is useful for callers that need to inspect segment boundaries
    /// (e.g., `min_doc_id` / `max_doc_id`) without acquiring interior locks.
    pub fn segment_info(&self) -> &SegmentInfo {
        &self.info
    }

    /// Whether `doc_id` is inside this segment's range of ids, the only ids
    /// it can hold. Answered from [`SegmentInfo`] alone, without I/O.
    pub(crate) fn covers(&self, doc_id: u64) -> bool {
        (self.info.min_doc_id..=self.info.max_doc_id).contains(&doc_id)
    }

    /// Open a segment reader (schema-less mode).
    ///
    /// Readers that answer queries or feed a merge should chain
    /// [`Self::with_analyzer`] with the index analyzer so the `.post`-less
    /// scan fallback analyzes stored values like the writer did (Issue
    /// #1196); without it the fallback uses `StandardAnalyzer`.
    pub fn open(info: SegmentInfo, storage: Arc<dyn Storage>) -> Result<Self> {
        Self::open_with_lease(info, storage, None)
    }

    /// [`Self::open`], with the core holding the segment's `lease` (Issue
    /// #1680), for the index's reader cache.
    fn open_with_lease(
        info: SegmentInfo,
        storage: Arc<dyn Storage>,
        lease: Option<Arc<SegmentLease>>,
    ) -> Result<Self> {
        let core = Arc::new(SegmentCore::open(&info, storage, lease)?);
        // Unlike the other parts, `.delmap` is read here rather than on first
        // use (Issue #1265). The deletion checks behind `doc_count` and
        // `has_effective_deletions` cannot return an error, so a lazy load
        // could only hide an unreadable bitmap as "no deletions"; reading it
        // now fails the open instead. It also fixes the deletions for the
        // reader's life, as a snapshot.
        let deleted_docs = Self::read_deleted_ids(&info, core.storage.as_ref())?
            .map(|ids| Self::deleted_docs(&info, ids));
        Ok(Self::with_deletions(info, core, deleted_docs))
    }

    /// A reader of the segment `info` describes over `core`, the same
    /// segment's, with `deleted_docs` as its deletions.
    fn with_deletions(
        info: SegmentInfo,
        core: Arc<SegmentCore>,
        deleted_docs: Option<Arc<DeletedDocs>>,
    ) -> Self {
        debug_assert_eq!(core.key, SegmentKey::of(&info));
        SegmentReader {
            info,
            core,
            deleted_docs,
            // Disabled by default; query readers enable it (Issue #612).
            posting_cache: PostingCache::new(0),
            analyzer: None,
            warned_missing_postings: AtomicBool::new(false),
            live_doc_count: OnceLock::new(),
        }
    }

    /// The parts of the segment its files decide (test hook, Issue #1423).
    #[cfg(test)]
    pub(crate) fn core(&self) -> &Arc<SegmentCore> {
        &self.core
    }

    /// The numeric/geo field names this segment carries BKD trees for
    /// (#554).
    ///
    /// Compound segments answer from the container table; loose segments
    /// scan storage for `{segment_id}.{field}.bkd` files — the enumeration
    /// the merge engine used to do against raw storage, which would find
    /// nothing once the parts moved into a container and silently drop
    /// every point at the first merge.
    ///
    /// # Returns
    ///
    /// The field names, in no particular order.
    ///
    /// # Errors
    ///
    /// Returns an error if listing a loose segment's storage fails.
    pub fn bkd_field_names(&self) -> Result<Vec<String>> {
        self.core.bkd_field_names()
    }

    /// Verify this segment's parts against their checksum footers, one
    /// sequential pass per part (Issue #1214).
    ///
    /// `.post` and every `.bkd` are read by random access, so the checks
    /// made while loading the other parts never reach them. A merge calls
    /// this on each source before copying it, so that corruption is not
    /// carried into the merged segment under a fresh, valid checksum; a
    /// field rebuild calls it too.
    ///
    /// `.dv` (DocValues) is read by random access as well. A merge and a
    /// field rebuild build DocValues again from the stored fields instead of
    /// copying them, so this check is what reports a corrupted `.dv` there
    /// (Issue #1978).
    ///
    /// `strict` is for a segment this binary just wrote: it also covers
    /// `.dict`, `.docs`, `.norms` and `.ids`, and refuses any part without a
    /// footer. Otherwise a part with a legacy trailer passes only while the
    /// rest of its segment has legacy trailers too — one binary writes all of
    /// a segment's parts, so a footed part beside an unfooted one means that
    /// part's footer was damaged. `.dv` must end in a footer either way: a
    /// `.dv` written before its footer is refused with an error that asks
    /// for the index to be rebuilt.
    ///
    /// # Arguments
    ///
    /// * `strict` - Whether the segment was written with footers throughout.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::Index`] naming the first part that fails, and
    /// any error from reading the parts.
    pub fn check_integrity(&self, strict: bool) -> Result<()> {
        self.core.check_integrity(strict)
    }

    /// Enable (or resize) this segment's cache of opened posting lists with a
    /// byte budget (Issue #612). `0` keeps it disabled. Returns `self` for
    /// chaining after [`Self::open`].
    ///
    /// # Arguments
    ///
    /// * `max_bytes` - Soft heap budget for cached posting lists in this segment.
    pub fn with_posting_cache_bytes(mut self, max_bytes: usize) -> Self {
        self.posting_cache = PostingCache::new(max_bytes);
        self
    }

    /// Set the index analyzer the `.post`-less scan fallback analyzes stored
    /// values with (Issue #1196). Pass the same `Arc<dyn Analyzer>` the
    /// writer indexed with — a `PerFieldAnalyzer` is resolved per field, so
    /// custom field analyzers and `_id → KeywordAnalyzer` match the
    /// postings. Returns `self` for chaining after [`Self::open`].
    pub fn with_analyzer(mut self, analyzer: Arc<dyn Analyzer>) -> Self {
        self.analyzer = Some(analyzer);
        self
    }

    /// Whether the `.post`-missing warning has been logged by this reader
    /// instance (test hook for the once-per-segment guard, Issue #1196).
    #[cfg(test)]
    pub(crate) fn has_warned_missing_postings(&self) -> bool {
        self.warned_missing_postings.load(Ordering::Relaxed)
    }

    /// Replace the segment's term dictionary (test hook for dictionaries the
    /// segment load would refuse, Issue #1235). It is the core's, so every
    /// reader sharing the core sees it, and nothing reads `.dict` over it.
    /// The segment's `_id` filter is not rebuilt from it: set the dictionary
    /// before the first `_id` lookup (Issue #550).
    #[cfg(test)]
    pub(crate) fn set_term_dictionary(&self, dictionary: Arc<BlockTermDictionary>) {
        *self.core.term_dictionary.write().unwrap() = Some(dictionary);
    }

    /// Snapshot of this segment's posting-cache hit / miss counters (Issue
    /// #612), of the heap the cache takes and of its budget (Issue #2105).
    pub fn posting_cache_stats(
        &self,
    ) -> crate::lexical::index::inverted::posting_cache::PostingCacheStats {
        self.posting_cache.stats()
    }

    /// Get all document IDs in this segment, deleted ones included.
    pub fn doc_ids(&self) -> Result<Vec<u64>> {
        self.core.ensure_stored_documents()?;
        let docs = self.core.stored_documents.read().unwrap();
        if let Some(ref documents) = *docs {
            Ok(documents.keys().cloned().collect())
        } else {
            Ok(Vec::new())
        }
    }

    /// Deprecated: Use `open()` instead. Schema is no longer required.
    #[deprecated(
        since = "0.2.0",
        note = "Use `open()` instead. Schema is no longer required."
    )]
    pub fn open_with_schema(
        info: SegmentInfo,
        _schema: Arc<()>,
        storage: Arc<dyn Storage>,
    ) -> Result<Self> {
        Self::open(info, storage)
    }

    /// Load the segment data: the term dictionary, the stored documents and
    /// the doc values. The deletion bitmap is already loaded by `open`.
    pub fn load(&mut self) -> Result<()> {
        self.core.load()
    }

    /// A reader of this segment as `info`, a later snapshot's description of
    /// it, has it (Issue #1423).
    ///
    /// The segment's files have not changed, so the new reader shares this
    /// one's [`SegmentCore`] and reads only the `.delmap`, which the writer
    /// rewrites in place as the segment gains deletions. The deletions are
    /// compared by content, because `info` can be unchanged while the bitmap
    /// is not: `deleted_count` counts only the deletions of documents the
    /// segment holds.
    ///
    /// # Arguments
    ///
    /// * `info` - The segment as the later snapshot describes it.
    ///
    /// # Returns
    ///
    /// `None` when this reader already describes the segment as `info` does,
    /// with the same metadata and the same deletions. Otherwise a reader of
    /// `info` with an empty posting cache and no analyzer, as
    /// [`Self::open`] returns one.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::Index`] naming the segment if the `.delmap`
    /// exists but cannot be read or is corrupted.
    pub(crate) fn reopen(&self, info: &SegmentInfo) -> Result<Option<SegmentReader>> {
        debug_assert_eq!(self.core.key, SegmentKey::of(info));
        let ids = Self::read_deleted_ids(info, self.core.storage.as_ref())?;
        let deleted_docs = if ids.as_ref() == self.deleted_docs.as_ref().map(|d| d.ids()) {
            if *info == self.info {
                return Ok(None);
            }
            self.deleted_docs.clone()
        } else {
            ids.map(|ids| Self::deleted_docs(info, ids))
        };
        Ok(Some(Self::with_deletions(
            info.clone(),
            Arc::clone(&self.core),
            deleted_docs,
        )))
    }

    /// Read the ids the segment's deletion bitmap marks deleted.
    ///
    /// # Returns
    ///
    /// `None` when the segment has no deletions, or when its metadata
    /// records deletions but no `.delmap` file exists — a missing bitmap is
    /// not a corrupted one.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::Index`] naming the segment if the `.delmap`
    /// exists but cannot be read or is corrupted, as the merge's
    /// `load_deleted_docs` does.
    fn read_deleted_ids(
        info: &SegmentInfo,
        storage: &dyn Storage,
    ) -> Result<Option<RoaringTreemap>> {
        if !info.has_deletions {
            return Ok(None);
        }
        let bitmap_file = format!("{}.delmap", info.segment_id);
        // A bitmap that cannot be checked is an error, rather than no
        // deletions, which would bring deleted documents back (Issue #1907).
        if !storage.try_file_exists(&bitmap_file)? {
            return Ok(None);
        }
        let mut reader = StructReader::new(storage.open_input(&bitmap_file)?)?;
        let deleted_docs = DeletionBitmap::read_deleted_docs(&mut reader).map_err(|e| {
            LaurusError::index(format!(
                "segment {}: failed to load its deletion bitmap: {e}",
                info.segment_id
            ))
        })?;
        Ok(Some(deleted_docs))
    }

    /// `ids` as the deleted documents of the segment `info` describes.
    fn deleted_docs(info: &SegmentInfo, ids: RoaringTreemap) -> Arc<DeletedDocs> {
        Arc::new(DeletedDocs::new(
            ids,
            info.min_doc_id,
            info.max_doc_id,
            info.doc_count,
        ))
    }

    /// The segment's deleted documents; `None` when it has no deletions.
    fn deletions(&self) -> Option<Arc<DeletedDocs>> {
        self.deleted_docs.clone()
    }

    /// What this segment holds (Issue #1211), resolved once for the segment.
    ///
    /// Most segments answer without I/O: an empty one holds nothing and one
    /// without gaps holds its whole range. Only a segment with gaps reads its
    /// doc-id set — `.ids`, or `.norms` for a segment written before that
    /// part existed — through the segment's own storage (the compound facade
    /// windows the part without copying the container). A set that
    /// disagrees with the segment's recorded count and range is not trusted.
    /// A set the storage cannot open or read now is unknown for this call
    /// only: the next call reads it again (Issue #1909).
    pub(crate) fn membership(&self) -> &Membership {
        self.core.membership()
    }

    /// What this segment holds live, for the document store's merges (Issue
    /// #1798): its range, what it holds and its deletions, all fixed for the
    /// reader's life. A segment with gaps reads its doc-id set here if no
    /// read has yet; if it cannot be read now, the snapshot takes the ids it
    /// holds as unknown (Issue #1909).
    pub(crate) fn liveness(&self) -> SegmentLiveness {
        SegmentLiveness {
            min_doc_id: self.info.min_doc_id,
            max_doc_id: self.info.max_doc_id,
            membership: self.membership().clone(),
            deleted: self.deletions(),
        }
    }

    /// Whether any document this segment holds is deleted (Issue #1211).
    ///
    /// Exact where the live count may only be a bound: a segment whose
    /// membership is unknown reports `true` as soon as its range carries a
    /// bit, so a caller relying on "no deletions" (the count fast path)
    /// never takes a bound for the truth.
    pub(crate) fn has_effective_deletions(&self) -> bool {
        let Some(deleted) = self.deletions() else {
            return false;
        };
        let deleted = deleted.ids();
        let info = &self.info;
        match self.membership() {
            // The held count is only a lower bound here: any bit in range
            // might be a real deletion.
            Membership::Unknown => deleted.range_cardinality(info.min_doc_id..=info.max_doc_id) > 0,
            membership => {
                membership.held_deletions(deleted, info.min_doc_id, info.max_doc_id, info.doc_count)
                    > 0
            }
        }
    }

    /// The ids of the live documents this segment holds, ascending (Issue
    /// #1211): the ids it holds minus its own deletions. A segment of
    /// unknown membership lists its stored documents instead.
    ///
    /// # Errors
    ///
    /// Returns an error if a segment of unknown membership cannot read its
    /// stored documents.
    pub(crate) fn live_doc_ids(&self) -> Result<RoaringTreemap> {
        let info = &self.info;
        let held: RoaringTreemap = match self.membership() {
            Membership::Empty => return Ok(RoaringTreemap::new()),
            Membership::Range => {
                let mut range = RoaringTreemap::new();
                range.insert_range(info.min_doc_id..=info.max_doc_id);
                range
            }
            Membership::Set(ids) => (**ids).clone(),
            Membership::Unknown => self.doc_ids()?.into_iter().collect(),
        };
        Ok(match self.deletions() {
            Some(deleted) => &held - deleted.ids(),
            None => held,
        })
    }

    /// The documents of `filter`, cached for the whole index, that this
    /// segment, the reader's at `position`, holds live (Issue #1743): the set
    /// ∩ [`Self::live_doc_ids`], read in the set (Issue #2128). `None` when the
    /// ids the segment holds are unknown.
    ///
    /// The first call for a filter counts them, and the count is kept with the
    /// set. No copy of what the segment holds is made for it: a filter that
    /// differs on every search is counted on every search.
    pub(crate) fn filter_docs(&self, filter: &CachedFilter, position: usize) -> Option<FilterDocs> {
        let (info, membership) = (&self.info, self.membership());
        let docs = filter.docs();
        let deleted = self.deletions();
        let count = filter.count_in(position, || {
            let held =
                |ids: &RoaringTreemap| membership.held_among(ids, info.min_doc_id, info.max_doc_id);
            // The set has a deleted id when another segment holds it live.
            let gone = match &deleted {
                Some(deleted) => held(&(&**docs & deleted.ids()))?,
                None => 0,
            };
            Some(held(docs)? - gone)
        })?;
        FilterDocs::of_segment(Arc::clone(docs), info, membership, deleted, count)
    }

    /// Check whether a global doc_id is marked as deleted in this segment.
    pub fn is_deleted(&self, doc_id: u64) -> Result<bool> {
        // Hot on the scoring path, which probes deletion status per scored
        // doc (often redundantly, since a posting list drops deleted
        // documents as it decodes each block, Issue #589). The deletions
        // were read by `open`, so this is a lookup with no I/O and no lock.
        Ok(self
            .deleted_docs
            .as_ref()
            .is_some_and(|deleted| deleted.contains(doc_id)))
    }

    /// This segment's DocValues column of `field`, loading the segment's
    /// DocValues on first use; `None` when the segment has no column for
    /// `field`.
    ///
    /// Unlike [`Self::get_doc_value`], deletions are not applied: the column
    /// also holds deleted documents, so the caller checks
    /// [`Self::deletions`] (Issue #1297).
    fn doc_values_column(
        &self,
        field: &str,
    ) -> Result<Option<Arc<crate::lexical::index::structures::doc_values::FieldDocValues>>> {
        if self.core.doc_values.read().unwrap().is_none() {
            self.core.load_doc_values()?;
        }
        match self.core.doc_values.read().unwrap().as_ref() {
            Some(reader) => reader.column(field),
            None => Ok(None),
        }
    }

    /// This segment's compact column of `field`'s points of `dims`
    /// coordinates (Issue #1954), loading the segment's DocValues on first
    /// use; `None` when the segment has no column for `field`, or the
    /// column cannot be made for `dims`. Deletions are not applied.
    fn doc_values_geo_column(
        &self,
        field: &str,
        dims: usize,
    ) -> Result<Option<Arc<crate::lexical::index::structures::doc_values::GeoColumn>>> {
        if self.core.doc_values.read().unwrap().is_none() {
            self.core.load_doc_values()?;
        }
        match self.core.doc_values.read().unwrap().as_ref() {
            Some(reader) => reader.geo_column(field, dims),
            None => Ok(None),
        }
    }

    /// Whether this segment has built `field`'s `doc_id -> value` map, and
    /// its geo column of `dims` coordinates (Issue #1954).
    #[cfg(test)]
    pub(crate) fn doc_values_built(&self, field: &str, dims: usize) -> (bool, bool) {
        match self.core.doc_values.read().unwrap().as_ref() {
            Some(reader) => (
                reader.is_materialized(field),
                reader.has_geo_column(field, dims),
            ),
            None => (false, false),
        }
    }

    /// Add this segment's share of `field`'s point DocValues of `dims`
    /// coordinates to `values` (Issue #1951): its compact column of the
    /// field's points (Issue #1954), its range of ids and its deletions,
    /// when its BKD tree indexes `field`. A segment without a tree for
    /// `field` adds nothing, as a walk of the trees finds none of its
    /// documents.
    ///
    /// Returns `false` when the segment has a tree for `field` but no
    /// column of it: its points can then be found only by the walk.
    ///
    /// # Errors
    ///
    /// Returns an error if the segment's tree or DocValues cannot be read.
    pub(crate) fn add_point_doc_values(
        &self,
        field: &str,
        dims: usize,
        values: &mut crate::lexical::reader::PointDocValues,
    ) -> Result<bool> {
        let Some(tree) = self.get_bkd_tree(field)? else {
            return Ok(true);
        };
        let Some(column) = self.point_column(field, dims)? else {
            return Ok(false);
        };
        // The raw tree's count, deleted documents' points included, as the
        // column holds deleted documents' values.
        let tree_points = tree.value_range(0).map_or(0, |(_, _, points)| points);
        values.push(column, tree_points);
        Ok(true)
    }

    /// This segment's compact column of `field`'s points of `dims`
    /// coordinates, with what tells the documents it holds live; `None` when
    /// it has no such column ([`Self::doc_values_geo_column`]).
    fn point_column(
        &self,
        field: &str,
        dims: usize,
    ) -> Result<Option<crate::lexical::reader::SegmentPointColumn>> {
        let column = self.doc_values_geo_column(field, dims)?;
        Ok(
            column.map(|column| crate::lexical::reader::SegmentPointColumn {
                min_doc_id: self.info.min_doc_id,
                max_doc_id: self.info.max_doc_id,
                column,
                deleted: self.deletions(),
            }),
        )
    }

    /// Add this segment's share of `field`'s points of `dims` coordinates to
    /// `columns` (Issue #2143), whether or not its BKD tree indexes the
    /// field.
    ///
    /// # Errors
    ///
    /// Returns an error if the segment's DocValues cannot be read.
    pub(crate) fn add_point_column(
        &self,
        field: &str,
        dims: usize,
        columns: &mut crate::lexical::reader::PointColumns,
    ) -> Result<()> {
        match self.point_column(field, dims)? {
            Some(column) => columns.push(column),
            None => columns.push_without(self.info.min_doc_id, self.info.max_doc_id),
        }
        Ok(())
    }

    /// Get a DocValues field value for a document.
    pub(crate) fn get_doc_value(&self, field: &str, doc_id: u64) -> Result<Option<FieldValue>> {
        // Mirror `document()`: a soft-deleted doc (e.g. the pre-upsert
        // copy in an older segment) must not surface its stale value
        // through the cross-segment first-hit resolution (#943).
        if self.is_deleted(doc_id)? {
            return Ok(None);
        }

        // Load once, on demand; the cache itself is the load gate (the
        // `loaded` flag is only set by the optional bulk `load()` path,
        // so gating on it re-parsed the whole `.dv` file per call —
        // #943, same class as #995). A missing `.dv` file loads as an
        // empty reader, so misses stay O(1).
        if self.core.doc_values.read().unwrap().is_none() {
            self.core.load_doc_values()?;
        }

        let doc_values = self.core.doc_values.read().unwrap();
        if let Some(reader) = doc_values.as_ref() {
            reader.get_value(field, doc_id)
        } else {
            Ok(None)
        }
    }

    /// Whether this segment's DocValues hold a column for `field`.
    ///
    /// # Errors
    ///
    /// Returns an error if `.dv` exists but cannot be opened or read (Issue
    /// #1905). A merge decides by this whether the merged segment keeps the
    /// field's column, and a search whether to read the field's DocValues,
    /// so neither must take that as a segment without one (Issue #1906).
    pub(crate) fn doc_values_has_field(&self, field: &str) -> Result<bool> {
        // Load on demand so availability is answered correctly even as
        // the first operation on a fresh reader (#943); previously this
        // reported `false` until something else loaded the cache.
        if self.core.doc_values.read().unwrap().is_none() {
            self.core.load_doc_values()?;
        }
        let doc_values = self.core.doc_values.read().unwrap();
        Ok(doc_values
            .as_ref()
            .is_some_and(|reader| reader.has_field(field)))
    }

    /// This segment's field-length source, loaded on first use.
    fn norms(&self) -> Result<Arc<NormsReader>> {
        self.core.norms()
    }

    /// This segment's `.hlo` part (Issue #596), loaded on first use, or
    /// `None` when the segment has none.
    ///
    /// # Errors
    ///
    /// Returns an error when the part is corrupt.
    pub(crate) fn highlight_offsets(&self) -> Result<Option<Arc<HighlightOffsetsReader>>> {
        self.core.highlight_offsets()
    }

    /// This segment's `.rdg` part (Issue #2019), loaded on first use, or
    /// `None` when the segment has none.
    ///
    /// # Errors
    ///
    /// Returns an error when the part is corrupt.
    pub(crate) fn readings(&self) -> Result<Option<Arc<ReadingsReader>>> {
        self.core.readings()
    }

    /// Get field statistics for a specific field.
    pub fn field_stats(&self, field: &str) -> Result<Option<FieldStats>> {
        if self.core.norms.read().unwrap().is_none() {
            self.core.load_norms()?;
        }
        let norms = self.core.norms.read().unwrap();
        Ok(norms.as_ref().and_then(|n| n.field_stats(field)))
    }

    /// Get field length for a specific document and field.
    ///
    /// Uses a fast path with a single `RwLock` acquisition when the
    /// field-length source is already loaded (hot path). Falls back to
    /// loading on the first call (cold path), which requires a second
    /// acquisition.
    ///
    /// # Arguments
    ///
    /// * `doc_id` - The document ID to look up.
    /// * `field` - The field name whose length is requested.
    ///
    /// # Returns
    ///
    /// `Ok(Some(length))` if the document exists and has the field,
    /// `Ok(None)` if the document is deleted or the field is absent.
    pub fn field_length(&self, doc_id: u64, field: &str) -> Result<Option<u32>> {
        if self.is_deleted(doc_id)? {
            return Ok(None);
        }

        // Fast path: try to read with a single lock acquisition.
        let norms = self.core.norms.read().unwrap();
        if let Some(n) = norms.as_ref() {
            return Ok(n.field_length(doc_id, field));
        }
        drop(norms);

        // Cold path: load (one-time), then retry.
        self.core.load_norms()?;
        let norms = self.core.norms.read().unwrap();
        Ok(norms.as_ref().and_then(|n| n.field_length(doc_id, field)))
    }

    /// All field names this segment recorded a length for (#1122).
    ///
    /// Mirrors [`Self::bkd_field_names`]'s role for BKD trees: the merge
    /// engine needs this to reconstruct a length for a field that analyzed
    /// to zero tokens for a given document, which leaves no term postings
    /// and so would otherwise be invisible to a `field_terms`-keyed
    /// enumeration.
    pub(crate) fn norms_field_names(&self) -> Result<Vec<String>> {
        if self.core.norms.read().unwrap().is_none() {
            self.core.load_norms()?;
        }
        let norms = self.core.norms.read().unwrap();
        Ok(norms.as_ref().map(|n| n.field_names()).unwrap_or_default())
    }

    /// Get a document by ID from this segment.
    pub fn document(&self, doc_id: u64) -> Result<Option<Document>> {
        // Load once, on demand; the cache itself is the load gate (the
        // `loaded` flag is only set by the optional bulk `load()` path,
        // so gating on it re-decoded the whole segment per call — #994).
        if self.core.stored_documents.read().unwrap().is_none() {
            self.core.load_stored_documents()?;
        }

        if self.is_deleted(doc_id)? {
            return Ok(None);
        }

        let docs = self.core.stored_documents.read().unwrap();
        if let Some(ref documents) = *docs {
            Ok(documents.get(&doc_id).cloned())
        } else {
            Ok(None)
        }
    }

    /// Fetch a subset of a document's stored fields without cloning
    /// the rest of the [`Document`] map (#410).
    ///
    /// Wide-schema search requests typically retrieve only a handful
    /// of stored fields; the default
    /// [`document()`](Self::document) path clones every field's
    /// `DataValue` — including byte arrays / vector payloads — before
    /// the caller filters them. This method clones only the requested
    /// fields out of the cached in-memory map.
    pub fn document_fields(
        &self,
        doc_id: u64,
        field_names: &[&str],
    ) -> Result<Option<std::collections::HashMap<String, crate::data::DataValue>>> {
        if self.core.stored_documents.read().unwrap().is_none() {
            self.core.load_stored_documents()?;
        }

        if self.is_deleted(doc_id)? {
            return Ok(None);
        }

        let docs = self.core.stored_documents.read().unwrap();
        if let Some(ref documents) = *docs
            && let Some(doc) = documents.get(&doc_id)
        {
            let mut out = std::collections::HashMap::with_capacity(field_names.len());
            for &name in field_names {
                if let Some(value) = doc.fields.get(name) {
                    out.insert(name.to_string(), value.clone());
                }
            }
            return Ok(Some(out));
        }
        Ok(None)
    }

    /// Whether a document's stored fields hold `field`, without cloning any
    /// value (Issue #1872): `None` for a document this segment does not
    /// hold. Unlike [`Self::document_fields`], it answers for a deleted
    /// document too.
    ///
    /// A field rebuild asks it of every document, to find those it has no
    /// stored value to re-derive the field from, together with
    /// [`Self::field_length`], which answers `None` for a deleted document.
    pub(crate) fn has_stored_field(&self, doc_id: u64, field: &str) -> Result<Option<bool>> {
        if self.core.stored_documents.read().unwrap().is_none() {
            self.core.load_stored_documents()?;
        }

        let docs = self.core.stored_documents.read().unwrap();
        Ok(docs
            .as_ref()
            .and_then(|documents| documents.get(&doc_id))
            .map(|doc| doc.fields.contains_key(field)))
    }

    /// This segment's term dictionary, loaded on first use (Issues #1420,
    /// #1423): once loaded, or once the segment has been loaded whole,
    /// `.dict` is not read again.
    ///
    /// # Returns
    ///
    /// `None` when the segment has no `.dict`.
    ///
    /// # Errors
    ///
    /// Returns an error if `.dict` exists but cannot be opened or parsed
    /// (Issue #1905).
    fn loaded_term_dictionary(&self) -> Result<Option<Arc<BlockTermDictionary>>> {
        self.core.loaded_term_dictionary()
    }

    /// The filter over this segment's `_id` keys, built the first time it is
    /// asked for (Issue #550). `None` when the segment has no term
    /// dictionary: it may then hold any key.
    ///
    /// # Errors
    ///
    /// Returns an error if `.dict` exists but cannot be opened or parsed.
    pub(crate) fn id_filter(&self) -> Result<Option<Arc<SegmentIdFilter>>> {
        self.core.id_filter()
    }

    /// Get term information for a field and term.
    pub fn term_info(&self, field: &str, term: &str) -> Result<Option<TermInfo>> {
        self.core.ensure_term_dictionary()?;

        if let Some(ref dict) = *self.core.term_dictionary.read().unwrap() {
            let full_term = term_key(field, term);
            Ok(dict.get(&full_term))
        } else {
            Ok(None)
        }
    }

    /// Return this segment's term dictionary, loading it on demand.
    ///
    /// Exposes the dictionary so the segment merge (Issue #753) can enumerate
    /// every `"field:term"` key, with a cursor over the dictionary's blocks
    /// (Issue #550), and re-read each term's postings through the entry the
    /// cursor decodes, without re-tokenizing.
    /// Returns `None` when the segment has no on-disk term dictionary. A
    /// dictionary already loaded is returned as is (Issue #1423).
    ///
    /// # Errors
    ///
    /// Returns an error if `.dict` exists but cannot be opened or parsed, so
    /// that a merge does not carry a segment over without its terms (Issue
    /// #1905).
    pub fn term_dictionary(&self) -> Result<Option<Arc<BlockTermDictionary>>> {
        self.loaded_term_dictionary()
    }

    /// The number of documents this segment's stored-fields part declares,
    /// read from the `.docs` header only (Issue #1166). `None` when the
    /// segment has no `.docs` part — which is what a merge writes when every
    /// source document was deleted, or a pre-`.docs` legacy segment.
    ///
    /// Unlike [`Self::doc_count`], which reports the segment metadata's own
    /// `doc_count` whenever the segment has no deletions, this reflects what
    /// was actually written.
    ///
    /// # Errors
    ///
    /// Returns an error if the part exists but cannot be opened or its
    /// header is not a supported stored-fields header.
    pub fn stored_doc_count(&self) -> Result<Option<u64>> {
        self.core.stored_doc_count()
    }

    /// Whether this segment has an on-disk term dictionary (Issue #1196).
    ///
    /// A segment without one still answers `postings` through the
    /// stored-document scan, but contributes nothing to `term_info`, so a
    /// reader containing such a segment cannot treat `term_info` as the
    /// authority on which terms exist — see
    /// [`InvertedIndexReader::term_info_is_authoritative`]. A dictionary that
    /// fails to load counts as absent. Asking does not read `.dict` again
    /// once it is loaded (Issue #1423).
    pub fn has_term_dictionary(&self) -> bool {
        self.loaded_term_dictionary()
            .map(|dict| dict.is_some())
            .unwrap_or(false)
    }

    /// Get the posting list for a field and term, with this reader's
    /// deletions applied.
    pub fn postings(&self, field: &str, term: &str) -> Result<Option<Box<dyn PostingIterator>>> {
        self.postings_from(field, term, None)
    }

    /// [`Self::postings`] of a term whose [`TermInfo`] the caller has just
    /// looked up in this segment's dictionary, which is then not looked up a
    /// second time (Issue #550: a lookup scans a block of the dictionary).
    ///
    /// # Arguments
    ///
    /// * `field` - The term's field.
    /// * `term` - The term.
    /// * `term_info` - The term's entry in this segment's dictionary.
    pub(crate) fn postings_with_term_info(
        &self,
        field: &str,
        term: &str,
        term_info: TermInfo,
    ) -> Result<Option<Box<dyn PostingIterator>>> {
        self.postings_from(field, term, Some(term_info))
    }

    /// Append to `out` the ids of the live documents that hold a term, whose
    /// [`TermInfo`] the caller has just looked up in this segment's
    /// dictionary, in ascending order.
    ///
    /// The list is read past the posting cache (Issue #2084): this is for
    /// looking a document up by its id, which reads a list once and only its
    /// doc ids. Caching a list for each id looked up would push the lists of
    /// searches out of the cache.
    ///
    /// # Arguments
    ///
    /// * `field` - The term's field.
    /// * `term` - The term.
    /// * `term_info` - The term's entry in this segment's dictionary.
    /// * `out` - Where the ids go, after those it holds.
    ///
    /// # Errors
    ///
    /// Returns an error if the list cannot be read.
    pub(crate) fn live_doc_ids_with_term_info(
        &self,
        field: &str,
        term: &str,
        term_info: &TermInfo,
        out: &mut Vec<u64>,
    ) -> Result<()> {
        let part = self.core.postings_part()?;
        if matches!(part, PostingsPart::Missing) {
            // `postings` answers from the stored documents (Issue #1196).
            if let Some(mut postings) = self.postings(field, term)? {
                while postings.next()? {
                    out.push(postings.doc_id());
                }
            }
            return Ok(());
        }
        let deleted = self.deleted_docs.as_deref();
        let mut ids = [0u32; BLOCK_LEN];
        self.for_each_block_of_doc_ids(part, field, term, term_info, &mut ids, |ids| {
            out.extend(
                ids.iter()
                    .map(|&id| u64::from(id))
                    .filter(|&id| !deleted.is_some_and(|deleted| deleted.contains(id))),
            );
        })
    }

    /// Call `f` with the doc ids of each block of a term's posting list in
    /// turn, those of deleted documents included. Only the doc ids are
    /// decoded, into `ids`: the frequencies and positions are passed over by
    /// their byte ends (Issue #589). The list is checked against its
    /// dictionary entry and this segment before `f` gets any of it.
    fn for_each_block_of_doc_ids(
        &self,
        part: &PostingsPart,
        field: &str,
        term: &str,
        term_info: &TermInfo,
        ids: &mut [u32; BLOCK_LEN],
        mut f: impl FnMut(&[u32]),
    ) -> Result<()> {
        self.core
            .posting_bytes(part, term_info)
            .and_then(|bytes| PostingBlocks::open(bytes, self.info.doc_count))
            .and_then(|blocks| self.check_posting_list(blocks, field, term, term_info))
            .and_then(|blocks| {
                for b in 0..blocks.block_count() {
                    let len = blocks.decode_block_doc_ids(b, ids)?;
                    f(&ids[..len]);
                }
                Ok(())
            })
            .map_err(|e| self.name_corruption(field, term, e))
    }

    /// The body of [`Self::postings`] and [`Self::postings_with_term_info`]:
    /// `term_info` is looked up in the dictionary when not given.
    fn postings_from(
        &self,
        field: &str,
        term: &str,
        term_info: Option<TermInfo>,
    ) -> Result<Option<Box<dyn PostingIterator>>> {
        let part = self.core.postings_part()?;
        if matches!(part, PostingsPart::Missing) {
            // No postings part: answer from the stored documents. Warn once
            // per reader instance, not per term. The index keeps a segment's
            // reader across commits until the segment's deletions change
            // (Issue #1423), and every index opened builds its own.
            if !self.warned_missing_postings.swap(true, Ordering::Relaxed) {
                log::warn!(
                    "segment {} has no .post file; term queries against it are answered by \
                     scanning its stored documents (Issue #1196)",
                    self.info.segment_id
                );
            }
            return self.scan_documents_for_term(field, term);
        }

        // Posting cache (#612): a repeated `(field, term)` lookup on this
        // segment reader reuses the opened list. The key allocation and the
        // lookup are skipped when the cache is disabled (budget 0), as for
        // merge and test readers.
        let cache_key = self
            .posting_cache
            .is_enabled()
            .then(|| format!("{field}\u{1}{term}"));
        if let Some(key) = &cache_key
            && let Some(cached) = self.posting_cache.get(key)
        {
            return Ok(Some(Box::new(cached.iter())));
        }

        let term_info = match term_info {
            Some(term_info) => term_info,
            None => match self.term_info(field, term)? {
                Some(term_info) => term_info,
                None => return Ok(None),
            },
        };
        let blocks = self
            .core
            .posting_bytes(part, &term_info)
            // Capped by the documents the segment holds, deleted ones
            // included, so a corrupt count is refused before it sizes
            // anything (Issue #1220). Not `self.doc_count()`, which is the
            // live count.
            .and_then(|bytes| PostingBlocks::open(bytes, self.info.doc_count))
            .and_then(|blocks| self.check_posting_list(blocks, field, term, &term_info))
            .map_err(|e| self.name_corruption(field, term, e))?;
        let encoded_heap_bytes = match part {
            PostingsPart::ByRead => blocks.encoded_len(),
            PostingsPart::InPlace(_) | PostingsPart::Missing => 0,
        };
        let list = Arc::new(BlockPostingList::of_segment(
            blocks,
            self.deleted_docs.clone(),
            encoded_heap_bytes,
            Arc::clone(&self.core.name),
        ));
        if let Some(key) = cache_key {
            self.posting_cache.put(key, Arc::clone(&list));
        }
        Ok(Some(Box::new(list.iter())))
    }

    /// Drop the lists this reader's posting cache holds, so that the next
    /// searches open their lists again, as the first searches after a commit
    /// do. For measuring searches whose postings are not cached (Issue #589).
    #[doc(hidden)]
    pub fn clear_posting_cache(&self) {
        self.posting_cache.clear();
    }

    fn name_corruption(&self, field: &str, term: &str, error: LaurusError) -> LaurusError {
        match error {
            LaurusError::Index(msg) => LaurusError::Index(format!(
                "segment {}: {field}:{term}: {msg}",
                self.info.segment_id
            )),
            other => other,
        }
    }

    /// Call `f` with each term of `field` that `automaton` matches, in
    /// ascending order, and a cursor at its key in this segment's dictionary
    /// (Issue #1740). A segment without a dictionary has none.
    ///
    /// Only the terms with the automaton's prefix are visited, through a
    /// cursor over the dictionary's blocks, and no term is copied. `f`
    /// decodes from the cursor what it needs of a term's entry (Issue #550).
    ///
    /// With the automaton's walker, the terms under a prefix it rejects are
    /// passed over unread, and each term is checked from what it shares with
    /// the term checked before it (Issue #1946). A key is compared with the
    /// start of the range only where the front coding does not tell that it
    /// is in range.
    ///
    /// The walk checks the thread's current interrupt at its start, and has
    /// the cursor check it every
    /// [`CHECK_INTERVAL`](crate::engine::interrupt::CHECK_INTERVAL) keys,
    /// visited or passed over, as it moves into the dictionary's blocks
    /// (Issue #1965), so that a search or a suggest stops in a field with
    /// many terms at no cost to the work of a key.
    fn for_each_matching_term(
        &self,
        field: &str,
        automaton: &dyn Automaton,
        mut f: impl FnMut(&str, &TermCursor, &BlockTermDictionary) -> Result<()>,
    ) -> Result<()> {
        let Some(dictionary) = self.loaded_term_dictionary()? else {
            return Ok(());
        };
        let mut start = format!("{field}:");
        let term_at = start.len();
        if let Some(prefix) = automaton.initial_seek_term() {
            start.push_str(&prefix);
        }
        let mut cursor = dictionary.seek(&start)?;
        Self::interrupt_walk(&mut cursor)?;
        let mut walker = automaton.walker();
        let start_len = start.len();
        while let Some(key) = cursor.key() {
            // A key that shares at least `start` with the key before it
            // starts with it too. The key before was either compared with
            // `start` and kept, or shares it, or was passed over by a skip:
            // then this key shares less than the skip's depth with it, so a
            // depth below `start` brings this key to the comparison.
            let shared = cursor.shared();
            if shared < start_len {
                #[cfg(test)]
                test_hooks::record_bound_check();
                if !key.starts_with(&start) {
                    break;
                }
            }
            let term = &key[term_at..];
            let check = match walker.as_deref_mut() {
                // Both keys start with `start`, so they share at least
                // that; the term starts after the field's `term_at` bytes.
                Some(walker) => walker.check(term, shared.max(start_len) - term_at),
                None if automaton.matches(term) => TermCheck::Match,
                None => TermCheck::NoMatch,
            };
            match check {
                TermCheck::Match => {
                    f(term, &cursor, &dictionary)?;
                    cursor.advance()?;
                }
                // Every term with that prefix is rejected too. A longer
                // prefix, which a walker must not tell, is not trusted.
                TermCheck::Dead(len) if len <= term.len() => cursor.skip_prefix(term_at + len)?,
                _ => cursor.advance()?,
            }
        }
        Ok(())
    }

    /// The start of a walk over a field's terms: check the thread's current
    /// interrupt, and hand it to `cursor` to check as it moves into the
    /// dictionary's blocks (Issue #1965). Out of line, so that it leaves the
    /// walk's loop as it was compiled without it.
    #[inline(never)]
    fn interrupt_walk(cursor: &mut TermCursor) -> Result<()> {
        let interrupt = crate::engine::interrupt::Interrupt::current();
        interrupt.check_at(crate::engine::interrupt::Site::Terms)?;
        if !interrupt.is_never() {
            cursor.interrupt_by(interrupt);
        }
        Ok(())
    }

    /// The terms of `field` that `automaton` matches, in ascending order, each
    /// with the number of documents of this segment that hold it, deleted ones
    /// included (Issue #1740).
    pub(crate) fn matching_terms(
        &self,
        field: &str,
        automaton: &dyn Automaton,
    ) -> Result<Vec<(String, u64)>> {
        let mut terms = Vec::new();
        // The frequencies alone: the block-max entries of a term's entry grow
        // with its postings.
        self.for_each_matching_term(field, automaton, |term, cursor, _| {
            terms.push((term.to_string(), cursor.frequencies()?.doc_frequency));
            Ok(())
        })?;
        Ok(terms)
    }

    /// The live documents of this segment that hold a term of `field` that
    /// `automaton` matches (Issue #1740), as a set: [`Self::matching_docs`]
    /// in one form.
    pub(crate) fn docs_of_matching_terms(
        &self,
        field: &str,
        automaton: &dyn Automaton,
    ) -> Result<RoaringTreemap> {
        Ok(self.matching_docs(field, automaton)?.into_treemap())
    }

    /// The live documents of this segment that hold a term of `field` that
    /// `automaton` matches (Issue #1740), as a set while they are few and as
    /// a bit set over the segment's doc ids once the matching terms' doc ids
    /// reach 1/128 of them (Issue #2041; [`MatchingDocsBuilder`]).
    ///
    /// The posting lists are read as far as their doc ids, past the posting
    /// cache: the lists of a broad expansion would push those of other queries
    /// out of it. The deletions taken off are this segment's own, since another
    /// segment may hold a live version of a document that is deleted here
    /// (Issue #1211).
    ///
    /// Each term's list is read whole, so the thread's current interrupt is
    /// checked also before a term's list once the lists read since the last
    /// check hold [`CHECK_INTERVAL`](crate::engine::interrupt::CHECK_INTERVAL)
    /// documents or more, besides the walk's own checks. A segment without a
    /// postings part builds each term's list from all its stored documents, so
    /// there the check comes before every term (Issue #1965), and its
    /// documents are always a set.
    pub(crate) fn matching_docs(
        &self,
        field: &str,
        automaton: &dyn Automaton,
    ) -> Result<MatchingDocs> {
        Ok(self.matching_docs_keeping(field, automaton, 0)?.0)
    }

    /// [`Self::matching_docs`] for a search that only ranks its top hits
    /// (Issue #2045): the posting lists of the [`KEEP_UNREAD`] terms with the
    /// most documents among those with more than [`READ_AT_MOST`] are kept
    /// unread, opened with this segment's deletions, and the other terms'
    /// documents gathered.
    ///
    /// The kept lists are opened through the posting cache, as a term
    /// query's are: a top-k search reads them only as far as its floor lets
    /// it.
    pub(crate) fn blended_matching_docs(
        &self,
        field: &str,
        automaton: &dyn Automaton,
    ) -> Result<BlendedDocs> {
        let (docs, kept) = self.matching_docs_keeping(field, automaton, KEEP_UNREAD)?;
        let mut postings = Vec::with_capacity(kept.len());
        for (term, info) in kept {
            if let Some(list) = self.postings_with_term_info(field, &term, info)? {
                postings.push(list);
            }
        }
        Ok(BlendedDocs {
            docs,
            postings,
            doc_ids: self.info.min_doc_id..=self.info.max_doc_id,
        })
    }

    /// The body of [`Self::matching_docs`] and
    /// [`Self::blended_matching_docs`]: the documents of the matching terms,
    /// gathered, except those of up to `keep` terms with more than
    /// [`READ_AT_MOST`] documents, the most of them, which are given back
    /// unread with their dictionary entries. A term with as many documents as
    /// the fewest kept goes unkept: the terms are compared as the walk meets
    /// them.
    ///
    /// The document frequency is the entry's, which the walk reads to locate
    /// the list in any case.
    fn matching_docs_keeping(
        &self,
        field: &str,
        automaton: &dyn Automaton,
        keep: usize,
    ) -> Result<(MatchingDocs, Vec<(String, TermInfo)>)> {
        let part = self.core.postings_part()?;
        if matches!(part, PostingsPart::Missing) {
            // No postings part: `postings` answers from the stored documents
            // (Issue #1196).
            let mut docs = RoaringTreemap::new();
            self.for_each_matching_term(field, automaton, |term, _, _| {
                // Each term's list is built by analyzing every stored document,
                // so a check before each costs nothing next to it.
                crate::engine::interrupt::Interrupt::check_current(
                    crate::engine::interrupt::Site::Postings,
                )?;
                if let Some(mut postings) = self.postings(field, term)? {
                    while postings.next()? {
                        docs.insert(postings.doc_id());
                    }
                }
                Ok(())
            })?;
            return Ok((MatchingDocs::Sparse(docs), Vec::new()));
        }

        let mut docs = MatchingDocsBuilder::new(self.info.min_doc_id, self.info.max_doc_id);
        let mut unchecked: u64 = 0;
        let mut ids = [0u32; BLOCK_LEN];
        let mut list_ids: Vec<u32> = Vec::new();
        let mut kept: Vec<(String, TermInfo)> = Vec::with_capacity(keep);
        // Gather one term's documents into the builder.
        let mut gather = |term: &str, info: &TermInfo, docs: &mut MatchingDocsBuilder| {
            crate::engine::interrupt::Interrupt::check_current_after(
                crate::engine::interrupt::Site::Postings,
                &mut unchecked,
            )?;
            // The checks refuse a list with an id outside the segment's span
            // before the builder gets it.
            list_ids.clear();
            self.for_each_block_of_doc_ids(part, field, term, info, &mut ids, |ids| {
                list_ids.extend_from_slice(ids);
            })?;
            unchecked += list_ids.len() as u64;
            docs.add_ascending(&list_ids);
            Ok(())
        };
        self.for_each_matching_term(field, automaton, |term, cursor, _| {
            // The whole entry: the list is checked against its block-max
            // entries too.
            let info = cursor.term_info()?;
            if keep == 0 || info.doc_frequency <= READ_AT_MOST {
                return gather(term, &info, &mut docs);
            }
            if kept.len() < keep {
                kept.push((term.to_string(), info));
                return Ok(());
            }
            // Full: the term with the fewest documents of the kept ones and
            // this one is gathered.
            let fewest = kept
                .iter()
                .enumerate()
                .min_by_key(|(_, (_, kept_info))| kept_info.doc_frequency)
                .map_or(0, |(i, _)| i);
            if info.doc_frequency > kept[fewest].1.doc_frequency {
                let (evicted, evicted_info) =
                    std::mem::replace(&mut kept[fewest], (term.to_string(), info));
                gather(&evicted, &evicted_info, &mut docs)
            } else {
                gather(term, &info, &mut docs)
            }
        })?;
        let deletions = self.deletions();
        Ok((docs.build(deletions.as_deref().map(DeletedDocs::ids)), kept))
    }

    /// Check the posting list opened for `field:term` against the dictionary
    /// entry that located it and against this segment (Issue #1235), as far
    /// as can be without decoding a block; the list checks the rest as its
    /// blocks are decoded (Issue #589).
    ///
    /// A list can only check what it says about itself. A list that opens
    /// cleanly can still be another term's, or hold another count, ids
    /// outside the segment, or blocks that end where the dictionary's
    /// block-max entries do not, and would then be served as this term's
    /// postings. Every check holds for a list the writer produced: it
    /// records the term's own list, its byte span and its posting count,
    /// derives the block-max entries from the same postings, and the
    /// segment's id range from the documents it writes. The byte span is
    /// the list's whole extent, which opening checks it fills exactly.
    ///
    /// The scorer finds a document's block as the first block-max entry
    /// whose `last_doc_id` is not below it, and treats a document past the
    /// last entry as unable to score, so entries that end too early, or too
    /// few of them, would skip the term's remaining documents. Empty stays
    /// allowed: the scorer then uses the term-level bound.
    fn check_posting_list(
        &self,
        blocks: PostingBlocks,
        field: &str,
        term: &str,
        term_info: &TermInfo,
    ) -> Result<PostingBlocks> {
        // A dictionary offset that points at another term's list opens
        // cleanly, so the list's own key is compared.
        let key = blocks.term_bytes();
        let own = key
            .strip_prefix(field.as_bytes())
            .and_then(|rest| rest.strip_prefix(b":"))
            == Some(term.as_bytes());
        if !own {
            return Err(LaurusError::index(format!(
                "posting list: the dictionary entry leads to the list of {:?} — segment is \
                 corrupted",
                String::from_utf8_lossy(key)
            )));
        }
        let n = blocks.len();
        if n as u64 != term_info.doc_frequency {
            return Err(LaurusError::index(format!(
                "posting list: holds {n} postings but the dictionary declares {} documents — \
                 segment is corrupted",
                term_info.doc_frequency
            )));
        }
        let block_last: Vec<u64> = term_info
            .block_max
            .iter()
            .map(|entry| entry.last_doc_id)
            .collect();
        blocks.check_against(self.info.min_doc_id, self.info.max_doc_id, &block_last)
    }

    /// Answer a term query from the stored documents when this segment has
    /// no `.post` file (the only condition under which [`Self::postings`]
    /// calls this). The writer always emits the postings part and compound
    /// segments are the default, so the path is reached only for a loose
    /// segment whose `.post` was lost or a pre-compound stored-only segment
    /// — and, through the merge engine's replay, for carrying such a
    /// segment's terms into a merged segment.
    ///
    /// Every stored value is re-analyzed with the writer's own
    /// `analyze_field_value` (Issue #1194), so each `DataValue` variant —
    /// `Text`, a multi-valued `TextArray` with its position-increment gap,
    /// `Bool` / `BoolArray` as `"true"` / `"false"`, numeric and datetime
    /// terms — yields exactly the terms and positions its postings would
    /// have carried. The analyzer is the one chained through
    /// [`Self::with_analyzer`] — the index analyzer, so a `PerFieldAnalyzer`
    /// resolves per field and `_id` is analyzed as a keyword (Issue #1196) —
    /// or `StandardAnalyzer` for a reader opened without one.
    ///
    /// Remaining limitations, because the segment reader is schema-less:
    /// the position gap is `position_increment_gap_for(None)` rather than
    /// the field's own, `indexed: false` cannot be honoured, the result is
    /// not cached (a phrase query rescans once per term), scores are zero
    /// without a `.dict`, and prefix / wildcard / fuzzy / regexp queries —
    /// which expand through dictionary enumeration — never see the scanned
    /// terms.
    fn scan_documents_for_term(
        &self,
        field: &str,
        term: &str,
    ) -> Result<Option<Box<dyn PostingIterator>>> {
        // Ensure documents are loaded
        if !self.core.loaded.load(Ordering::Acquire) {
            // Load documents on-demand
            self.core.load_stored_documents()?;
        }

        let docs = self.core.stored_documents.read().unwrap();

        if let Some(ref documents) = *docs {
            let mut postings = Vec::new();
            let analyzer: Arc<dyn Analyzer> = match &self.analyzer {
                Some(analyzer) => Arc::clone(analyzer),
                None => Arc::new(StandardAnalyzer::new()?),
            };
            let position_increment_gap = super::writer::position_increment_gap_for(None);

            for (doc_id, doc) in documents.iter() {
                if self.is_deleted(*doc_id)? {
                    continue;
                }
                let Some(field_value) = doc.get_field(field) else {
                    continue;
                };

                // Same term derivation as indexing; the BKD points half of
                // the tuple has no meaning for a term lookup.
                let (terms, _points) = super::writer::analyze_field_value(
                    field,
                    field_value,
                    &analyzer,
                    position_increment_gap,
                )?;
                // `AnalyzedTerm::frequency` is a running count per token, so
                // the term frequency is the number of matching entries.
                let positions: Vec<u32> = terms
                    .iter()
                    .filter(|analyzed| analyzed.term == term)
                    .map(|analyzed| analyzed.position)
                    .collect();

                if !positions.is_empty() {
                    postings.push(Posting {
                        doc_id: *doc_id,
                        frequency: positions.len() as u32,
                        positions: Some(positions),
                        weight: 1.0,
                    });
                }
            }

            if postings.is_empty() {
                Ok(None)
            } else {
                Ok(Some(Box::new(InvertedIndexPostingIterator::with_blocks(
                    postings, 64,
                ))))
            }
        } else {
            Ok(None)
        }
    }

    /// Get the number of live documents in this segment.
    ///
    /// The documents the segment holds minus the deleted ones (Issue #1211).
    /// It used to be the bitmap's `live_count`, the id-range width minus the
    /// deletions, which over-counts a segment with gaps in its range (a merge
    /// drops deleted documents) — skewing BM25's N, and satisfying the count
    /// fast path's "no deletions" test while deletions existed.
    ///
    /// When the segment's membership is unknown, the value is an upper bound
    /// that never under-counts: at most `width − doc_count` bits can sit on
    /// ids the segment does not hold, so at least `bits − gaps` deletions are
    /// real. Computed once per reader, except while the segment's doc-id set
    /// cannot be read: the bound is answered then, not kept, and a later call
    /// counts again (Issue #1909).
    pub fn doc_count(&self) -> u64 {
        if let Some(count) = self.live_doc_count.get() {
            return *count;
        }
        let info = &self.info;
        let Some(deleted_docs) = self.deletions() else {
            return *self.live_doc_count.get_or_init(|| info.doc_count);
        };
        let deleted = self.membership().held_deletions(
            deleted_docs.ids(),
            info.min_doc_id,
            info.max_doc_id,
            info.doc_count,
        );
        let count = info.doc_count.saturating_sub(deleted);
        if self.core.membership_is_settled() {
            return *self.live_doc_count.get_or_init(|| count);
        }
        count
    }

    /// Get BKD Tree for a field, loading it if necessary.
    pub fn get_bkd_tree(&self, field: &str) -> Result<Option<Arc<dyn BKDTree>>> {
        self.core.get_bkd_tree(field)
    }

    /// Return this segment's BKD tree wrapped in a deletion filter that
    /// drops hits whose doc-id is recorded in the segment's deletion
    /// bitmap.
    ///
    /// Used by the per-segment fanout path
    /// ([`super::per_segment_view::PerSegmentReaderView`]) where the
    /// caller only sees one segment at a time, so the cross-segment
    /// snapshot built by [`InvertedIndexReader::get_bkd_tree`] is not
    /// applicable. Without per-segment filtering here, the fanout
    /// path would either drop every BKD hit (when the wrapper falls
    /// back to the trait default returning `None`) or resurrect
    /// soft-deleted hits — re-introducing the #400 ghost-hit
    /// regression on top of the #480 fanout-path failure.
    ///
    /// # Arguments
    ///
    /// * `field` - The field name whose per-segment BKD tree to return.
    ///
    /// # Returns
    ///
    /// `Ok(None)` if this segment has no BKD entries for `field`,
    /// `Ok(Some(...))` otherwise. The returned tree is wrapped in
    /// [`DeletionFilteringBKDTree`] only when the segment carries
    /// recorded deletions; otherwise the raw tree is returned with
    /// zero overhead.
    pub(crate) fn get_filtered_bkd_tree(&self, field: &str) -> Result<Option<Arc<dyn BKDTree>>> {
        let Some(tree) = self.get_bkd_tree(field)? else {
            return Ok(None);
        };
        // No bitmap — no deletions, or a `.delmap` that `open` found missing
        // — forwards the raw tree.
        let Some(deleted) = self.deletions() else {
            return Ok(Some(tree));
        };
        let snapshot = Arc::new(DeletionSnapshot {
            bitmaps: vec![(self.info.min_doc_id, self.info.max_doc_id, deleted)],
        });
        Ok(Some(Arc::new(DeletionFilteringBKDTree {
            inner: tree,
            snapshot,
        })))
    }
}

#[derive(Debug)]
struct MultiSegmentBKDTree {
    trees: Vec<Arc<dyn BKDTree>>,
}

impl BKDTree for MultiSegmentBKDTree {
    /// Forward the visitor to every per-segment tree in order. The visitor
    /// accumulates hits across segments; the trait's default
    /// `range_search` then sorts and dedups the combined output.
    fn intersect(
        &self,
        visitor: &mut dyn crate::lexical::index::structures::visitor::IntersectVisitor,
    ) -> Result<()> {
        for tree in &self.trees {
            tree.intersect(visitor)?;
        }
        Ok(())
    }

    /// The sum of the segments' estimates (Issue #1951), or `None` when one
    /// of them cannot tell.
    fn estimate_point_count(
        &self,
        relate: &dyn Fn(&[f64], &[f64]) -> crate::lexical::index::structures::visitor::CellRelation,
    ) -> Result<Option<u64>> {
        let mut estimate = 0_u64;
        for tree in &self.trees {
            let Some(points) = tree.estimate_point_count(relate)? else {
                return Ok(None);
            };
            estimate = estimate.saturating_add(points);
        }
        Ok(Some(estimate))
    }

    /// The leaves of all the segments, nearest first over all of them (Issue
    /// #2142), so that the nearest points of an index are found in the few
    /// segments that hold them.
    fn nearest_leaves<'a>(
        &'a self,
        dims: usize,
        distance: &'a CellDistance<'a>,
    ) -> Result<Box<dyn NearestLeaves + 'a>> {
        let mut segments = BinaryHeap::with_capacity(self.trees.len());
        for (slot, tree) in self.trees.iter().enumerate() {
            let leaves = tree.nearest_leaves(dims, distance)?;
            if let Some(bound) = leaves.bound() {
                segments.push(SegmentLeaves {
                    bound,
                    slot,
                    leaves,
                });
            }
        }
        Ok(Box::new(MultiSegmentLeaves { segments }))
    }
}

/// The [`NearestLeaves`] of a [`MultiSegmentBKDTree`] (Issue #2142).
struct MultiSegmentLeaves<'a> {
    /// The segments with points left to read, the one with the nearest cell
    /// on top.
    segments: BinaryHeap<SegmentLeaves<'a>>,
}

/// The leaves of one segment of a [`MultiSegmentLeaves`].
struct SegmentLeaves<'a> {
    /// The leaves' [`bound`](NearestLeaves::bound).
    bound: f64,
    /// The segment's place in the index, which decides between two segments
    /// of the same bound.
    slot: usize,
    leaves: Box<dyn NearestLeaves + 'a>,
}

impl Ord for SegmentLeaves<'_> {
    /// The segment with the nearest cell is the greatest, for a max-heap.
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .bound
            .total_cmp(&self.bound)
            .then_with(|| other.slot.cmp(&self.slot))
    }
}

impl PartialOrd for SegmentLeaves<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for SegmentLeaves<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for SegmentLeaves<'_> {}

impl NearestLeaves for MultiSegmentLeaves<'_> {
    fn bound(&self) -> Option<f64> {
        self.segments.peek().map(|segment| segment.bound)
    }

    fn advance(&mut self, visit: &mut dyn FnMut(u64, &[f64])) -> Result<()> {
        let Some(mut nearest) = self.segments.peek_mut() else {
            return Ok(());
        };
        nearest.leaves.advance(visit)?;
        match nearest.leaves.bound() {
            Some(bound) => nearest.bound = bound,
            None => {
                PeekMut::pop(nearest);
            }
        }
        Ok(())
    }
}

/// Lock-free snapshot of every segment deletion bitmap that has any
/// recorded deletions, captured at the time
/// [`InvertedIndexReader::get_bkd_tree`] returns the wrapper. Lookups
/// take no locks, fall through quickly for segments whose `(min, max)`
/// doc-id window does not contain the queried id, and short-circuit
/// to a no-op when no segment has deletions at all.
#[derive(Debug, Clone)]
struct DeletionSnapshot {
    /// `(min_doc_id, max_doc_id, deleted)` for each segment that has
    /// any recorded deletion. Segments with no deletions are not
    /// stored — they cannot contribute hits.
    bitmaps: Vec<(u64, u64, Arc<DeletedDocs>)>,
}

impl DeletionSnapshot {
    /// `true` when no segment in the reader has any deletion. The BKD
    /// wrapper checks this first and avoids wrapping the visitor at
    /// all in the common (no-deletions) case.
    #[inline]
    fn is_empty(&self) -> bool {
        self.bitmaps.is_empty()
    }

    /// Lock-free deletion check. Doc-ids outside any segment's
    /// `(min, max)` window are dispatched in O(num_segments_with_deletions)
    /// without touching the bitmap.
    #[inline]
    fn is_deleted(&self, doc_id: u64) -> bool {
        for (min, max, deleted) in &self.bitmaps {
            if doc_id >= *min && doc_id <= *max && deleted.contains(doc_id) {
                return true;
            }
        }
        false
    }
}

/// `BKDTree` decorator that drops doc-id hits whose underlying document
/// has been soft-deleted.
///
/// Why this layer exists: a `BKDTree` is a primitive over flat point /
/// doc-id buffers and does **not** know about per-segment deletion
/// bitmaps. A `delete_documents(_id)` followed by `commit()` records
/// the deletion in the segment's bitmap but the BKD entry survives in
/// the tree until the next merge — so without this decorator a
/// subsequent `range_search` / `intersect` would surface "ghost" hits
/// for deleted docs (manifesting as stale ids in the geo / geo3d /
/// numeric range query paths). Wrapping every tree returned by
/// [`InvertedIndexReader::get_bkd_tree`] makes every BKD-backed query
/// filter soft-deletes uniformly without per-query glue.
///
/// Performance: the snapshot is captured **once** when the wrapper is
/// constructed, so per-hit checks are lock-free vector lookups. When
/// no segment has any deletion, [`BKDTree::intersect`] forwards
/// verbatim and pays no overhead at all.
struct DeletionFilteringBKDTree {
    inner: Arc<dyn BKDTree>,
    snapshot: Arc<DeletionSnapshot>,
}

impl std::fmt::Debug for DeletionFilteringBKDTree {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeletionFilteringBKDTree")
            .field("inner", &self.inner)
            .field(
                "snapshot_segments_with_deletions",
                &self.snapshot.bitmaps.len(),
            )
            .finish()
    }
}

impl BKDTree for DeletionFilteringBKDTree {
    fn intersect(
        &self,
        visitor: &mut dyn crate::lexical::index::structures::visitor::IntersectVisitor,
    ) -> Result<()> {
        // Common case: no segment has any deletion. Skip wrapping
        // entirely so the inner BKD tree gets the user's visitor
        // verbatim and we pay zero overhead.
        if self.snapshot.is_empty() {
            return self.inner.intersect(visitor);
        }
        let mut wrapped = DeletionFilteringVisitor {
            inner: visitor,
            snapshot: &self.snapshot,
        };
        self.inner.intersect(&mut wrapped)
    }

    /// The inner tree's estimate (Issue #1951), which counts the points of
    /// deleted documents too, as the trait allows.
    fn estimate_point_count(
        &self,
        relate: &dyn Fn(&[f64], &[f64]) -> crate::lexical::index::structures::visitor::CellRelation,
    ) -> Result<Option<u64>> {
        self.inner.estimate_point_count(relate)
    }

    /// The inner tree's leaves, without the points of deleted documents
    /// (Issue #2142).
    fn nearest_leaves<'a>(
        &'a self,
        dims: usize,
        distance: &'a CellDistance<'a>,
    ) -> Result<Box<dyn NearestLeaves + 'a>> {
        let inner = self.inner.nearest_leaves(dims, distance)?;
        if self.snapshot.is_empty() {
            return Ok(inner);
        }
        Ok(Box::new(LiveLeaves {
            inner,
            snapshot: &self.snapshot,
        }))
    }
}

/// [`NearestLeaves`] decorator that drops the points of the documents that
/// the snapshot marks as deleted (Issue #2142).
struct LiveLeaves<'a> {
    inner: Box<dyn NearestLeaves + 'a>,
    snapshot: &'a DeletionSnapshot,
}

impl NearestLeaves for LiveLeaves<'_> {
    fn bound(&self) -> Option<f64> {
        self.inner.bound()
    }

    fn advance(&mut self, visit: &mut dyn FnMut(u64, &[f64])) -> Result<()> {
        let snapshot = self.snapshot;
        self.inner.advance(&mut |doc_id, point| {
            if !snapshot.is_deleted(doc_id) {
                visit(doc_id, point);
            }
        })
    }
}

/// `IntersectVisitor` decorator that drops `visit` / `visit_inside`
/// callbacks for doc-ids that the snapshot marks as deleted.
struct DeletionFilteringVisitor<'a> {
    inner: &'a mut dyn crate::lexical::index::structures::visitor::IntersectVisitor,
    snapshot: &'a DeletionSnapshot,
}

impl crate::lexical::index::structures::visitor::IntersectVisitor for DeletionFilteringVisitor<'_> {
    fn compare(
        &self,
        cell: &crate::lexical::index::structures::aabb::AABB,
    ) -> crate::lexical::index::structures::visitor::CellRelation {
        // Subtree pruning is purely a geometry decision — deletions do
        // not change cell extents, so we forward verbatim.
        self.inner.compare(cell)
    }

    fn visit_inside(&mut self, doc_id: u64) {
        if !self.snapshot.is_deleted(doc_id) {
            self.inner.visit_inside(doc_id);
        }
    }

    fn visit(&mut self, doc_id: u64, point: &[f64]) {
        if !self.snapshot.is_deleted(doc_id) {
            self.inner.visit(doc_id, point);
        }
    }
}

/// The heap bytes that caching `info`, shared, for `key` takes: the key, and
/// the reference counts, the struct and the block-max data of the entry.
fn term_heap_bytes(key: &str, info: &TermInfo) -> usize {
    key.len()
        + 2 * std::mem::size_of::<usize>()
        + std::mem::size_of::<TermInfo>()
        + info.block_max.capacity() * std::mem::size_of::<BlockMax>()
}

/// Cache manager for efficient data access.
#[derive(Debug)]
pub struct CacheManager {
    /// Term information cache — a proper LRU (Issue #593), bounded by the heap
    /// bytes of its entries (Issue #2095).
    ///
    /// Keyed by `"field:term"`, valued by `Arc<TermInfo>` so a hit is a
    /// refcount bump shared with the caller rather than a deep clone of the
    /// `block_max` vector. A `Mutex` (not `RwLock`) guards it because
    /// [`ByteLru::get`] takes `&mut self` to update recency.
    term_cache: Mutex<ByteLru<Box<str>, Arc<TermInfo>>>,

    /// The budget of `term_cache`, in bytes.
    memory_limit: usize,

    /// Cache statistics.
    cache_hits: AtomicUsize,
    cache_misses: AtomicUsize,
}

impl CacheManager {
    /// Create a new cache manager.
    ///
    /// The term cache starts empty and grows with the entries it holds; none
    /// of the budget is reserved up front (Issue #1431), so building a reader
    /// costs the same for any budget.
    ///
    /// # Arguments
    ///
    /// * `memory_limit` - The budget in heap bytes. With `0`, nothing is
    ///   cached.
    pub fn new(memory_limit: usize) -> Self {
        CacheManager {
            term_cache: Mutex::new(ByteLru::new(memory_limit)),
            memory_limit,
            cache_hits: AtomicUsize::new(0),
            cache_misses: AtomicUsize::new(0),
        }
    }

    /// Get term information from cache, bumping its recency on a hit.
    ///
    /// Returns a shared `Arc<TermInfo>` (refcount bump) on a hit, or `None` on
    /// a miss. Records the lookup in the hit / miss statistics.
    pub fn get_term_info(&self, key: &str) -> Option<Arc<TermInfo>> {
        let hit = self.term_cache.lock().get(key).cloned();
        if hit.is_some() {
            self.cache_hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.cache_misses.fetch_add(1, Ordering::Relaxed);
        }
        hit
    }

    /// Cache term information. The least recently used entries are evicted
    /// until the cache is back within its budget (Issue #593 — replaced the
    /// previous random ~25% eviction). Information larger than the whole
    /// budget is not cached.
    pub fn cache_term_info(&self, key: String, info: TermInfo) {
        let key = key.into_boxed_str();
        let bytes = term_heap_bytes(&key, &info);
        // Freed when this returns, without the lock.
        let _evicted = self.term_cache.lock().put(key, Arc::new(info), bytes);
    }

    /// Get cache statistics.
    pub fn stats(&self) -> CacheStats {
        CacheStats {
            hits: self.cache_hits.load(Ordering::Relaxed),
            misses: self.cache_misses.load(Ordering::Relaxed),
            memory_usage: self.term_cache.lock().bytes(),
            memory_limit: self.memory_limit,
        }
    }
}

/// Cache performance statistics.
#[derive(Debug, Clone)]
pub struct CacheStats {
    /// Number of cache hits.
    pub hits: usize,

    /// Number of cache misses.
    pub misses: usize,

    /// The heap bytes the cached entries are accounted at (Issue #2095): what
    /// they take, or somewhat more, since the cache's index is counted at the
    /// emptiest it gets.
    pub memory_usage: usize,

    /// The budget that `memory_usage` stays within, in bytes.
    pub memory_limit: usize,
}

impl CacheStats {
    /// Calculate hit ratio.
    pub fn hit_ratio(&self) -> f64 {
        if self.hits + self.misses == 0 {
            0.0
        } else {
            self.hits as f64 / (self.hits + self.misses) as f64
        }
    }
}

/// Advanced index reader with multi-segment support (schema-less mode).
#[derive(Debug, Clone)]
pub struct InvertedIndexReader {
    /// Segment readers.
    segment_readers: Vec<Arc<RwLock<SegmentReader>>>,

    /// Segment metadata cached at construction time.
    ///
    /// Stored separately so that doc_id range checks can be performed
    /// without acquiring the per-segment `RwLock`.
    segment_infos: Vec<SegmentInfo>,

    /// Cache manager.
    cache_manager: Arc<CacheManager>,

    /// Snapshot-scoped query / filter result cache (Issue #578).
    ///
    /// `Arc` so that `#[derive(Clone)]` shares a single cache across clones of
    /// this reader rather than deep-cloning an empty one. The cache is bound to
    /// this reader's snapshot and is dropped when a new reader is built after a
    /// commit / optimize / refresh.
    query_cache: Arc<QueryFilterCache>,

    /// Reader configuration.
    config: InvertedIndexReaderConfig,

    /// Whether the reader is closed.
    closed: Arc<AtomicBool>,

    /// Total document count across all segments.
    total_doc_count: u64,

    /// Live document count summed over the segments, computed once per
    /// reader (Issue #1211). `Arc` so clones share it.
    live_doc_count: Arc<OnceLock<u64>>,

    /// Lazily computed: does every segment have a term dictionary, so that
    /// `term_info` / `term_doc_freq` account for every document (Issue
    /// #1196)? Filled on first use — the first `is_empty` of a search
    /// already loads every segment's `.dict`, so this costs no extra I/O —
    /// and shared by clones like the other snapshot-scoped state.
    term_info_complete: Arc<OnceLock<bool>>,

    /// Every segment's term dictionary, in segment order, collected on the
    /// first [`Self::live_doc_ids_for_term`] (Issue #1420); the inner `None`
    /// when some segment has none. Holding the `Arc`s lets a lookup probe
    /// each dictionary without taking the segment's locks.
    term_dictionaries: Arc<OnceLock<Option<Vec<Arc<BlockTermDictionary>>>>>,

    /// Every segment's filter over its `_id` keys, in segment order,
    /// collected on the first `_id` lookup that reaches the segments (Issue
    /// #550); the inner `None` when some segment has no term dictionary.
    /// Holding the `Arc`s lets a lookup probe each filter without taking
    /// the segment's locks.
    segment_id_filters: Arc<OnceLock<Option<Vec<Arc<SegmentIdFilter>>>>>,

    /// The index's filter over committed `_id` keys, if this reader was
    /// built by the index (Issue #1420); see [`Self::with_id_filter`].
    id_filter: Option<Arc<CommittedIdFilter>>,

    /// The filter generation this reader's segments were last covered at,
    /// 0 for never. Shared by clones like the other snapshot-scoped state.
    id_filter_generation: Arc<AtomicU64>,
}

impl InvertedIndexReader {
    /// Which doc ids this reader's segments hold live, for the document
    /// store's merges (Issue #1798). The snapshot holds no segment reader.
    pub(crate) fn liveness(&self) -> LexicalLiveness {
        LexicalLiveness::new(
            self.segment_readers
                .iter()
                .map(|segment| segment.read().unwrap().liveness())
                .collect(),
        )
    }

    /// Whether `term_info` and `term_doc_freq` reflect every document in this
    /// reader (Issue #1196).
    ///
    /// `false` when some segment has no term dictionary: its documents are
    /// still reachable through `postings` (the stored-document scan) but are
    /// absent from the dictionaries, so "the term has no entry" no longer
    /// means "the term matches nothing". `TermQuery::is_empty` and the
    /// `count` fast path consult this before trusting the dictionary.
    /// Vacuously `true` for a reader with no segments.
    ///
    /// The answer is kept for the reader's life once every segment's
    /// dictionary has loaded or one is known to be absent. A `.dict` that
    /// fails to load answers `false` without being kept, as the reader's
    /// collection of the segments' dictionaries keeps nothing then: the
    /// search takes the path that reads `.dict` again and returns its error,
    /// and a later call asks again, so the fast paths come back once it loads
    /// (Issue #1906).
    pub fn term_info_is_authoritative(&self) -> bool {
        if let Some(&complete) = self.term_info_complete.get() {
            return complete;
        }
        let mut unread = false;
        for segment in &self.segment_readers {
            match segment.read().unwrap().loaded_term_dictionary() {
                Ok(Some(_)) => {}
                Ok(None) => {
                    let _ = self.term_info_complete.set(false);
                    return false;
                }
                Err(_) => unread = true,
            }
        }
        if unread {
            return false;
        }
        let _ = self.term_info_complete.set(true);
        true
    }

    /// Create a new advanced index reader (schema-less mode).
    ///
    /// Opens every segment anew; see `Self::with_segment_cache` for the
    /// reader an index builds after a commit.
    pub fn new(
        segments: Vec<SegmentInfo>,
        storage: Arc<dyn Storage>,
        config: InvertedIndexReaderConfig,
    ) -> Result<Self> {
        let segment_readers = segments
            .iter()
            .map(|info| {
                Self::configured(SegmentReader::open(info.clone(), storage.clone())?, &config)
            })
            .collect::<Result<Vec<_>>>()?;
        Self::share_posting_budget(&config, &segments, &segment_readers);
        Ok(Self::from_segment_readers(
            segments,
            segment_readers,
            config,
        ))
    }

    /// Like [`Self::new`], for the segments `snapshot` lists, reusing the
    /// segment readers `cache` holds from the readers built before (Issue
    /// #1423).
    ///
    /// A segment whose metadata and deletions are unchanged keeps its reader,
    /// with everything it has loaded and its posting cache. A segment whose
    /// deletions changed gets a new reader over the same
    /// [`SegmentCore`], so it reads only its `.delmap`. Any other segment is
    /// opened. A reader built earlier keeps its own segment readers, so it
    /// still sees exactly its snapshot, and every core opened here holds the
    /// segment's lease, so a merge that replaces the segment leaves its files
    /// until the last such reader is dropped (Issue #1680) and the index's
    /// writer side then deletes them (Issue #1848).
    ///
    /// The cached readers were configured by an earlier call, so every call
    /// with one `cache` must pass the same `config`, as the index's
    /// `reader()` does. Only the budgets of their posting caches are set
    /// anew, for the segments there are now (Issue #2105): under the lock of
    /// `cache`, so that the reader of the newest snapshot has the last word.
    ///
    /// # Arguments
    ///
    /// * `storage` - The index's storage.
    /// * `config` - Reader configuration.
    /// * `cache` - The segment readers of the reader built before.
    /// * `snapshot` - Lists the segments to read. Called with `cache` locked.
    ///
    /// # Errors
    ///
    /// Returns an error if `snapshot` fails, or if a segment cannot be opened
    /// or its `.delmap` read. `cache` then keeps the readers it held.
    pub(crate) fn with_segment_cache(
        storage: Arc<dyn Storage>,
        config: InvertedIndexReaderConfig,
        cache: &SegmentReaderCache,
        snapshot: impl FnOnce() -> Result<Vec<SegmentInfo>>,
    ) -> Result<Self> {
        let (segments, segment_readers) = cache.build(
            snapshot,
            |info, cached, lease| {
                let reader = match cached {
                    Some(cached) => match cached.read().unwrap().reopen(info)? {
                        None => return Ok(Arc::clone(cached)),
                        Some(reader) => reader,
                    },
                    None => SegmentReader::open_with_lease(
                        info.clone(),
                        storage.clone(),
                        Some(lease()),
                    )?,
                };
                Self::configured(reader, &config)
            },
            |segments, readers| Self::share_posting_budget(&config, segments, readers),
        )?;
        Ok(Self::from_segment_readers(
            segments,
            segment_readers,
            config,
        ))
    }

    /// Give the posting cache of each of `readers`, one per entry of
    /// `segments`, its part of the budget of `config` (Issue #2105). A cache
    /// keeps what fits in its part.
    fn share_posting_budget(
        config: &InvertedIndexReaderConfig,
        segments: &[SegmentInfo],
        readers: &[Arc<RwLock<SegmentReader>>],
    ) {
        let doc_counts: Vec<u64> = segments.iter().map(|info| info.doc_count).collect();
        let parts = config.cache_budget().posting_parts(&doc_counts);
        for (reader, part) in readers.iter().zip(parts) {
            reader.read().unwrap().posting_cache.resize(part);
        }
    }

    /// `reader` set up for a reader with `config`, ready to share once
    /// [`Self::share_posting_budget`] has sized its posting cache.
    fn configured(
        reader: SegmentReader,
        config: &InvertedIndexReaderConfig,
    ) -> Result<Arc<RwLock<SegmentReader>>> {
        let mut reader = reader
            // The per-segment posting cache (Issue #612). The budget here is
            // that of all the segments, which says whether there are caches.
            .with_posting_cache_bytes(config.cache_budget().postings)
            // The `.post`-less scan fallback must analyze like the
            // writer did (Issue #1196); the per-segment fanout shares
            // these same readers, so this covers every query path.
            .with_analyzer(config.analyzer.clone());
        if config.preload_segments {
            reader.load()?;
        }
        Ok(Arc::new(RwLock::new(reader)))
    }

    /// A reader over `segment_readers`, one per entry of `segments`.
    fn from_segment_readers(
        segments: Vec<SegmentInfo>,
        segment_readers: Vec<Arc<RwLock<SegmentReader>>>,
        config: InvertedIndexReaderConfig,
    ) -> Self {
        let total_doc_count = segments.iter().map(|info| info.doc_count).sum();
        let query_cache = QueryFilterCache::new(config.max_filter_cache_memory)
            .with_segments(segment_readers.len());
        InvertedIndexReader {
            segment_readers,
            segment_infos: segments,
            cache_manager: Arc::new(CacheManager::new(config.cache_budget().term_info)),
            query_cache: Arc::new(query_cache),
            config,
            closed: Arc::new(AtomicBool::new(false)),
            total_doc_count,
            term_info_complete: Arc::new(OnceLock::new()),
            live_doc_count: Arc::new(OnceLock::new()),
            term_dictionaries: Arc::new(OnceLock::new()),
            segment_id_filters: Arc::new(OnceLock::new()),
            id_filter: None,
            id_filter_generation: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Answer `_id` lookups for absent ids from `filter` (Issue #1420).
    ///
    /// The filter is shared by every reader of one index and outlives them:
    /// a reader inserts the keys of its segments the filter has not seen yet
    /// on its first `_id` lookup, so after a commit only the new segments are
    /// read. Without it, an absent id is looked up through every segment's
    /// own `_id` filter (Issue #550) instead of one probe of this one.
    ///
    /// # Arguments
    ///
    /// * `filter` - The index's filter over committed `_id` keys.
    pub(crate) fn with_id_filter(mut self, filter: Arc<CommittedIdFilter>) -> Self {
        self.id_filter = Some(filter);
        self
    }

    /// Get cache statistics.
    pub fn cache_stats(&self) -> CacheStats {
        self.cache_manager.stats()
    }

    /// Snapshot of the query / filter result cache hit / miss counters, and of
    /// the heap it takes (Issue #578).
    ///
    /// The counters count lookups. A search over several segments looks a
    /// filter's set up once, and shares it among its segments; only those that
    /// begin at once may each look it up (Issue #2131).
    pub fn query_cache_stats(
        &self,
    ) -> crate::lexical::index::inverted::query_cache::QueryFilterCacheStats {
        self.query_cache.stats()
    }

    /// The filter of the cached set of `query`, which is the set that
    /// [`Self::matching_doc_ids`] gives, when this reader keeps a query /
    /// filter cache.
    ///
    /// On a miss, the caller that claims the query's key drains the query
    /// over this reader and caches the set. A caller that finds the key
    /// claimed by another, such as another segment of the same fanned-out
    /// search, gets `None` at once, and matches the query itself, instead of
    /// waiting for the set (Issue #1884).
    ///
    /// # Arguments
    ///
    /// * `query` - The query whose matching document set is requested.
    /// * `search` - The sets that the search asking found before, which are
    ///   asked first, and where a set found in the cache is kept for its other
    ///   segments (Issue #2131).
    /// * `on_miss` - What to do when the set is not cached. Only with
    ///   [`OnMiss::Compute`] is it computed.
    ///
    /// # Returns
    ///
    /// `None`, so that the caller matches the query itself instead:
    ///
    /// - when the cache is disabled (a budget of 0): a set would be drained
    ///   and dropped on every call then (Issue #1743);
    /// - when the query's set was found not to fit in the budget, or its key
    ///   alone does not: the set would be dropped too (Issue #2101);
    /// - when another caller is computing the query's set;
    /// - as `on_miss` asks.
    ///
    /// # Errors
    ///
    /// Returns an error if the query cannot be matched.
    pub(crate) fn cached_matching_doc_ids(
        &self,
        query: &dyn Query,
        search: Option<&SearchFilters>,
        on_miss: OnMiss,
    ) -> Result<Option<Arc<CachedFilter>>> {
        use crate::lexical::index::inverted::query_cache::Lookup;

        if !self.query_cache.is_enabled() {
            return Ok(None);
        }
        if on_miss != OnMiss::Compute {
            let most = on_miss == OnMiss::LeaveFew;
            return Ok(self.kept_matching_doc_ids(query, search, most));
        }
        let Some(key) = query.cache_key() else {
            let filter = CachedFilter::new(self.matching_doc_ids(query)?, self.segment_count());
            return Ok(Some(Arc::new(filter)));
        };
        if let Some(filter) = search.and_then(|search| search.get(&key)) {
            return Ok(Some(Arc::clone(filter)));
        }
        let filter = match self.query_cache.lookup_or_claim(&key) {
            Lookup::Hit(filter) => filter,
            Lookup::Claimed(claim) => claim.put(self.drain_matching(query)?),
            Lookup::Unavailable => return Ok(None),
        };
        if let Some(search) = search {
            search.keep(key, Arc::clone(&filter));
        }
        Ok(Some(filter))
    }

    /// [`Self::cached_matching_doc_ids`] with [`OnMiss::Leave`], or, with
    /// `most`, [`OnMiss::LeaveFew`]. A segment that finds the set missing
    /// tells the others of its search, so that they do not take the cache's
    /// lock for it too, and one that finds few documents in it, so that they
    /// do not make its key only to leave it.
    fn kept_matching_doc_ids(
        &self,
        query: &dyn Query,
        search: Option<&SearchFilters>,
        most: bool,
    ) -> Option<Arc<CachedFilter>> {
        use crate::lexical::reader::LexicalIndexReader as _;

        let few = |filter: &CachedFilter| most && filter.docs().len() <= self.doc_count() / 2;
        if most && search.is_some_and(SearchFilters::missed) {
            return None;
        }
        let key = query.cache_key()?;
        let Some(search) = search else {
            return self.query_cache.find(&key).filter(|filter| !few(filter));
        };
        if let Some(filter) = search.get(&key) {
            return Some(Arc::clone(filter));
        }
        if search.missed() {
            return None;
        }
        let Some(filter) = self.query_cache.find(&key) else {
            search.miss();
            return None;
        };
        // The segments match the clause from the set, few documents or not.
        let few = few(&filter);
        if few {
            search.miss();
        }
        search.keep(key, Arc::clone(&filter));
        (!few).then_some(filter)
    }

    /// Return the set of document ids matching `query` within this reader
    /// snapshot, the documents of the whole index, consulting the
    /// snapshot-scoped query / filter cache (Issue
    /// [#578](https://github.com/mosuka/laurus/issues/578)).
    ///
    /// On a cache hit the stored [`RoaringTreemap`] is returned as a refcount
    /// bump. On a miss — or for an uncacheable query, i.e. one whose
    /// [`Query::cache_key`] is `None` — the query's matcher is drained into a
    /// fresh bitmap; cacheable results that fit in the cache's budget are then
    /// stored for reuse. The returned set is **score-independent** and excludes
    /// deleted documents (deletions are filtered at the posting-iterator level,
    /// so a posting-derived matcher never emits them).
    ///
    /// # Arguments
    ///
    /// * `query` - The query whose matching document set is requested.
    ///
    /// # Returns
    ///
    /// An `Arc<RoaringTreemap>` of matching document ids, shared with the cache
    /// when the cache holds it.
    pub fn matching_doc_ids(&self, query: &dyn Query) -> Result<Arc<RoaringTreemap>> {
        if let Some(key) = query.cache_key() {
            if let Some(cached) = self.query_cache.get(&key) {
                return Ok(cached);
            }
            Ok(self.query_cache.put(&key, self.drain_matching(query)?))
        } else {
            Ok(Arc::new(self.drain_matching(query)?))
        }
    }

    /// Drain `query`'s matcher over this reader into a [`RoaringTreemap`].
    fn drain_matching(&self, query: &dyn Query) -> Result<RoaringTreemap> {
        let matcher = query.matcher(self)?;
        crate::lexical::index::inverted::query_cache::drain_matcher(matcher)
    }

    /// Get the analyzer from configuration.
    pub fn analyzer(&self) -> &Arc<dyn Analyzer> {
        &self.config.analyzer
    }

    /// Number of segments backing this reader (#476 Phase 1).
    pub fn segment_count(&self) -> usize {
        self.segment_readers.len()
    }

    /// Borrow the per-segment readers (#476 Phase 1). Used by the
    /// inverted searcher's per-segment fanout path to run a query
    /// against each segment independently so block-max MaxScore
    /// can prune on each segment's local `block_max` table.
    pub fn segment_readers(&self) -> &[Arc<RwLock<SegmentReader>>] {
        &self.segment_readers
    }

    /// Drop every segment's cached posting lists, so that the next searches
    /// open and decode their lists again, as the first searches after a
    /// commit do. For measuring searches whose postings are not cached
    /// (Issue #589).
    #[doc(hidden)]
    pub fn clear_posting_caches(&self) {
        for segment in &self.segment_readers {
            segment.read().unwrap().clear_posting_cache();
        }
    }

    /// Every segment's term dictionary, collected once per reader (Issue
    /// #1420); `None` when some segment has none.
    ///
    /// Also settles [`Self::term_info_is_authoritative`] when it is still
    /// open, so the search path does not read every `.dict` a second time.
    ///
    /// # Errors
    ///
    /// Returns an error if a segment's `.dict` exists but cannot be opened
    /// or parsed. Nothing is cached then, so the next call tries again.
    fn term_dictionaries(&self) -> Result<Option<&[Arc<BlockTermDictionary>]>> {
        if let Some(cached) = self.term_dictionaries.get() {
            return Ok(cached.as_deref());
        }
        let mut dictionaries = Vec::with_capacity(self.segment_readers.len());
        for segment in &self.segment_readers {
            match segment.read().unwrap().loaded_term_dictionary()? {
                Some(dictionary) => dictionaries.push(dictionary),
                None => {
                    dictionaries.clear();
                    break;
                }
            }
        }
        let complete = dictionaries.len() == self.segment_readers.len();
        let _ = self.term_info_complete.set(complete);
        let _ = self.term_dictionaries.set(complete.then_some(dictionaries));
        Ok(self.term_dictionaries.get().and_then(Option::as_deref))
    }

    /// Every segment's filter over its `_id` keys, collected once per reader
    /// (Issue #550); `None` when some segment has no term dictionary.
    ///
    /// A segment's filter is built on the first call that reaches it and
    /// then kept with its core, so it is built once in the segment's life:
    /// on the first `_id` lookup after the index opens for the segments it
    /// holds then, and after a commit or a merge for the segments it adds.
    ///
    /// # Errors
    ///
    /// Returns an error if a segment's `.dict` exists but cannot be opened
    /// or parsed. Nothing is cached then, so the next call tries again.
    fn segment_id_filters(&self) -> Result<Option<&[Arc<SegmentIdFilter>]>> {
        if let Some(cached) = self.segment_id_filters.get() {
            return Ok(cached.as_deref());
        }
        let mut filters = Vec::with_capacity(self.segment_readers.len());
        for segment in &self.segment_readers {
            let core = Arc::clone(&segment.read().unwrap().core);
            match core.id_filter()? {
                Some(filter) => filters.push(filter),
                None => {
                    filters.clear();
                    break;
                }
            }
        }
        let complete = filters.len() == self.segment_readers.len();
        let _ = self.segment_id_filters.set(complete.then_some(filters));
        Ok(self.segment_id_filters.get().and_then(Option::as_deref))
    }

    /// The live documents whose `field` holds exactly `term`, read from the
    /// segments' term dictionaries and postings (Issue #1420).
    ///
    /// Gives the same documents as a
    /// [`TermQuery`](crate::lexical::query::term::TermQuery) search for the
    /// term, without the query machinery: the key is built once, and only a
    /// segment whose dictionary has it decodes the doc ids of a posting list,
    /// past its posting cache (Issue #2084), and gives those of the live
    /// documents. A term no segment holds costs one
    /// dictionary probe per segment, except an `_id` the index's
    /// `CommittedIdFilter` has never seen, which costs one filter probe in
    /// all (see `Self::with_id_filter`). Any other `_id` is looked up only in
    /// the segments whose own `_id` filter may hold it (Issue #550).
    ///
    /// # Arguments
    ///
    /// * `field` - Field the term belongs to.
    /// * `term` - The exact term, as indexed.
    ///
    /// # Returns
    ///
    /// The document ids in segment order, or `None` when some segment has no
    /// term dictionary (Issue #1196): it can still match through its stored
    /// documents, so the caller has to search instead.
    ///
    /// # Errors
    ///
    /// Returns an error if the reader is closed, or if a dictionary or a
    /// posting list cannot be read.
    pub fn live_doc_ids_for_term(&self, field: &str, term: &str) -> Result<Option<Vec<u64>>> {
        self.check_closed()?;
        let key = term_key(field, term);
        let id_hash = (field == ID_FIELD).then(|| id_key_hash(&key));
        if let Some(key_hash) = id_hash
            && let Some(filter) = &self.id_filter
        {
            let check = filter.check(
                &self.id_filter_generation,
                &self.segment_infos,
                |index| {
                    self.segment_readers[index]
                        .read()
                        .unwrap()
                        .loaded_term_dictionary()
                },
                key_hash,
            )?;
            if check == IdCheck::Absent {
                return Ok(Some(Vec::new()));
            }
        }
        let Some(dictionaries) = self.term_dictionaries()? else {
            return Ok(None);
        };
        let id_filters = match id_hash {
            Some(_) => self.segment_id_filters()?,
            None => None,
        };
        let mut doc_ids = Vec::new();
        for (index, (segment, dictionary)) in
            self.segment_readers.iter().zip(dictionaries).enumerate()
        {
            if let (Some(key_hash), Some(filters)) = (id_hash, id_filters)
                && !filters[index].may_contain(key_hash)
            {
                continue;
            }
            #[cfg(test)]
            test_hooks::record_dictionary_lookup();
            let Some(term_info) = dictionary.get(&key) else {
                continue;
            };
            // By the entry just found, so that the key is not looked up again
            // (Issue #550).
            segment.read().unwrap().live_doc_ids_with_term_info(
                field,
                term,
                &term_info,
                &mut doc_ids,
            )?;
        }
        Ok(Some(doc_ids))
    }

    /// The DocValues value of `field` for each of `doc_ids`, in the same
    /// order (Issue #1297).
    ///
    /// Each segment is visited at most once: only a segment whose
    /// `[min_doc_id, max_doc_id]` range holds a still-unanswered id is
    /// opened, and its deletions and column are resolved once for all of
    /// them. A deleted copy (the old copy of a re-added id) does not answer,
    /// so the live copy in another segment does, as in
    /// [`Self::field_length`].
    ///
    /// # Arguments
    ///
    /// * `field` - The DocValues field.
    /// * `doc_ids` - The internal document ids to look up.
    ///
    /// # Returns
    ///
    /// One entry per id. [`Absent`](DocValueLookup::Absent) needs a segment
    /// that has the column and is known to hold the live document; a
    /// document whose segment has no column, or whose segment's membership
    /// is unknown, is [`Unknown`](DocValueLookup::Unknown).
    ///
    /// # Errors
    ///
    /// Returns an error if the reader is closed, or if a segment's DocValues
    /// cannot be read.
    pub fn doc_values_batch(&self, field: &str, doc_ids: &[u64]) -> Result<Vec<DocValueLookup>> {
        self.check_closed()?;
        let mut answers = vec![DocValueLookup::Unknown; doc_ids.len()];
        for (min_doc_id, max_doc_id, segment) in self.segment_ranges() {
            let pending: Vec<usize> = (0..doc_ids.len())
                .filter(|&i| {
                    matches!(answers[i], DocValueLookup::Unknown)
                        && (min_doc_id..=max_doc_id).contains(&doc_ids[i])
                })
                .collect();
            if pending.is_empty() {
                continue;
            }
            let segment = segment.read().unwrap();
            let Some(column) = segment.doc_values_column(field)? else {
                continue;
            };
            let deletions = segment.deletions();
            for i in pending {
                let doc_id = doc_ids[i];
                if deletions
                    .as_ref()
                    .is_some_and(|deletions| deletions.contains(doc_id))
                {
                    continue;
                }
                if let Some(value) = column.get(doc_id) {
                    answers[i] = DocValueLookup::Value(value.clone());
                } else if segment.membership().holds(doc_id) == Some(true) {
                    answers[i] = DocValueLookup::Absent;
                }
            }
        }
        Ok(answers)
    }

    /// Look up `field`'s stored tokens for each of `doc_ids` (Issue #596),
    /// as [`Self::doc_values_batch`] looks up DocValues: each segment whose
    /// range holds a still-unanswered id is visited once, and a deleted
    /// copy does not answer.
    ///
    /// # Arguments
    ///
    /// * `field` - A field that stores its tokens (`highlight_offsets`).
    /// * `doc_ids` - The internal document ids to look up.
    ///
    /// # Returns
    ///
    /// One entry per id: [`Tokens`](HighlightTokensLookup::Tokens) for a
    /// live document whose segment stores the field's tokens, and
    /// [`Unknown`](HighlightTokensLookup::Unknown) otherwise, which
    /// highlights by analyzing the stored text.
    ///
    /// # Errors
    ///
    /// Returns an error if the reader is closed, or if a segment's `.hlo`
    /// part is corrupt.
    pub fn highlight_tokens_batch(
        &self,
        field: &str,
        doc_ids: &[u64],
    ) -> Result<Vec<HighlightTokensLookup>> {
        self.check_closed()?;
        let mut answers = vec![HighlightTokensLookup::Unknown; doc_ids.len()];
        for (min_doc_id, max_doc_id, segment) in self.segment_ranges() {
            let pending: Vec<usize> = (0..doc_ids.len())
                .filter(|&i| {
                    matches!(answers[i], HighlightTokensLookup::Unknown)
                        && (min_doc_id..=max_doc_id).contains(&doc_ids[i])
                })
                .collect();
            if pending.is_empty() {
                continue;
            }
            let segment = segment.read().unwrap();
            let Some(part) = segment.highlight_offsets()? else {
                continue;
            };
            let deletions = segment.deletions();
            for i in pending {
                let doc_id = doc_ids[i];
                if deletions
                    .as_ref()
                    .is_some_and(|deletions| deletions.contains(doc_id))
                {
                    continue;
                }
                if let Some(record) = part.record(field, doc_id) {
                    answers[i] = HighlightTokensLookup::Tokens(decode_record(record)?);
                }
            }
        }
        Ok(answers)
    }

    /// Check if the reader is closed.
    fn check_closed(&self) -> Result<()> {
        if self.closed.load(Ordering::Acquire) {
            Err(LaurusError::index("Reader is closed"))
        } else {
            Ok(())
        }
    }

    /// Get the field length for a specific document and field.
    ///
    /// Skips segments whose `[min_doc_id, max_doc_id]` range does not
    /// contain the requested `doc_id`, avoiding unnecessary lock
    /// acquisitions.
    ///
    /// # Arguments
    ///
    /// * `doc_id` - The internal document ID.
    /// * `field` - The field name whose length is requested.
    ///
    /// # Returns
    ///
    /// `Ok(Some(length))` if found, `Ok(None)` otherwise.
    ///
    /// # Errors
    ///
    /// Returns an error if the reader is closed, or a segment that can hold
    /// `doc_id` has a `.norms` that exists but cannot be read (Issue #1906).
    pub fn field_length(&self, doc_id: u64, field: &str) -> Result<Option<u32>> {
        self.check_closed()?;
        segment_field_length(self.segment_ranges(), doc_id, field)
    }

    /// Each segment with the `[min_doc_id, max_doc_id]` range its cached
    /// info says it can hold (the whole id space when that info is missing).
    fn segment_ranges(&self) -> impl Iterator<Item = (u64, u64, &Arc<RwLock<SegmentReader>>)> {
        self.segment_readers.iter().enumerate().map(|(i, segment)| {
            match self.segment_infos.get(i) {
                Some(info) => (info.min_doc_id, info.max_doc_id, segment),
                None => (0, u64::MAX, segment),
            }
        })
    }
}

/// `doc_id`'s length of `field`, from the first segment whose range holds
/// `doc_id` and that has a live value for it. The range check skips a segment
/// without taking its lock; a deleted copy (the old copy of a re-added id)
/// yields no value, so the search moves on to the live one. A segment whose
/// lengths cannot be read fails the lookup rather than being skipped (Issue
/// #1906).
fn segment_field_length<'a>(
    segments: impl Iterator<Item = (u64, u64, &'a Arc<RwLock<SegmentReader>>)>,
    doc_id: u64,
    field: &str,
) -> Result<Option<u32>> {
    for (min_doc_id, max_doc_id, segment) in segments {
        if doc_id < min_doc_id || doc_id > max_doc_id {
            continue;
        }
        if let Some(length) = segment.read().unwrap().field_length(doc_id, field)? {
            return Ok(Some(length));
        }
    }
    Ok(None)
}

/// The per-document lengths of one field across a set of segments (#1287).
///
/// Each segment's length source is resolved when this is built, once per
/// scorer (#1298), so a lookup takes neither the segment's lock nor its norms
/// lock. It owns what it resolved, so a `'static` scorer can keep it for a
/// whole query.
#[derive(Debug)]
pub(crate) struct SegmentFieldLengths {
    segments: Vec<SegmentLengths>,
}

/// One segment's part of a [`SegmentFieldLengths`].
#[derive(Debug)]
struct SegmentLengths {
    /// The `[min_doc_id, max_doc_id]` range the segment can hold.
    min_doc_id: u64,
    max_doc_id: u64,
    /// `None` when the segment has no deletions.
    deletions: Option<Arc<DeletedDocs>>,
    norms: Arc<NormsReader>,
    /// The field's `.norms` column.
    column: NormsColumn,
}

impl SegmentLengths {
    /// `doc_id`'s length of the field; `None` when the segment cannot hold
    /// `doc_id`, holds only a deleted copy of it (the old copy of a re-added
    /// id, whose live copy is in another segment), or records no length.
    fn get(&self, doc_id: u64) -> Option<u32> {
        if doc_id < self.min_doc_id || doc_id > self.max_doc_id {
            return None;
        }
        if self
            .deletions
            .as_ref()
            .is_some_and(|deletions| deletions.contains(doc_id))
        {
            return None;
        }
        self.norms.column_length(self.column, doc_id)
    }
}

impl SegmentFieldLengths {
    /// Lengths of `field` across `segments`, each given with the doc id range
    /// it can hold. A segment with no column for `field` is left out, as no
    /// lookup could find a length in it.
    ///
    /// # Errors
    ///
    /// Returns a segment's error when its length source fails to load, such
    /// as a `.norms` that exists but cannot be opened or a pre-`.norms`
    /// segment's rebuild error, rather than leaving the segment out, which
    /// would score its documents with the average length (Issue #1906).
    pub(crate) fn new<'a>(
        field: &str,
        segments: impl IntoIterator<Item = (u64, u64, &'a Arc<RwLock<SegmentReader>>)>,
    ) -> Result<Self> {
        let mut lengths = Vec::new();
        for (min_doc_id, max_doc_id, segment) in segments {
            let segment = segment.read().unwrap();
            let norms = segment.norms()?;
            let Some(column) = norms.column(field) else {
                continue;
            };
            lengths.push(SegmentLengths {
                min_doc_id,
                max_doc_id,
                deletions: segment.deletions(),
                norms,
                column,
            });
        }
        Ok(SegmentFieldLengths { segments: lengths })
    }
}

impl crate::lexical::reader::FieldLengths for SegmentFieldLengths {
    fn get(&self, doc_id: u64) -> Option<u32> {
        self.segments.iter().find_map(|segment| segment.get(doc_id))
    }

    /// Looks each document up as [`get`](Self::get) does, in the loop itself
    /// rather than through a call to `get` per document (Issue #588).
    fn fill_lengths(&self, docs: &[u64], avg: f32, out: &mut [f32]) {
        for (doc, length) in docs.iter().zip(out.iter_mut()) {
            *length = self
                .segments
                .iter()
                .find_map(|segment| segment.get(*doc))
                .map_or(avg, |len| len as f32);
        }
    }
}

impl crate::lexical::reader::LexicalIndexReader for InvertedIndexReader {
    fn term_info_is_authoritative(&self) -> bool {
        InvertedIndexReader::term_info_is_authoritative(self)
    }

    fn doc_count(&self) -> u64 {
        // Sum live doc counts from each segment (accounts for deletions).
        // Computed once per reader: a scorer asks for it per clause, and
        // every segment's count is fixed for the snapshot (Issue #1211).
        *self.live_doc_count.get_or_init(|| {
            self.segment_readers
                .iter()
                .map(|sr| sr.read().unwrap().doc_count())
                .sum()
        })
    }

    fn has_effective_deletions(&self) -> bool {
        self.segment_readers
            .iter()
            .any(|sr| sr.read().unwrap().has_effective_deletions())
    }

    fn max_doc(&self) -> u64 {
        // max_doc reflects the total allocated doc space (including deleted).
        self.total_doc_count
    }

    fn is_deleted(&self, doc_id: u64) -> bool {
        // Decided by the segments that hold the document (Issue #1211): the
        // same id can be deleted in one segment and live in another (a
        // re-added id), and a segment can carry a stray bit for an id it
        // does not hold. A bit counts only where the segment may hold the
        // id; a segment known to hold it without a bit keeps it live, and
        // one whose membership is unknown and has no bit does not vote.
        let covering: Vec<_> = self
            .segment_readers
            .iter()
            .filter(|sr| {
                let info = &sr.read().unwrap().info;
                doc_id >= info.min_doc_id && doc_id <= info.max_doc_id
            })
            .collect();
        let marked: Vec<bool> = covering
            .iter()
            .map(|sr| matches!(sr.read().unwrap().is_deleted(doc_id), Ok(true)))
            .collect();
        if !marked.iter().any(|&bit| bit) {
            // No covering segment marks it: no membership needs loading.
            return false;
        }
        let mut deleted = false;
        for (sr, bit) in covering.iter().zip(marked) {
            let reader = sr.read().unwrap();
            match (bit, reader.membership().holds(doc_id)) {
                (false, Some(true)) => return false,
                (true, Some(true) | None) => deleted = true,
                _ => {}
            }
        }
        deleted
    }

    fn live_doc_ids(&self) -> Result<Vec<u64>> {
        self.check_closed()?;
        let mut live = RoaringTreemap::new();
        for segment_reader in &self.segment_readers {
            live |= segment_reader.read().unwrap().live_doc_ids()?;
        }
        Ok(live.iter().collect())
    }

    fn document(&self, doc_id: u64) -> Result<Option<Document>> {
        self.check_closed()?;

        // Search the segments whose ids cover the document, as only they can
        // hold it: the others' stored documents are not loaded. A segment
        // whose stored documents cannot be read fails the call, rather than
        // being skipped as one that does not hold the document (Issue
        // #1905), and fails only the calls for the ids it covers.
        for segment_reader in &self.segment_readers {
            let reader = segment_reader.read().unwrap();
            if !reader.covers(doc_id) {
                continue;
            }
            if let Some(doc) = reader.document(doc_id)? {
                return Ok(Some(doc));
            }
        }

        Ok(None)
    }

    fn document_fields(
        &self,
        doc_id: u64,
        field_names: &[&str],
    ) -> Result<Option<std::collections::HashMap<String, crate::data::DataValue>>> {
        self.check_closed()?;

        // Search the segments whose ids cover the document — first hit wins,
        // and a segment that cannot be read fails the call, matching
        // `document()`'s behaviour. The per-segment override clones only the
        // requested fields, so wide schemas avoid the whole-document clone
        // (#410).
        for segment_reader in &self.segment_readers {
            let reader = segment_reader.read().unwrap();
            if !reader.covers(doc_id) {
                continue;
            }
            if let Some(fields) = reader.document_fields(doc_id, field_names)? {
                return Ok(Some(fields));
            }
        }

        Ok(None)
    }

    fn doc_ids(&self) -> Result<Vec<u64>> {
        self.check_closed()?;

        let mut all_ids = Vec::new();
        for segment_reader in &self.segment_readers {
            let reader = segment_reader.read().unwrap();
            all_ids.extend(reader.doc_ids()?);
        }
        Ok(all_ids)
    }

    fn term_info(
        &self,
        field: &str,
        term: &str,
    ) -> Result<Option<crate::lexical::reader::ReaderTermInfo>> {
        self.check_closed()?;

        let cache_key = term_key(field, term);

        // Check cache first
        if let Some(cached_info) = self.cache_manager.get_term_info(&cache_key) {
            return Ok(Some(crate::lexical::reader::ReaderTermInfo {
                field: field.to_string(),
                term: term.to_string(),
                doc_freq: cached_info.doc_frequency,
                total_freq: cached_info.total_frequency,
                posting_offset: cached_info.posting_offset,
                posting_size: cached_info.posting_length,
                max_score_factor: cached_info.max_score_factor,
                block_max: cached_info.block_max.clone(),
            }));
        }

        // Search across all segments. Aggregate by taking the **max**
        // of per-segment factors — each segment computed
        // `max_score_factor` against its own `avg_field_length`, but
        // `max(seg_max)` remains a valid upper bound on any
        // individual posting's TF-component contribution **as long as
        // the query-time `avg_field_length` does not exceed the local
        // average each factor was anchored against** (#403 PR-B2;
        // soundness gap tracked and closed as #1120 — see the guard
        // below).
        //
        // Block-max metadata is concatenated across segments
        // (#403 PR-D). The inverted writer assigns segments
        // monotonically-increasing doc-id ranges, so segment-order
        // concatenation preserves the `last_doc_id` ordering that
        // `BM25Scorer`'s block lookups (`block_index`) rely on.
        //
        // Per-block `max_factor` was computed against each segment's
        // local `avg_field_length`. `BM25Scorer::tf`'s TF component is
        // monotonically *increasing* in `avg_field_length` (a larger
        // average shrinks `field_length / avg_length`, which shrinks
        // the denominator), so a factor computed against a smaller
        // local average understates what the same posting would score
        // under a larger cross-segment average -- the precomputed
        // bound would then no longer be an upper bound. The guard
        // after this loop drops both `max_score_factor` and
        // `block_max` whenever that cannot be ruled out, falling back
        // to `BM25Scorer`'s always-valid loose `k1 + 1` ceiling
        // (`scorer.rs`'s `max_score`/`current_block_max_score`/
        // `block_max_score_at`). Tightening this (storing enough
        // per-block raw data to re-anchor the factor at query time) is
        // a format change tracked separately.
        let mut total_doc_freq = 0u64;
        let mut total_term_freq = 0u64;
        let mut max_score_factor: f32 = 0.0;
        let mut matched_count = 0_usize;
        let mut combined_block_max: Vec<BlockMax> = Vec::new();
        // Smallest local `avg_field_length` among segments that matched
        // this term -- the soundness guard below needs the *tightest*
        // (smallest) local average, since the bound was computed against
        // whichever segment anchors the weakest.
        let mut min_matched_avg: Option<f64> = None;

        for segment_reader in &self.segment_readers {
            let reader = segment_reader.read().unwrap();
            if let Some(term_info) = reader.term_info(field, term)? {
                // Saturating: on-disk statistics a corrupt segment can push
                // past u64 (Issue #1224).
                total_doc_freq = total_doc_freq.saturating_add(term_info.doc_frequency);
                total_term_freq = total_term_freq.saturating_add(term_info.total_frequency);
                max_score_factor = max_score_factor.max(term_info.max_score_factor);
                matched_count += 1;
                // Copied, although the cache could keep the segment's own
                // vector: glibc's `malloc` then came to serve most of the
                // small requests of later searches on its slow path
                // (Issue #2095).
                combined_block_max.extend(term_info.block_max.iter().copied());
                if let Some(stats) = reader.field_stats(field)? {
                    min_matched_avg =
                        Some(min_matched_avg.map_or(stats.avg_length, |m| m.min(stats.avg_length)));
                }
            }
        }

        let found = matched_count > 0;
        // Pass per-block metadata through for the single-segment case
        // only. With more than one matching segment, two costs offset
        // the bound's tightness:
        //
        // 1. On uniform corpora the per-block factor degenerates to the
        //    term-level `max_score_factor` anyway, leaving only the
        //    cost of looking blocks up. (That cost used to be a binary
        //    search of all `Σ blocks` for every document; since #1855
        //    `BM25Scorer` starts each lookup from the block it found
        //    last.)
        // 2. Per-block factors were computed against per-segment
        //    `avg_field_length`. For corpora whose segments diverge
        //    in average length, the segment-local factor can drop
        //    below the cross-segment-anchored BM25 contribution and
        //    the searcher's break would fire too early.
        //
        // Falling back to the term-level `max_score_factor` in the
        // multi-segment case sidesteps both issues -- but does not by
        // itself restore soundness, since `max_score_factor` is still
        // carried forward: the guard below is what actually enforces
        // it (#1120).
        let aggregated_block_max = if matched_count == 1 {
            combined_block_max
        } else {
            Vec::new()
        };

        // Soundness guard (#1120): `max_score_factor`/`aggregated_block_max`
        // are only valid upper bounds if the `avg_field_length` a caller
        // will actually score against (`Self::field_stats`, which
        // `TermQuery::scorer` reads from this same reader) does not exceed
        // the smallest local average any matched segment anchored its
        // bound to. Compared at `f32` precision because that is the
        // granularity `BM25Scorer::tf` actually computes at
        // (`avg_field_length as f32`) -- comparing at `f64` could reject a
        // bound that is provably safe once narrowed to `f32`.
        let (max_score_factor, aggregated_block_max) = if found {
            match min_matched_avg {
                Some(min_avg) => match self.field_stats(field)? {
                    Some(global_stats) if (global_stats.avg_length as f32) <= (min_avg as f32) => {
                        (max_score_factor, aggregated_block_max)
                    }
                    _ => (0.0, Vec::new()),
                },
                None => (0.0, Vec::new()),
            }
        } else {
            (max_score_factor, aggregated_block_max)
        };

        if found {
            let reader_info = crate::lexical::reader::ReaderTermInfo {
                field: field.to_string(),
                term: term.to_string(),
                doc_freq: total_doc_freq,
                total_freq: total_term_freq,
                posting_offset: 0, // Aggregated value, not meaningful for multi-segment
                posting_size: 0,   // Aggregated value, not meaningful for multi-segment
                max_score_factor,
                block_max: aggregated_block_max.clone(),
            };

            let term_info = TermInfo {
                posting_offset: 0,
                posting_length: 0,
                doc_frequency: total_doc_freq,
                total_frequency: total_term_freq,
                max_score_factor,
                block_max: aggregated_block_max,
            };
            self.cache_manager.cache_term_info(cache_key, term_info);

            Ok(Some(reader_info))
        } else {
            Ok(None)
        }
    }

    fn docs_of_matching_terms(
        &self,
        field: &str,
        automaton: &dyn Automaton,
    ) -> Result<Option<RoaringTreemap>> {
        self.check_closed()?;
        let mut docs = RoaringTreemap::new();
        for segment in &self.segment_readers {
            docs |= segment
                .read()
                .unwrap()
                .docs_of_matching_terms(field, automaton)?;
        }
        Ok(Some(docs))
    }

    fn matching_docs(
        &self,
        field: &str,
        automaton: &dyn Automaton,
    ) -> Result<Option<MatchingDocs>> {
        self.check_closed()?;
        // A bit set spans one segment's doc ids, so the documents of several
        // segments are united as a set. A search fans out to the segments,
        // each with a reader of its own (Issue #2041).
        if let [segment] = self.segment_readers.as_slice() {
            return Ok(Some(
                segment.read().unwrap().matching_docs(field, automaton)?,
            ));
        }
        Ok(self
            .docs_of_matching_terms(field, automaton)?
            .map(MatchingDocs::Sparse))
    }

    fn blended_matching_docs(
        &self,
        field: &str,
        automaton: &dyn Automaton,
    ) -> Result<Option<BlendedDocs>> {
        self.check_closed()?;
        // A reader of one segment keeps that segment's most frequent terms
        // unread (Issue #2045). Over two or more, the terms' documents are
        // gathered and united, as for `matching_docs`: a top-k search fans
        // out to the segments, each with a reader of its own.
        if let [segment] = self.segment_readers.as_slice() {
            return Ok(Some(
                segment
                    .read()
                    .unwrap()
                    .blended_matching_docs(field, automaton)?,
            ));
        }
        Ok(self
            .matching_docs(field, automaton)?
            .map(|docs| BlendedDocs {
                docs,
                postings: Vec::new(),
                doc_ids: 0..=self.max_doc(),
            }))
    }

    fn matching_terms(
        &self,
        field: &str,
        automaton: &dyn Automaton,
    ) -> Result<Option<Vec<(String, u64)>>> {
        self.check_closed()?;
        let mut terms: BTreeMap<String, u64> = BTreeMap::new();
        for segment in &self.segment_readers {
            for (term, doc_freq) in segment.read().unwrap().matching_terms(field, automaton)? {
                // Saturating: an on-disk statistic a corrupt segment can push
                // past u64 (Issue #1224).
                let total = terms.entry(term).or_default();
                *total = total.saturating_add(doc_freq);
            }
        }
        Ok(Some(terms.into_iter().collect()))
    }

    fn postings(
        &self,
        field: &str,
        term: &str,
    ) -> Result<Option<Box<dyn crate::lexical::reader::PostingIterator>>> {
        self.check_closed()?;

        let mut iterators = Vec::new();

        // Collect posting iterators from all segments
        for segment_reader in &self.segment_readers {
            let reader = segment_reader.read().unwrap();
            if let Some(iter) = reader.postings(field, term)? {
                iterators.push(iter);
            }
        }

        if iterators.is_empty() {
            Ok(None)
        } else if iterators.len() == 1 {
            // Single segment case
            Ok(Some(iterators.into_iter().next().unwrap()))
        } else {
            // Multi-segment case - merge iterators
            let merged = MergedPostingIterator::new(iterators)?;
            // If the merged iterator has no documents (all underlying iterators empty),
            // it's effectively empty, but we return it anyway as it handles logic correctly.
            Ok(Some(Box::new(merged)))
        }
    }

    fn field_stats(&self, field: &str) -> Result<Option<crate::lexical::reader::FieldStats>> {
        self.check_closed()?;

        let mut total_doc_count = 0u64;
        // Sum of (avg_length * doc_count) for the weighted average. `f64`,
        // not `u64` (#1120): truncating each segment's contribution before
        // summing made even a single-segment index's aggregate diverge
        // slightly from that segment's own `avg_length` -- and the
        // `term_info` soundness guard below relies on the two being
        // exactly equal in that case.
        let mut total_length_sum = 0.0f64;
        let mut min_length = u64::MAX;
        let mut max_length = 0u64;
        // Term totals, summed (Issue #2004): a term several segments hold
        // counts once in each `unique_terms`.
        let mut unique_terms = 0u64;
        let mut total_terms = 0u64;
        let mut found = false;

        // Aggregate statistics from all segments
        for segment_reader in &self.segment_readers {
            let reader = segment_reader.read().unwrap();

            // Get field stats from this segment
            if let Some(segment_stats) = reader.field_stats(field)? {
                total_doc_count += segment_stats.doc_count;
                total_length_sum += segment_stats.avg_length * segment_stats.doc_count as f64;
                min_length = min_length.min(segment_stats.min_length);
                max_length = max_length.max(segment_stats.max_length);
                unique_terms = unique_terms.saturating_add(segment_stats.unique_terms);
                total_terms = total_terms.saturating_add(segment_stats.total_terms);
                found = true;
            }
        }

        if found {
            Ok(Some(crate::lexical::reader::FieldStats {
                field: field.to_string(),
                unique_terms,
                total_terms,
                doc_count: total_doc_count,
                avg_length: if total_doc_count > 0 {
                    total_length_sum / total_doc_count as f64
                } else {
                    0.0
                },
                min_length: if min_length == u64::MAX {
                    0
                } else {
                    min_length
                },
                max_length,
            }))
        } else {
            Ok(None)
        }
    }

    fn close(&mut self) -> Result<()> {
        self.closed.store(true, Ordering::Release);
        Ok(())
    }

    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    /// Searches every segment for `doc_id`'s value, returning the first
    /// hit. `Ok(None)` means either no segment has a DocValues column for
    /// `field`, or every segment that does simply lacks a value for this
    /// particular doc — the two cases are indistinguishable from this
    /// return value alone. Callers that also consult
    /// `Self::has_doc_values` to decide whether to read DocValues at
    /// all must still treat `Ok(None)` from this method as "fall back to
    /// the stored document", not as "the value is absent" (Issue #1047):
    /// segments can disagree on whether they have the column (mixed
    /// old/new segments, or a field with `doc_values: false`), so
    /// `has_doc_values() == true` index-wide does not guarantee this
    /// specific document's segment has it.
    ///
    /// Only the segments whose ids cover the document are asked, as only
    /// they can hold it, and a segment whose DocValues cannot be read fails
    /// the call rather than being skipped (Issue #1906), as `document` does
    /// (Issue #1905): it fails only the calls for the ids it covers.
    fn get_doc_value(&self, field: &str, doc_id: u64) -> Result<Option<FieldValue>> {
        for segment_lock in &self.segment_readers {
            let segment = segment_lock.read().unwrap();
            if !segment.covers(doc_id) {
                continue;
            }
            if let Some(value) = segment.get_doc_value(field, doc_id)? {
                return Ok(Some(value));
            }
        }
        Ok(None)
    }

    /// Returns whether ANY segment has a DocValues column for `field` —
    /// an index-wide, not per-document, answer. `true` does not mean
    /// every document has a value via `Self::get_doc_value`: segments
    /// can disagree (Issue #1047), so a caller must still fall back to
    /// the stored document on an `Ok(None)` miss from `get_doc_value`
    /// rather than treating this method's `true` as a per-doc guarantee.
    ///
    /// `true` when a segment whose DocValues can be read has the column,
    /// whatever the others answer. Otherwise the error of a segment whose
    /// DocValues cannot be read, since it may have the column (Issue #1906),
    /// so the answer does not depend on the order of the segments.
    fn has_doc_values(&self, field: &str) -> Result<bool> {
        let mut unread = None;
        for segment_lock in &self.segment_readers {
            match segment_lock.read().unwrap().doc_values_has_field(field) {
                Ok(true) => return Ok(true),
                Ok(false) => {}
                Err(e) => {
                    unread.get_or_insert(e);
                }
            }
        }
        unread.map_or(Ok(false), Err)
    }

    fn terms_read_as(
        &self,
        field: &str,
        reading: &str,
    ) -> Result<Vec<crate::lexical::reader::ReadTerm>> {
        use crate::lexical::reader::{MIN_READING_SHARE, ReadTerm};

        self.check_closed()?;
        let mut parts = Vec::with_capacity(self.segment_readers.len());
        for segment_lock in &self.segment_readers {
            if let Some(part) = segment_lock.read().unwrap().readings()? {
                parts.push(part);
            }
        }
        // The counts of the reading, added up over the segments, in the
        // order the terms first occur.
        let mut counts: Vec<(String, u64)> = Vec::new();
        let mut at: ahash::AHashMap<&str, usize> = ahash::AHashMap::new();
        for part in &parts {
            for (term, count) in part.terms(field, reading) {
                match at.get(term.as_str()) {
                    Some(&index) => counts[index].1 += count,
                    None => {
                        at.insert(term.as_str(), counts.len());
                        counts.push((term.clone(), *count));
                    }
                }
            }
        }
        let mut terms = Vec::new();
        for (term, count) in counts {
            let total: u64 = parts.iter().map(|part| part.total(field, &term)).sum();
            let share = count as f64 / total as f64;
            if share < MIN_READING_SHARE {
                continue;
            }
            let doc_freq = self.term_doc_freq(field, &term)?;
            if doc_freq == 0 {
                continue;
            }
            terms.push(ReadTerm {
                term,
                doc_freq,
                share,
            });
        }
        terms.sort_by(|a, b| {
            b.doc_freq
                .cmp(&a.doc_freq)
                .then_with(|| a.term.cmp(&b.term))
        });
        Ok(terms)
    }

    /// Each segment's share of `field`'s point DocValues of `dimensions`
    /// coordinates (Issue #1951), or `None` when a segment whose tree
    /// indexes `field` has no column of it.
    fn point_doc_values(
        &self,
        field: &str,
        dimensions: usize,
    ) -> Result<Option<crate::lexical::reader::PointDocValues>> {
        self.check_closed()?;
        let mut values = crate::lexical::reader::PointDocValues::new();
        for segment_lock in &self.segment_readers {
            if !segment_lock
                .read()
                .unwrap()
                .add_point_doc_values(field, dimensions, &mut values)?
            {
                return Ok(None);
            }
        }
        Ok(Some(values))
    }

    fn point_columns(
        &self,
        field: &str,
        dimensions: usize,
    ) -> Result<Option<crate::lexical::reader::PointColumns>> {
        self.check_closed()?;
        let mut columns = crate::lexical::reader::PointColumns::default();
        for segment_lock in &self.segment_readers {
            let segment = segment_lock.read().unwrap();
            segment.add_point_column(field, dimensions, &mut columns)?;
        }
        Ok(Some(columns))
    }

    fn field_lengths(
        &self,
        field: &str,
    ) -> Result<Option<Arc<dyn crate::lexical::reader::FieldLengths>>> {
        self.check_closed()?;
        Ok(Some(Arc::new(SegmentFieldLengths::new(
            field,
            self.segment_ranges(),
        )?)))
    }

    fn get_bkd_tree(&self, field: &str) -> Result<Option<Arc<dyn BKDTree>>> {
        self.check_closed()?;

        // Each segment's tree is filtered by that segment's own deletion
        // bitmap (Issue #1211). A tree emits only the ids its segment holds,
        // so its own bits decide exactly; one snapshot ORing every segment's
        // bits instead let another segment's bit for the same id — the old
        // copy of a re-added id, or a stray bit — hide a live hit. Segments
        // without deletions forward their raw tree, so an index with none
        // still pays nothing per hit.
        let mut trees = Vec::new();
        for segment_reader in &self.segment_readers {
            let reader = segment_reader.read().unwrap();
            if let Some(tree) = reader.get_filtered_bkd_tree(field)? {
                trees.push(tree);
            }
        }

        if trees.is_empty() {
            return Ok(None);
        }
        Ok(Some(Arc::new(MultiSegmentBKDTree { trees })))
    }
}

// Implementation of TermDictionaryAccess for InvertedIndexReader
impl TermDictionaryAccess for InvertedIndexReader {
    fn terms(&self, field: &str) -> Result<Option<Box<dyn Terms>>> {
        // Collect term dictionaries from ALL segments and merge them.
        let mut dicts = Vec::new();
        for seg_lock in &self.segment_readers {
            if let Some(dict) = seg_lock.read().unwrap().loaded_term_dictionary()? {
                dicts.push(dict);
            }
        }

        if dicts.is_empty() {
            return Ok(None);
        }

        // If only one segment, use the fast path
        if dicts.len() == 1 {
            let terms = InvertedIndexTerms::new(field, dicts.into_iter().next().unwrap());
            return Ok(Some(Box::new(terms)));
        }

        // Merge terms across all segments
        let terms = MergedInvertedIndexTerms::new(field, &dicts);
        Ok(Some(Box::new(terms)))
    }
}

/// Iterator that merges multiple posting iterators into a single stream.
///
/// This iterator maintains a priority queue of active iterators, always
/// processing the one with the smallest document ID first. This ensures
/// that document IDs are returned in ascending order across all segments.
///
/// Two storage strategies are chosen at construction time (#412):
///
/// - **Linear scan** for small segment counts (≤ `LINEAR_THRESHOLD`).
///   Sub-iterators sit in a `Vec` and the current minimum is found
///   with an `O(n)` scan at each `advance`. For typical multi-segment
///   reads (`n` between 2 and 8) this beats the heap by 1.5–2× — the
///   constant factor of a heap pop / push (vtable indirection,
///   reordering writes) outweighs the algorithmic `O(log n)` benefit
///   when `n` is small.
/// - **Heap** for larger segment counts (`> LINEAR_THRESHOLD`). The
///   pre-#412 implementation, kept verbatim for big merges where the
///   heap's algorithmic edge dominates.
///
/// `skip_to` moves by one posting, as `next()` does, and then, if its
/// target is still ahead, moves only the sub-iterators behind the target,
/// each with its own `skip_to`, instead of walking the merged postings one
/// at a time (Issue #1859). The searches that run on a reader over several
/// segments rather than on each segment, such as the engine's filter, reach
/// it.
#[derive(Debug)]
pub struct MergedPostingIterator {
    /// Storage strategy chosen at construction time based on segment count.
    inner: MergeImpl,

    /// The current document ID of the merged stream.
    current_doc: u64,

    /// Whether next() has been called at least once.
    /// Matches the same protocol as InvertedIndexPostingIterator:
    /// first next() positions at the first document without advancing.
    started: bool,
}

/// Segment-count threshold above which the merger switches from the
/// linear-scan path to the heap path (#412). Picked at 8 to match
/// Lucene's `MultiBits` heuristic — empirically the crossover sits
/// between 4 and 8 on the `posting_merge_bench` scenarios.
const LINEAR_THRESHOLD: usize = 8;

/// Storage strategy used by [`MergedPostingIterator`] (#412).
#[derive(Debug)]
enum MergeImpl {
    /// Small-`n` path: linear scan over a `Vec<IteratorWrapper>`.
    /// `min_idx` is the index of the wrapper currently at the
    /// minimum doc id; `advance` advances `wrappers[min_idx]` and
    /// re-finds the minimum.
    Linear {
        wrappers: Vec<IteratorWrapper>,
        min_idx: usize,
    },
    /// Large-`n` path: standard min-heap.
    Heap(std::collections::BinaryHeap<IteratorWrapper>),
}

/// Wrapper for PostingIterator to make it orderable for BinaryHeap.
#[derive(Debug)]
struct IteratorWrapper {
    iter: Box<dyn crate::lexical::reader::PostingIterator>,
    current_doc: u64,
}

impl PartialEq for IteratorWrapper {
    fn eq(&self, other: &Self) -> bool {
        self.current_doc == other.current_doc
    }
}

impl Eq for IteratorWrapper {}

impl PartialOrd for IteratorWrapper {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for IteratorWrapper {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Reverse order for Min-Heap (smallest doc_id at top)
        other.current_doc.cmp(&self.current_doc)
    }
}

impl IteratorWrapper {
    /// Move the sub-iterator to its first posting at or after `target` with
    /// its own `skip_to`, which gallops, and return whether there is one
    /// (Issue #1859). Even after an error, `current_doc` ends on the doc id
    /// the sub-iterator was left on, so that the merged order and
    /// `term_freq()` keep agreeing with it.
    fn advance_to(&mut self, target: u64) -> Result<bool> {
        let moved = self.iter.skip_to(target);
        self.current_doc = self.iter.doc_id();
        moved
    }
}

/// Linear scan for the index of the minimum-`current_doc` wrapper.
///
/// Caller must ensure `wrappers` is non-empty; the search starts at
/// index 0 and updates the running minimum on every step. Used by
/// the `Linear` storage strategy of `MergedPostingIterator`.
#[inline]
fn find_min_idx(wrappers: &[IteratorWrapper]) -> usize {
    let mut min_idx = 0;
    let mut min_doc = wrappers[0].current_doc;
    for (i, w) in wrappers.iter().enumerate().skip(1) {
        if w.current_doc < min_doc {
            min_doc = w.current_doc;
            min_idx = i;
        }
    }
    min_idx
}

impl MergedPostingIterator {
    /// Create a new merged iterator from a list of iterators.
    ///
    /// Each sub-iterator is advanced to its first document during construction
    /// so the heap can be properly ordered. However, `next()` must still be called
    /// once before reading `doc_id()`, matching the `InvertedIndexPostingIterator`
    /// protocol (via the `started` flag).
    pub fn new(iterators: Vec<Box<dyn crate::lexical::reader::PostingIterator>>) -> Result<Self> {
        let mut wrappers = Vec::with_capacity(iterators.len());

        for mut iter in iterators {
            if iter.next()? {
                let doc_id = iter.doc_id();
                wrappers.push(IteratorWrapper {
                    iter,
                    current_doc: doc_id,
                });
            }
        }

        let inner = if wrappers.len() <= LINEAR_THRESHOLD {
            let min_idx = if wrappers.is_empty() {
                0
            } else {
                find_min_idx(&wrappers)
            };
            MergeImpl::Linear { wrappers, min_idx }
        } else {
            let mut heap = std::collections::BinaryHeap::with_capacity(wrappers.len());
            for w in wrappers {
                heap.push(w);
            }
            MergeImpl::Heap(heap)
        };

        let current_doc = match &inner {
            MergeImpl::Linear { wrappers, min_idx } => {
                if wrappers.is_empty() {
                    u64::MAX
                } else {
                    wrappers[*min_idx].current_doc
                }
            }
            MergeImpl::Heap(heap) => heap.peek().map_or(u64::MAX, |w| w.current_doc),
        };

        Ok(MergedPostingIterator {
            inner,
            current_doc,
            started: false,
        })
    }

    /// Internal advance: move the current minimum's underlying
    /// iterator forward, then re-locate the minimum across the
    /// remaining iterators. Used by both `next()` (after the started
    /// check) and `skip_to()`.
    fn advance(&mut self) -> Result<bool> {
        match &mut self.inner {
            MergeImpl::Linear { wrappers, min_idx } => {
                if wrappers.is_empty() {
                    self.current_doc = u64::MAX;
                    return Ok(false);
                }
                let idx = *min_idx;
                if wrappers[idx].iter.next()? {
                    wrappers[idx].current_doc = wrappers[idx].iter.doc_id();
                } else {
                    // Iterator exhausted — drop it from the active set
                    // via swap_remove (O(1)) since order is restored
                    // by the next `find_min_idx` scan anyway.
                    wrappers.swap_remove(idx);
                }
                if wrappers.is_empty() {
                    self.current_doc = u64::MAX;
                    Ok(false)
                } else {
                    *min_idx = find_min_idx(wrappers);
                    self.current_doc = wrappers[*min_idx].current_doc;
                    Ok(true)
                }
            }
            MergeImpl::Heap(heap) => {
                if let Some(mut wrapper) = heap.pop() {
                    if wrapper.iter.next()? {
                        wrapper.current_doc = wrapper.iter.doc_id();
                        heap.push(wrapper);
                    }
                    if let Some(new_top) = heap.peek() {
                        self.current_doc = new_top.current_doc;
                        Ok(true)
                    } else {
                        self.current_doc = u64::MAX;
                        Ok(false)
                    }
                } else {
                    self.current_doc = u64::MAX;
                    Ok(false)
                }
            }
        }
    }

    /// Reference to the wrapper currently at the merged stream's
    /// minimum, used by `term_freq()` and `positions()` to delegate
    /// to the active sub-iterator.
    fn current_wrapper(&self) -> Option<&IteratorWrapper> {
        match &self.inner {
            MergeImpl::Linear { wrappers, min_idx } => {
                if wrappers.is_empty() {
                    None
                } else {
                    Some(&wrappers[*min_idx])
                }
            }
            MergeImpl::Heap(heap) => heap.peek(),
        }
    }
}

impl crate::lexical::reader::PostingIterator for MergedPostingIterator {
    fn doc_id(&self) -> u64 {
        self.current_doc
    }

    fn term_freq(&self) -> u64 {
        self.current_wrapper().map_or(0, |w| w.iter.term_freq())
    }

    fn positions(&self) -> Result<Vec<u64>> {
        self.current_wrapper()
            .map_or(Ok(Vec::new()), |w| w.iter.positions())
    }

    fn positions_into(&self, out: &mut Vec<u64>) -> Result<()> {
        self.current_wrapper()
            .map_or(Ok(()), |w| w.iter.positions_into(out))
    }

    fn next(&mut self) -> Result<bool> {
        if !self.started {
            // First call: just mark as started without advancing.
            // The merger is already positioned at the first document from new().
            self.started = true;
            let exhausted = match &self.inner {
                MergeImpl::Linear { wrappers, .. } => wrappers.is_empty(),
                MergeImpl::Heap(heap) => heap.is_empty(),
            };
            return Ok(!exhausted);
        }

        self.advance()
    }

    /// Advance to the first posting at or after `target` in the merged
    /// order, staying put when the current one already is; return whether
    /// there is one.
    ///
    /// It first moves by one posting, as `next()` does, which lands when
    /// `target` is the next posting in the merged order, as it mostly is
    /// for a dense conjunction, at what `next()` costs. Only when `target`
    /// is still ahead do the sub-iterators behind it move with their own
    /// `skip_to`, which gallops over a segment's postings (Issue #1854),
    /// the one at the minimum while the minimum is behind `target`
    /// (Issue #1859); those that run out are dropped. The heap form
    /// advances its top as Lucene's `DisjunctionDISIApproximation.advance`
    /// does, and the linear form finds its minimum again after each move,
    /// as `advance` does. A far target so costs a gallop for each
    /// sub-iterator behind it, where walking the merged postings one at a
    /// time, the earlier implementation, cost a step for each posting
    /// before it. A sub-iterator at or past `target` is not touched. Each
    /// sub-iterator lands on its first posting at or after `target` and
    /// never moves backwards, so the minimum is the posting the walk would
    /// reach.
    ///
    /// When a sub-iterator's `skip_to` fails, the error is returned, and the
    /// iterator stays on the minimum of the sub-iterators it still holds,
    /// each on the doc id it was left on, so that `doc_id()`, `term_freq()`
    /// and `next()` keep agreeing. A failure in the first posting is
    /// `advance`'s, which `next()` also takes, and is left as it was.
    fn skip_to(&mut self, target: u64) -> Result<bool> {
        self.started = true;
        // Already at or past the target, or exhausted (`u64::MAX`); else
        // one posting, which may reach the target.
        if self.current_doc >= target || !self.advance()? || self.current_doc >= target {
            return Ok(self.current_doc != u64::MAX);
        }
        self.skip_behind_to(target)
    }

    fn cost(&self) -> u64 {
        match &self.inner {
            MergeImpl::Linear { wrappers, .. } => wrappers.iter().map(|w| w.iter.cost()).sum(),
            MergeImpl::Heap(heap) => heap.iter().map(|w| w.iter.cost()).sum(),
        }
    }
}

impl MergedPostingIterator {
    /// The part of `skip_to` past its first posting, for a `target` still
    /// ahead (Issue #1859): move the sub-iterators behind `target` with
    /// their own `skip_to`, the one at the minimum while the minimum is
    /// behind it.
    ///
    /// Kept out of line, so that `skip_to` stays as small as the walk it
    /// replaced, whose one `advance` a target one posting ahead takes:
    /// inlined into `skip_to`, this part made a `skip_to` one posting ahead
    /// take 6 to 44% longer in `posting_merge_bench`'s `skip_to` group.
    #[inline(never)]
    fn skip_behind_to(&mut self, target: u64) -> Result<bool> {
        let mut failed = None;
        match &mut self.inner {
            MergeImpl::Linear { wrappers, min_idx } => {
                while let Some(wrapper) = wrappers.get_mut(*min_idx) {
                    if wrapper.current_doc >= target {
                        break;
                    }
                    match wrapper.advance_to(target) {
                        Ok(true) => {}
                        Ok(false) => {
                            wrappers.swap_remove(*min_idx);
                        }
                        Err(error) => failed = Some(error),
                    }
                    *min_idx = if wrappers.is_empty() {
                        0
                    } else {
                        find_min_idx(wrappers)
                    };
                    if failed.is_some() {
                        break;
                    }
                }
                self.current_doc = wrappers.get(*min_idx).map_or(u64::MAX, |w| w.current_doc);
            }
            MergeImpl::Heap(heap) => {
                while let Some(mut top) = heap.peek_mut() {
                    if top.current_doc >= target {
                        break;
                    }
                    // Releasing `top` restores the heap order, also after an
                    // error: `advance_to` leaves it on its sub-iterator's doc
                    // id.
                    match top.advance_to(target) {
                        Ok(true) => {}
                        Ok(false) => {
                            std::collections::binary_heap::PeekMut::pop(top);
                        }
                        Err(error) => {
                            failed = Some(error);
                            break;
                        }
                    }
                }
                self.current_doc = heap.peek().map_or(u64::MAX, |w| w.current_doc);
            }
        }

        match failed {
            Some(error) => Err(error),
            None => Ok(self.current_doc != u64::MAX),
        }
    }
}

/// Counts what the tests cannot see from outside (Issue #550).
#[cfg(test)]
pub(crate) mod test_hooks {
    use std::cell::Cell;

    thread_local! {
        static DICTIONARY_LOOKUPS: Cell<usize> = const { Cell::new(0) };
        static BOUND_CHECKS: Cell<usize> = const { Cell::new(0) };
    }

    /// One key compared with the start of the range a term walk covers
    /// (Issue #1946).
    pub(super) fn record_bound_check() {
        BOUND_CHECKS.with(|count| count.set(count.get() + 1));
    }

    /// The keys term walks compared with the start of their range on this
    /// thread since the last call, which resets the count.
    pub(super) fn take_bound_checks() -> usize {
        BOUND_CHECKS.with(|count| count.replace(0))
    }

    /// One segment dictionary looked up by `live_doc_ids_for_term`.
    pub(super) fn record_dictionary_lookup() {
        DICTIONARY_LOOKUPS.with(|count| count.set(count.get() + 1));
    }

    /// The segment dictionaries `live_doc_ids_for_term` looked up on this
    /// thread since the last call, which resets the count.
    pub(super) fn take_dictionary_lookups() -> usize {
        DICTIONARY_LOOKUPS.with(|count| count.replace(0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexical::reader::PostingIterator;

    // ---- `.post`-less segments: the `scan_documents_for_term` fallback,
    // ---- Issue #1194 ---------------------------------------------------

    /// Hand-build a segment holding ONLY a `.docs` part — no `.post`, `.dict`
    /// or `.norms` — so [`SegmentReader::postings`] has to take the
    /// `scan_documents_for_term` fallback. `docs` are
    /// `(doc_id, [(field, stored value)])`. Returns the storage and the
    /// `SegmentInfo` so a test can add a `.delmap` before opening the reader.
    fn docs_only_segment(
        segment_id: &str,
        docs: &[(u64, Vec<(&str, crate::data::DataValue)>)],
        has_deletions: bool,
    ) -> (Arc<dyn crate::storage::Storage>, SegmentInfo) {
        use crate::lexical::core::analyzed::BufferedDocument;
        use crate::lexical::index::structures::stored_fields::StoredFieldsWriter;
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
        use crate::storage::structured::StructWriter;

        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let analyzed: Vec<(u64, BufferedDocument)> = docs
            .iter()
            .map(|(doc_id, fields)| {
                let mut doc = BufferedDocument::default();
                for (field, value) in fields {
                    doc.stored_fields
                        .insert((*field).to_string(), value.clone());
                }
                (*doc_id, doc)
            })
            .collect();
        {
            let output = storage
                .create_output(&format!("{segment_id}.docs"))
                .unwrap();
            let mut w = StructWriter::new(output);
            StoredFieldsWriter::write_to(&mut w, &analyzed).unwrap();
            w.close().unwrap();
        }
        assert!(
            !storage.file_exists(&format!("{segment_id}.post")),
            "the fixture must not have a postings part, or the scan fallback is never taken"
        );
        let info = SegmentInfo {
            segment_id: segment_id.to_string(),
            doc_count: docs.len() as u64,
            min_doc_id: docs.iter().map(|d| d.0).min().unwrap_or(0),
            max_doc_id: docs.iter().map(|d| d.0).max().unwrap_or(0),
            generation: 0,
            has_deletions,
            deleted_count: None,
            shard_id: 0,
        };
        (storage, info)
    }

    /// `(doc_id, term_freq, positions)` for every posting `postings(field, term)`
    /// yields on `reader`, in doc-id order.
    fn scan_hits(reader: &SegmentReader, field: &str, term: &str) -> Vec<(u64, u64, Vec<u64>)> {
        let mut hits = Vec::new();
        if let Some(mut iter) = reader.postings(field, term).unwrap() {
            while iter.next().unwrap() {
                hits.push((iter.doc_id(), iter.term_freq(), iter.positions().unwrap()));
            }
        }
        hits
    }

    fn texts(items: &[&str]) -> crate::data::DataValue {
        crate::data::DataValue::TextArray(items.iter().map(|s| (*s).to_string()).collect())
    }

    fn text(s: &str) -> crate::data::DataValue {
        crate::data::DataValue::Text(s.to_string())
    }

    #[test]
    fn scan_fallback_matches_any_element_of_a_text_array() {
        let (storage, info) = docs_only_segment(
            "scan_any",
            &[
                (0, vec![("tags", texts(&["rust", "search engine"]))]),
                (1, vec![("tags", text("rust"))]),
                (2, vec![("other", text("rust"))]),
            ],
            false,
        );
        let reader = SegmentReader::open(info, storage).unwrap();

        // Array element and scalar both match; another field does not.
        assert_eq!(
            scan_hits(&reader, "tags", "rust"),
            vec![(0, 1, vec![0]), (1, 1, vec![0])]
        );
        // Elements are analyzed individually; the second element's tokens
        // start `position_increment_gap` past the first element's last one.
        assert_eq!(
            scan_hits(&reader, "tags", "search"),
            vec![(0, 1, vec![101])]
        );
        assert_eq!(
            scan_hits(&reader, "tags", "engine"),
            vec![(0, 1, vec![102])]
        );
        assert!(scan_hits(&reader, "tags", "missing").is_empty());
        assert!(reader.postings("tags", "missing").unwrap().is_none());
    }

    #[test]
    fn scan_fallback_positions_span_elements_with_the_gap() {
        // Parity with the writer's `TextArray` arm: `foo` sits at
        // 2 (tokens of "hello world") + 100 (gap) = 102, so a phrase across
        // the element boundary needs slop >= gap exactly as on the indexed
        // path (multi_valued_text_test.rs).
        let (storage, info) = docs_only_segment(
            "scan_gap",
            &[(0, vec![("body", texts(&["hello world", "foo bar"]))])],
            false,
        );
        let reader = SegmentReader::open(info, storage).unwrap();
        assert_eq!(scan_hits(&reader, "body", "hello"), vec![(0, 1, vec![0])]);
        assert_eq!(scan_hits(&reader, "body", "world"), vec![(0, 1, vec![1])]);
        assert_eq!(scan_hits(&reader, "body", "foo"), vec![(0, 1, vec![102])]);
        assert_eq!(scan_hits(&reader, "body", "bar"), vec![(0, 1, vec![103])]);
    }

    #[test]
    fn scan_fallback_tf_accumulates_across_elements() {
        // One posting per document; repeated elements raise the term
        // frequency, not the hit count.
        let (storage, info) = docs_only_segment(
            "scan_tf",
            &[(0, vec![("tags", texts(&["rust", "rust tooling"]))])],
            false,
        );
        let reader = SegmentReader::open(info, storage).unwrap();
        assert_eq!(
            scan_hits(&reader, "tags", "rust"),
            vec![(0, 2, vec![0, 101])]
        );
    }

    #[test]
    fn scan_fallback_matches_bool_and_numeric_terms_like_the_writer() {
        use crate::data::DataValue;
        // Before #1194 only `Text` could match on this path; the writer
        // indexes booleans and numbers as terms, so the scan must too.
        let (storage, info) = docs_only_segment(
            "scan_terms",
            &[
                (
                    0,
                    vec![("flag", DataValue::Bool(true)), ("n", DataValue::Int64(42))],
                ),
                (1, vec![("flags", DataValue::BoolArray(vec![true, false]))]),
                (
                    2,
                    vec![
                        ("flags", DataValue::BoolArray(vec![false])),
                        ("f", DataValue::Float64(2.5)),
                    ],
                ),
            ],
            false,
        );
        let reader = SegmentReader::open(info, storage).unwrap();
        assert_eq!(scan_hits(&reader, "flag", "true"), vec![(0, 1, vec![0])]);
        assert_eq!(scan_hits(&reader, "flags", "true"), vec![(1, 1, vec![0])]);
        assert_eq!(
            scan_hits(&reader, "flags", "false"),
            vec![(1, 1, vec![1]), (2, 1, vec![0])]
        );
        assert_eq!(scan_hits(&reader, "n", "42"), vec![(0, 1, vec![0])]);
        assert_eq!(scan_hits(&reader, "f", "2.5"), vec![(2, 1, vec![0])]);
    }

    #[test]
    fn scan_fallback_renumbers_positions_like_the_writer() {
        // `StandardAnalyzer` drops "the" as a stop word; the writer then
        // renumbers the surviving tokens densely (`tokens_to_analyzed_terms`),
        // so `search` is at 1, not at the tokenizer's 2. The old scan used
        // the tokenizer positions and disagreed with the postings.
        let (storage, info) = docs_only_segment(
            "scan_renumber",
            &[(0, vec![("body", text("the rust search"))])],
            false,
        );
        let reader = SegmentReader::open(info, storage).unwrap();
        assert_eq!(scan_hits(&reader, "body", "rust"), vec![(0, 1, vec![0])]);
        assert_eq!(scan_hits(&reader, "body", "search"), vec![(0, 1, vec![1])]);
        assert!(scan_hits(&reader, "body", "the").is_empty());
    }

    /// The `.post`-less half of the #541 invariant (see
    /// `postings_never_yields_a_deleted_document` for the normal path).
    #[test]
    fn scan_fallback_never_yields_a_deleted_document() {
        use crate::maintenance::deletion::{DeletionConfig, DeletionManager};

        let (storage, info) = docs_only_segment(
            "scan_deleted",
            &[
                (0, vec![("body", text("alpha"))]),
                (1, vec![("body", text("alpha"))]),
                (2, vec![("body", texts(&["alpha", "beta"]))]),
            ],
            true,
        );
        let manager = DeletionManager::new(
            DeletionConfig {
                enable_deletion_log: false,
                ..Default::default()
            },
            storage.clone(),
        )
        .unwrap();
        manager
            .initialize_segment(&info.segment_id, info.min_doc_id, info.max_doc_id)
            .unwrap();
        manager
            .delete_document(&info.segment_id, 1, "test")
            .unwrap();
        manager.flush().unwrap();

        let reader = SegmentReader::open(info, storage).unwrap();
        assert_eq!(
            scan_hits(&reader, "body", "alpha"),
            vec![(0, 1, vec![0]), (2, 1, vec![0])]
        );
    }

    // ---- An unreadable `.delmap` is corruption, not "no deletions",
    // ---- Issue #1265 ---------------------------------------------------

    /// A two-document segment with `has_deletions` set and no `.delmap` yet.
    fn segment_marked_deleted(segment_id: &str) -> (Arc<dyn crate::storage::Storage>, SegmentInfo) {
        docs_only_segment(
            segment_id,
            &[
                (0, vec![("body", text("alpha"))]),
                (1, vec![("body", text("alpha"))]),
            ],
            true,
        )
    }

    /// Flushes a real `.delmap` for `info`'s segment with doc 1 deleted, and
    /// returns its bytes.
    fn flush_delmap(storage: &Arc<dyn crate::storage::Storage>, info: &SegmentInfo) -> Vec<u8> {
        use std::io::Read;

        use crate::maintenance::deletion::{DeletionConfig, DeletionManager};

        let manager = DeletionManager::new(
            DeletionConfig {
                enable_deletion_log: false,
                ..Default::default()
            },
            storage.clone(),
        )
        .unwrap();
        manager
            .initialize_segment(&info.segment_id, info.min_doc_id, info.max_doc_id)
            .unwrap();
        manager
            .delete_document(&info.segment_id, 1, "test")
            .unwrap();
        manager.flush().unwrap();

        let mut bytes = Vec::new();
        storage
            .open_input(&format!("{}.delmap", info.segment_id))
            .unwrap()
            .read_to_end(&mut bytes)
            .unwrap();
        bytes
    }

    fn write_delmap(storage: &Arc<dyn crate::storage::Storage>, info: &SegmentInfo, bytes: &[u8]) {
        use std::io::Write;

        let mut output = storage
            .create_output(&format!("{}.delmap", info.segment_id))
            .unwrap();
        output.write_all(bytes).unwrap();
        output.close().unwrap();
    }

    /// Asserts that `info`'s segment refuses to open with a corruption error
    /// naming the segment and containing `what`. Opening it as "no
    /// deletions" would bring its deleted documents back into search results
    /// and counts.
    fn assert_open_refused(
        storage: Arc<dyn crate::storage::Storage>,
        info: SegmentInfo,
        what: &str,
    ) {
        let expected = format!(
            "segment {}: failed to load its deletion bitmap",
            info.segment_id
        );
        match SegmentReader::open(info, storage) {
            Err(LaurusError::Index(msg)) => {
                assert!(
                    msg.contains(&expected),
                    "the error names the segment: {msg}"
                );
                assert!(msg.contains(what), "{msg}");
            }
            Err(other) => panic!("expected an index corruption error, got {other:?}"),
            Ok(_) => panic!("an unreadable deletion bitmap must not open as \"no deletions\""),
        }
    }

    #[test]
    fn a_segment_whose_deletion_bitmap_cannot_be_parsed_refuses_to_open() {
        use crate::storage::structured::StructWriter;

        let (storage, info) = segment_marked_deleted("delmap_bad_magic");
        let output = storage
            .create_output(&format!("{}.delmap", info.segment_id))
            .unwrap();
        let mut w = StructWriter::new(output);
        w.write_u32(0xDEAD_BEEF).unwrap(); // not the "DELB" magic
        w.close().unwrap();

        assert_open_refused(storage, info, "Invalid deletion bitmap format");
    }

    /// The case #1214 made common: one flipped bit in a field nothing else
    /// checks still parses, and only the checksum catches it.
    #[test]
    fn a_segment_whose_deletion_bitmap_fails_its_checksum_refuses_to_open() {
        let (storage, info) = segment_marked_deleted("delmap_flipped");
        let mut bytes = flush_delmap(&storage, &info);
        let reader = SegmentReader::open(info.clone(), storage.clone()).unwrap();
        assert_eq!(reader.doc_count(), 1, "the intact bitmap hides doc 1");

        // magic (4) + version (4) + segment id (1 + len) + total_docs (8) +
        // deleted_count (8), then last_modified.
        let last_modified = 4 + 4 + 1 + info.segment_id.len() + 8 + 8;
        bytes[last_modified] ^= 0x01;
        write_delmap(&storage, &info, &bytes);

        assert_open_refused(storage, info, "checksum mismatch");
    }

    /// A real `.delmap` cut short — what a torn write leaves.
    #[test]
    fn a_segment_whose_deletion_bitmap_is_truncated_refuses_to_open() {
        let (storage, info) = segment_marked_deleted("delmap_truncated");
        let bytes = flush_delmap(&storage, &info);
        write_delmap(&storage, &info, &bytes[..bytes.len() / 2]);

        assert_open_refused(storage, info, "");
    }

    /// `has_deletions` without a `.delmap` file still opens as a segment with
    /// no deletions: a missing bitmap is not a corrupted one.
    #[test]
    fn a_segment_with_no_deletion_bitmap_file_still_opens_as_undeleted() {
        let (storage, info) = segment_marked_deleted("delmap_absent");
        assert!(!storage.file_exists("delmap_absent.delmap"));

        let reader = SegmentReader::open(info, storage).unwrap();
        assert_eq!(reader.doc_count(), 2);
        assert!(!reader.has_effective_deletions());
        assert_eq!(
            scan_hits(&reader, "body", "alpha"),
            vec![(0, 1, vec![0]), (1, 1, vec![0])]
        );
    }

    // ---- Analyzer wiring and the once-per-segment warning, Issue #1196 --

    #[test]
    fn scan_fallback_uses_the_configured_analyzer() {
        use crate::analysis::analyzer::keyword::KeywordAnalyzer;

        // Under `KeywordAnalyzer` the whole value is one term, so the scan
        // must hit `"rust search"` and miss `"rust"` — the inverse of the
        // standard-analyzer result the other tests assert.
        let (storage, info) = docs_only_segment(
            "scan_keyword",
            &[(0, vec![("tags", text("rust search"))])],
            false,
        );
        let reader = SegmentReader::open(info, storage)
            .unwrap()
            .with_analyzer(Arc::new(KeywordAnalyzer::new()));
        assert_eq!(
            scan_hits(&reader, "tags", "rust search"),
            vec![(0, 1, vec![0])]
        );
        assert!(scan_hits(&reader, "tags", "rust").is_empty());
    }

    #[test]
    fn scan_fallback_defaults_to_standard_without_an_analyzer() {
        // A reader opened without `with_analyzer` keeps the historical
        // `StandardAnalyzer` behaviour.
        let (storage, info) = docs_only_segment(
            "scan_default",
            &[(0, vec![("tags", text("rust search"))])],
            false,
        );
        let reader = SegmentReader::open(info, storage).unwrap();
        assert_eq!(scan_hits(&reader, "tags", "rust"), vec![(0, 1, vec![0])]);
        assert_eq!(scan_hits(&reader, "tags", "search"), vec![(0, 1, vec![1])]);
        assert!(scan_hits(&reader, "tags", "rust search").is_empty());
    }

    #[test]
    fn scan_fallback_resolves_a_per_field_analyzer() {
        use crate::analysis::analyzer::keyword::KeywordAnalyzer;
        use crate::analysis::analyzer::per_field::PerFieldAnalyzer;

        // The engine's analyzer: standard by default, keyword for `_id`
        // (`Engine::split_schema`). `_id` lookups against a `.post`-less
        // segment must match the whole id while other fields tokenize.
        let per_field = PerFieldAnalyzer::new(Arc::new(StandardAnalyzer::new().unwrap()));
        per_field.add_analyzer("_id", Arc::new(KeywordAnalyzer::new()));
        let (storage, info) = docs_only_segment(
            "scan_per_field",
            &[(0, vec![("_id", text("doc-1")), ("body", text("doc-1"))])],
            false,
        );
        let reader = SegmentReader::open(info, storage)
            .unwrap()
            .with_analyzer(Arc::new(per_field));
        assert_eq!(scan_hits(&reader, "_id", "doc-1"), vec![(0, 1, vec![0])]);
        assert!(scan_hits(&reader, "_id", "doc").is_empty());
        assert_eq!(scan_hits(&reader, "body", "doc"), vec![(0, 1, vec![0])]);
        assert!(scan_hits(&reader, "body", "doc-1").is_empty());
    }

    #[test]
    fn scan_fallback_warns_once_per_segment() {
        let (storage, info) =
            docs_only_segment("scan_warn", &[(0, vec![("tags", text("rust"))])], false);
        let reader = SegmentReader::open(info, storage).unwrap();
        assert!(!reader.has_warned_missing_postings());
        let _ = reader.postings("tags", "rust").unwrap();
        assert!(reader.has_warned_missing_postings());
        // A second lookup must not re-arm the warning: the flag is a
        // one-way latch per reader instance.
        let _ = reader.postings("tags", "missing").unwrap();
        assert!(reader.has_warned_missing_postings());
    }

    // ---- Term-dictionary authority, Issue #1196 ---------------------------

    #[test]
    fn has_term_dictionary_reflects_the_dict_file() {
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::inverted::{InvertedIndex, InvertedIndexConfig};
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        // The `.docs`-only fixture has no dictionary ...
        let (storage, info) =
            docs_only_segment("scan_no_dict", &[(0, vec![("tags", text("rust"))])], false);
        assert!(
            !SegmentReader::open(info, storage)
                .unwrap()
                .has_term_dictionary()
        );

        // ... while a writer-built segment always carries one, so a reader
        // over it stays authoritative.
        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage.clone(), InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        writer
            .add_document(crate::Document::builder().add_text("body", "alpha").build())
            .unwrap();
        writer.commit().unwrap();
        let reader = index.reader().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        assert!(
            inverted.segment_readers()[0]
                .read()
                .unwrap()
                .has_term_dictionary()
        );
        assert!(inverted.term_info_is_authoritative());
    }

    /// Issue #1965: a segment without a postings part builds each term's list
    /// from all its stored documents, so `docs_of_matching_terms` checks the
    /// thread's current interrupt before every matching term there, not only
    /// once the lists read hold `CHECK_INTERVAL` documents: an expansion over
    /// two terms stops at the first.
    #[test]
    fn docs_of_matching_terms_without_postings_checks_before_every_term() {
        use crate::engine::interrupt::{CancelFlag, Interrupt, Site, test_hooks};
        use crate::lexical::index::structures::dictionary::TermDictionaryBuilder;

        let (storage, info) = docs_only_segment(
            "scan_interrupt",
            &[
                (0, vec![("body", text("alpha"))]),
                (1, vec![("body", text("alps"))]),
                (2, vec![("body", text("beta"))]),
            ],
            false,
        );
        let mut builder = TermDictionaryBuilder::new();
        for key in ["body:alpha", "body:alps", "body:beta"] {
            builder.add_term(key.to_string(), TermInfo::new(0, 0, 1, 1));
        }
        let segment = open_with_dictionary(&storage, info, Arc::new(builder.build().unwrap()));

        let flag = CancelFlag::new();
        let interrupt = Interrupt::never().cancelled_by(&flag);
        let _entered = interrupt.enter();
        assert_eq!(
            docs_with_prefix(&segment, "al").unwrap(),
            vec![0, 1],
            "flag down"
        );

        let armed = test_hooks::arm(&flag, Some(Site::Postings));
        let err = docs_with_prefix(&segment, "al").unwrap_err();
        assert!(matches!(err, LaurusError::OperationCancelled(_)), "{err:?}");
        assert_eq!(armed.stops(), [Site::Postings]);
    }

    /// Fetching a segment's dictionary, asking whether it has one, settling
    /// term-info authority and enumerating terms all use the dictionary
    /// loaded first (Issue #1423). `term_dictionary` and
    /// `has_term_dictionary` used to read `.dict` again on every call, so a
    /// reader settling authority parsed every segment's dictionary anew.
    #[test]
    fn the_term_dictionary_is_read_once() {
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::inverted::{InvertedIndex, InvertedIndexConfig};
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage, InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        writer
            .add_document(crate::Document::builder().add_text("body", "alpha").build())
            .unwrap();
        writer.commit().unwrap();
        let reader = index.reader().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        let dictionary = || {
            inverted.segment_readers()[0]
                .read()
                .unwrap()
                .term_dictionary()
                .unwrap()
                .unwrap()
        };

        let first = dictionary();
        assert!(Arc::ptr_eq(&first, &dictionary()));
        assert!(
            inverted.segment_readers()[0]
                .read()
                .unwrap()
                .has_term_dictionary()
        );
        assert!(inverted.term_info_is_authoritative());
        assert!(inverted.terms("body").unwrap().is_some());
        assert!(Arc::ptr_eq(&first, &dictionary()));
    }

    // ---- Segment readers kept across the readers an index builds,
    // ---- Issue #1423 ---------------------------------------------------

    /// A `.delmap` rewritten under an unchanged `SegmentInfo` is read again:
    /// `deleted_count` counts only the deletions of documents the segment
    /// holds, so the metadata alone cannot say the bitmap is unchanged. The
    /// reader built before keeps the deletions of its snapshot, both share
    /// the segment's core, and a build with nothing changed keeps the reader.
    #[test]
    fn a_rewritten_delmap_under_an_unchanged_segment_info_is_read_again() {
        let (storage, info) = segment_marked_deleted("rewritten_delmap");
        let cache = SegmentReaderCache::default();
        let segment = || {
            let reader = InvertedIndexReader::with_segment_cache(
                storage.clone(),
                InvertedIndexReaderConfig::default(),
                &cache,
                || Ok(vec![info.clone()]),
            )
            .unwrap();
            Arc::clone(&reader.segment_readers()[0])
        };

        let before = segment();
        flush_delmap(&storage, &info);
        let after = segment();

        assert!(!before.read().unwrap().is_deleted(1).unwrap());
        assert!(after.read().unwrap().is_deleted(1).unwrap());
        assert!(Arc::ptr_eq(
            before.read().unwrap().core(),
            after.read().unwrap().core()
        ));
        assert!(Arc::ptr_eq(&after, &segment()));
    }

    /// A cache build keeps exactly the segments it was given, so a segment
    /// that left the snapshot is freed once no reader uses it, while a failed
    /// build keeps what the cache held.
    #[test]
    fn a_cache_build_keeps_only_the_segments_it_was_given() {
        let (a_storage, a) = docs_only_segment("cache_a", &[(0, vec![("body", text("x"))])], false);
        let (b_storage, b) = docs_only_segment("cache_b", &[(1, vec![("body", text("y"))])], false);
        let open = |info: &SegmentInfo,
                    cached: Option<&Arc<RwLock<SegmentReader>>>,
                    _lease: &mut dyn FnMut() -> Arc<SegmentLease>|
         -> Result<Arc<RwLock<SegmentReader>>> {
            if let Some(cached) = cached {
                return Ok(Arc::clone(cached));
            }
            let storage = if info.segment_id == a.segment_id {
                &a_storage
            } else {
                &b_storage
            };
            Ok(Arc::new(RwLock::new(SegmentReader::open(
                info.clone(),
                storage.clone(),
            )?)))
        };
        let cache = SegmentReaderCache::default();

        let (_, first) = cache
            .build(|| Ok(vec![a.clone(), b.clone()]), open, |_, _| {})
            .unwrap();
        let a_reader = Arc::downgrade(&first[0]);
        let b_reader = Arc::clone(&first[1]);
        drop(first);

        let failed = cache.build(
            || Err(LaurusError::index("no snapshot")),
            open,
            |_, _| unreachable!("there is no reader to make ready"),
        );
        assert!(failed.is_err());
        assert_eq!(cache.len(), 2);
        assert!(a_reader.upgrade().is_some());

        let (_, second) = cache
            .build(|| Ok(vec![b.clone()]), open, |_, _| {})
            .unwrap();
        assert_eq!(cache.len(), 1);
        assert!(a_reader.upgrade().is_none());
        assert!(Arc::ptr_eq(&second[0], &b_reader));
    }

    // ---- Leases on the files of replaced segments, Issue #1680 ---------

    /// Whether any file of `segment_id` is on `storage`.
    fn has_segment_files(storage: &Arc<dyn crate::storage::Storage>, segment_id: &str) -> bool {
        let prefix = format!("{segment_id}.");
        storage
            .list_files()
            .unwrap()
            .iter()
            .any(|file| file.starts_with(&prefix))
    }

    /// A reader of `info` built through `cache`, as `InvertedIndex::reader`
    /// builds them.
    fn cached_reader(
        storage: &Arc<dyn crate::storage::Storage>,
        cache: &SegmentReaderCache,
        info: &SegmentInfo,
    ) -> InvertedIndexReader {
        InvertedIndexReader::with_segment_cache(
            storage.clone(),
            InvertedIndexReaderConfig::default(),
            cache,
            || Ok(vec![info.clone()]),
        )
        .unwrap()
    }

    /// A retire takes the lock a build holds while it lists and opens the
    /// segments, so a build that listed a segment before a merge retired it
    /// has opened the segment's lease by the time the retire looks: the
    /// files stay for the reader it built. Dropping that reader records the
    /// segment as released, and the writer side's drain deletes the files
    /// (Issue #1848).
    ///
    /// Right after the build lists the segment, a hook runs the retire on
    /// another thread and waits for its first event: the retire finds the
    /// cache locked, reports `waiting` and waits.
    #[test]
    fn a_retire_waits_for_a_build_that_listed_the_segment() {
        use std::cell::RefCell;
        use std::rc::Rc;
        use std::sync::mpsc;
        use std::time::Duration;

        use crate::lexical::index::inverted::segment_reader_cache::test_hooks;
        use crate::lexical::reader::LexicalIndexReader as _;

        let (storage, info) =
            docs_only_segment("retire_wait", &[(0, vec![("body", text("x"))])], false);
        let cache = Arc::new(SegmentReaderCache::default());
        let retirer = Rc::new(RefCell::new(None));
        {
            let cache = Arc::clone(&cache);
            let segment_id = info.segment_id.clone();
            let retirer = Rc::clone(&retirer);
            test_hooks::set_after_snapshot(move || {
                let (events, received) = mpsc::channel();
                let handle = std::thread::spawn(move || {
                    let waiting = events.clone();
                    test_hooks::set_when_retire_waits(move || {
                        let _ = waiting.send("waiting");
                    });
                    cache.retire(&[], &[segment_id]);
                    let _ = events.send("retired");
                });
                let first = received.recv_timeout(Duration::from_secs(60)).ok();
                *retirer.borrow_mut() = Some((handle, received, first));
            });
        }

        let reader = cached_reader(&storage, &cache, &info);
        let (handle, received, first) = retirer
            .borrow_mut()
            .take()
            .expect("the hook after the snapshot runs");
        handle.join().unwrap();
        let events: Vec<&str> = first.into_iter().chain(received.try_iter()).collect();
        assert_eq!(
            events,
            ["waiting", "retired"],
            "the retire waits for the build"
        );
        assert!(
            cache.released().is_empty(),
            "the build's reader holds the lease"
        );
        assert!(has_segment_files(&storage, &info.segment_id));
        assert!(reader.document(0).unwrap().is_some());

        drop(reader);
        assert!(has_segment_files(&storage, &info.segment_id));
        assert_eq!(cache.released(), std::slice::from_ref(&info.segment_id));
        cache.delete_released(storage.as_ref());
        assert!(!has_segment_files(&storage, &info.segment_id));
    }

    /// Every core of a segment holds one lease, kept by the cache even
    /// across `clear()`: once the segment is retired, it is released only
    /// when the last core is dropped, whichever core goes first, and a drain
    /// deletes its files then (Issue #1848).
    #[test]
    fn a_retired_segment_keeps_its_files_until_its_last_core_is_dropped() {
        use crate::lexical::reader::LexicalIndexReader as _;

        let (storage, info) =
            docs_only_segment("two_cores", &[(0, vec![("body", text("x"))])], false);
        let cache = SegmentReaderCache::default();
        let first = cached_reader(&storage, &cache, &info);
        cache.clear();
        let second = cached_reader(&storage, &cache, &info);
        assert!(!Arc::ptr_eq(
            first.segment_readers()[0].read().unwrap().core(),
            second.segment_readers()[0].read().unwrap().core()
        ));

        cache.retire(&[], std::slice::from_ref(&info.segment_id));
        assert!(cache.released().is_empty(), "the readers hold the lease");
        drop(second);
        cache.delete_released(storage.as_ref());
        assert!(
            has_segment_files(&storage, &info.segment_id),
            "the files go with the newer core while the older one reads them"
        );
        assert!(first.document(0).unwrap().is_some());

        drop(first);
        assert!(
            has_segment_files(&storage, &info.segment_id),
            "dropping the last core deletes nothing"
        );
        cache.delete_released(storage.as_ref());
        assert!(!has_segment_files(&storage, &info.segment_id));
    }

    // ---- Released segments deleted from the writer's side, Issue #1848 --

    /// Dropping the last core of a retired segment does no storage I/O: it
    /// records the segment as released, and the files stay until a drain.
    /// The last core can be a search's, which should not pay for deleting
    /// them.
    #[test]
    fn dropping_the_last_core_of_a_retired_segment_does_no_storage_io() {
        use crate::storage::manifest::test_support::CountIo;

        let (inner, info) = docs_only_segment("no_io", &[(0, vec![("body", text("x"))])], false);
        let counting = Arc::new(CountIo::new(inner));
        let storage: Arc<dyn crate::storage::Storage> = counting.clone();
        let cache = SegmentReaderCache::default();
        let reader = cached_reader(&storage, &cache, &info);
        cache.retire(&[], std::slice::from_ref(&info.segment_id));
        let before = counting.counts();

        drop(reader);
        assert_eq!(
            counting.counts(),
            before,
            "dropping the last core listed or deleted"
        );
        assert!(has_segment_files(&storage, &info.segment_id));
        assert_eq!(cache.released(), std::slice::from_ref(&info.segment_id));
    }

    /// A lease that outlives its cache records nothing and deletes nothing:
    /// the next open's orphan sweep removes the files.
    #[test]
    fn a_lease_that_outlives_its_cache_deletes_nothing() {
        use crate::storage::manifest::test_support::CountIo;

        let (inner, info) = docs_only_segment("outlived", &[(0, vec![("body", text("x"))])], false);
        let counting = Arc::new(CountIo::new(inner));
        let storage: Arc<dyn crate::storage::Storage> = counting.clone();
        let cache = SegmentReaderCache::default();
        let reader = cached_reader(&storage, &cache, &info);
        cache.retire(&[], std::slice::from_ref(&info.segment_id));
        drop(cache);
        let before = counting.counts();

        drop(reader);
        assert_eq!(counting.counts(), before);
        assert!(has_segment_files(&storage, &info.segment_id));
    }

    /// A drain lists the storage once, however many segments are released,
    /// and deletes every file of each, and nothing else. Listing once per
    /// segment read the whole directory again for each one.
    #[test]
    fn a_drain_lists_the_storage_once_for_every_released_segment() {
        use crate::storage::manifest::test_support::{CountIo, write_file};
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let counting = Arc::new(CountIo::new(Arc::new(MemoryStorage::new(
            MemoryStorageConfig::default(),
        ))));
        let storage: Arc<dyn crate::storage::Storage> = counting.clone();
        for name in [
            "segment_000001.cfs",
            "segment_000001.delmap",
            "segment_000002.post",
            "segment_000002.body.bkd",
            "merged_3.cfs",
            "segment_0000010.cfs",
            "segments.json",
        ] {
            write_file(storage.as_ref(), name, b"x");
        }
        let cache = SegmentReaderCache::default();
        let released: Vec<String> = ["segment_000001", "segment_000002", "merged_3"]
            .map(String::from)
            .to_vec();
        // No reader holds them, so the retire releases them at once.
        cache.retire(&[], &released);
        let (listings, deletions) = counting.counts();

        cache.delete_released(storage.as_ref());
        assert_eq!(
            counting.counts(),
            (listings + 1, deletions + 5),
            "one listing, and one deletion per file of the released segments"
        );
        let mut left = storage.list_files().unwrap();
        left.sort();
        assert_eq!(left, ["segment_0000010.cfs", "segments.json"]);
        assert!(cache.released().is_empty());
    }

    /// A drain with nothing released does no I/O, so a commit with nothing to
    /// delete costs nothing more.
    #[test]
    fn a_drain_with_nothing_released_does_no_io() {
        use crate::storage::manifest::test_support::CountIo;
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let counting = CountIo::new(Arc::new(MemoryStorage::new(MemoryStorageConfig::default())));
        SegmentReaderCache::default().delete_released(&counting);
        assert_eq!(counting.counts(), (0, 0));
    }

    /// A lease dropped inside a build, with the cache's lock held, records
    /// its segment, and a drain there returns: neither takes the cache's
    /// lock. The build runs on another thread, so that a deadlock fails the
    /// test at the timeout instead of hanging it.
    #[test]
    fn a_lease_dropped_and_a_drain_inside_a_build_do_not_deadlock() {
        use std::sync::mpsc;
        use std::time::Duration;

        use crate::lexical::index::inverted::segment_reader_cache::test_hooks;

        let (storage, info) =
            docs_only_segment("in_build", &[(0, vec![("body", text("x"))])], false);
        let (other_storage, other) =
            docs_only_segment("in_build_other", &[(1, vec![("body", text("y"))])], false);
        let cache = Arc::new(SegmentReaderCache::default());
        let held = cached_reader(&storage, &cache, &info);
        cache.retire(&[], std::slice::from_ref(&info.segment_id));

        let (done, finished) = mpsc::channel();
        {
            let cache = Arc::clone(&cache);
            let storage = storage.clone();
            std::thread::spawn(move || {
                {
                    let cache = Arc::clone(&cache);
                    test_hooks::set_after_snapshot(move || {
                        drop(held);
                        cache.delete_released(storage.as_ref());
                    });
                }
                let reader = cached_reader(&other_storage, &cache, &other);
                let _ = done.send(reader.segment_readers().len());
            });
        }
        assert_eq!(
            finished.recv_timeout(Duration::from_secs(30)),
            Ok(1),
            "a lease dropped and a drain inside a build deadlocked"
        );
        assert!(cache.released().is_empty());
        assert!(!has_segment_files(&storage, &info.segment_id));
    }

    /// `InvertedIndexReader::new` opens every segment anew, so the readers it
    /// builds share nothing; only an index's own readers share segments.
    #[test]
    fn inverted_index_reader_new_does_not_share_segment_readers() {
        let (storage, info) =
            docs_only_segment("unshared", &[(0, vec![("body", text("x"))])], false);
        let open = || {
            let reader = InvertedIndexReader::new(
                vec![info.clone()],
                storage.clone(),
                InvertedIndexReaderConfig::default(),
            )
            .unwrap();
            Arc::clone(&reader.segment_readers()[0])
        };
        let (first, second) = (open(), open());
        assert!(!Arc::ptr_eq(
            first.read().unwrap().core(),
            second.read().unwrap().core()
        ));
    }

    #[test]
    fn reader_with_a_dictionary_less_segment_is_not_authoritative() {
        use crate::lexical::query::term::TermQuery;

        let (storage, info) =
            docs_only_segment("scan_partial", &[(0, vec![("tags", text("rust"))])], false);
        let partial = InvertedIndexReader::new(
            vec![info],
            storage.clone(),
            InvertedIndexReaderConfig::default(),
        )
        .unwrap();
        assert!(!partial.term_info_is_authoritative());
        // The dictionary cannot prove emptiness here, so the query must be
        // handed to the matcher (which then takes the scan).
        assert!(!TermQuery::new("tags", "rust").is_empty(&partial).unwrap());
        assert!(
            !TermQuery::new("tags", "missing")
                .is_empty(&partial)
                .unwrap()
        );

        // No segments at all: vacuously authoritative, and an unknown term
        // is empty as before.
        let empty = InvertedIndexReader::new(vec![], storage, InvertedIndexReaderConfig::default())
            .unwrap();
        assert!(empty.term_info_is_authoritative());
        assert!(TermQuery::new("tags", "rust").is_empty(&empty).unwrap());
    }

    // ---- Direct term lookup, Issue #1420 -----------------------------------

    /// An index with one committed segment per entry of `commits`, each
    /// listing `(doc_id, _id)` pairs, then `deletions` committed on their own.
    fn index_with_id_segments(
        commits: &[&[(u64, &str)]],
        deletions: &[u64],
    ) -> crate::lexical::index::inverted::InvertedIndex {
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::inverted::{InvertedIndex, InvertedIndexConfig};
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage, InvertedIndexConfig::default()).unwrap();
        for commit in commits {
            let mut writer = index.writer().unwrap();
            for (doc_id, id) in *commit {
                let doc = crate::Document::builder()
                    .add_text("_id", *id)
                    .add_text("body", "alpha")
                    .build();
                writer.upsert_document(*doc_id, doc).unwrap();
            }
            writer.commit().unwrap();
        }
        if !deletions.is_empty() {
            let mut writer = index.writer().unwrap();
            for doc_id in deletions {
                writer.delete_document(*doc_id).unwrap();
            }
            writer.commit().unwrap();
        }
        index
    }

    /// The doc ids an unbounded `TermQuery` search returns, sorted.
    fn searched_ids(
        index: &crate::lexical::index::inverted::InvertedIndex,
        field: &str,
        term: &str,
    ) -> Vec<u64> {
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::query::term::TermQuery;
        use crate::lexical::search::searcher::LexicalSearchRequest;

        let request = LexicalSearchRequest::new(Box::new(TermQuery::new(field, term)))
            .limit(usize::MAX)
            .load_documents(false);
        let mut ids: Vec<u64> = index
            .searcher()
            .unwrap()
            .search(request)
            .unwrap()
            .hits
            .into_iter()
            .map(|hit| hit.doc_id)
            .collect();
        ids.sort_unstable();
        ids
    }

    /// What `live_doc_ids_for_term` returns over a fresh reader, sorted.
    fn looked_up_ids(
        index: &crate::lexical::index::inverted::InvertedIndex,
        field: &str,
        term: &str,
    ) -> Option<Vec<u64>> {
        use crate::lexical::index::LexicalIndex;

        let reader = index.reader().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        let mut ids = inverted.live_doc_ids_for_term(field, term).unwrap()?;
        ids.sort_unstable();
        Some(ids)
    }

    #[test]
    fn live_doc_ids_for_term_matches_the_term_query_search() {
        // "ida" has a copy in the first and the third segment (two chunks of
        // one id), "idb" only in the second; "idc" is in no segment.
        let index = index_with_id_segments(
            &[&[(0, "ida"), (1, "idb")], &[(2, "idb")], &[(3, "ida")]],
            &[],
        );
        for (term, expected) in [("ida", vec![0, 3]), ("idb", vec![1, 2]), ("idc", vec![])] {
            assert_eq!(
                searched_ids(&index, "_id", term),
                expected,
                "search for {term}"
            );
            assert_eq!(
                looked_up_ids(&index, "_id", term),
                Some(expected),
                "lookup for {term}"
            );
        }
        // Another field's term is not mistaken for an `_id`.
        assert_eq!(looked_up_ids(&index, "_id", "alpha"), Some(vec![]));
        assert_eq!(
            looked_up_ids(&index, "body", "alpha"),
            Some(vec![0, 1, 2, 3])
        );
    }

    #[test]
    fn live_doc_ids_for_term_skips_committed_deletions() {
        let index = index_with_id_segments(&[&[(0, "ida")], &[(1, "ida")]], &[0]);
        assert_eq!(searched_ids(&index, "_id", "ida"), vec![1]);
        assert_eq!(looked_up_ids(&index, "_id", "ida"), Some(vec![1]));
    }

    /// A lookup reads its lists past the posting caches (Issue #2084): it
    /// leaves nothing in them, does not count as a hit or a miss, and does
    /// not touch a list that a search has cached. It gives what a search
    /// gives, for a list of several blocks with deletions too.
    #[test]
    fn live_doc_ids_for_term_leaves_the_posting_caches_alone() {
        use crate::lexical::index::LexicalIndex;

        let ids: Vec<(u64, String)> = (0..300u64).map(|i| (i, format!("id{i:03}"))).collect();
        let refs: Vec<(u64, &str)> = ids.iter().map(|(doc, id)| (*doc, id.as_str())).collect();
        // The first and the last document of the list, both sides of a
        // block's edge, and one inside a block.
        let deleted = [0u64, 60, 127, 128, 299];
        let index = index_with_id_segments(&[refs.as_slice(), &[(300, "id300")]], &deleted);
        let reader = index.reader().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        assert_eq!(inverted.segment_count(), 2);
        let caches = || -> Vec<(usize, usize, u64, u64)> {
            inverted
                .segment_readers()
                .iter()
                .map(|segment| {
                    let segment = segment.read().unwrap();
                    assert!(segment.posting_cache.is_enabled());
                    let stats = segment.posting_cache_stats();
                    let cache = &segment.posting_cache;
                    (cache.len(), cache.bytes(), stats.hits, stats.misses)
                })
                .collect()
        };

        let live: Vec<u64> = (0..=300).filter(|id| !deleted.contains(id)).collect();
        let look_up_all = || {
            for (doc, id) in &refs {
                let expected = if deleted.contains(doc) {
                    vec![]
                } else {
                    vec![*doc]
                };
                let found = inverted.live_doc_ids_for_term("_id", id).unwrap();
                assert_eq!(found, Some(expected), "{id}");
            }
            let found = inverted.live_doc_ids_for_term("body", "alpha").unwrap();
            assert_eq!(found, Some(live.clone()));
        };
        look_up_all();
        assert_eq!(caches(), [(0, 0, 0, 0); 2]);

        assert_eq!(searched_ids(&index, "body", "alpha"), live);
        let searched = caches();
        assert!(searched.iter().all(|cache| cache.0 == 1), "{searched:?}");
        look_up_all();
        assert_eq!(caches(), searched);
    }

    /// A segment that has lost its postings part, but not its dictionary,
    /// answers a lookup from its stored documents (Issue #1196).
    #[test]
    fn live_doc_ids_of_a_segment_without_postings_come_from_its_documents() {
        let (storage, info, _) = segment_with_alphas_and_betas(false);
        let ids_of = |segment: &SegmentReader, term: &str| {
            let term_info = segment.term_info("body", term).unwrap().unwrap();
            let mut ids = vec![7];
            segment
                .live_doc_ids_with_term_info("body", term, &term_info, &mut ids)
                .unwrap();
            ids
        };
        let whole = SegmentReader::open(info.clone(), storage.clone()).unwrap();
        let expected: Vec<Vec<u64>> = ["alpha", "beta"].map(|t| ids_of(&whole, t)).to_vec();
        assert!(expected.iter().all(|ids| ids[0] == 7 && ids.len() > 1));
        assert!(!whole.has_warned_missing_postings());

        storage
            .delete_file(&format!("{}.post", info.segment_id))
            .unwrap();
        let lost = SegmentReader::open(info, storage).unwrap();
        for (term, expected) in ["alpha", "beta"].iter().zip(&expected) {
            assert_eq!(&ids_of(&lost, term), expected, "{term}");
        }
        assert!(lost.has_warned_missing_postings());
    }

    #[test]
    fn live_doc_ids_for_term_defers_to_a_search_without_every_dictionary() {
        let (storage, info) =
            docs_only_segment("lookup_no_dict", &[(0, vec![("_id", text("ida"))])], false);
        let reader =
            InvertedIndexReader::new(vec![info], storage, InvertedIndexReaderConfig::default())
                .unwrap();
        assert_eq!(reader.live_doc_ids_for_term("_id", "ida").unwrap(), None);
        assert_eq!(reader.term_info_complete.get(), Some(&false));
    }

    #[test]
    fn live_doc_ids_for_term_settles_term_info_authority() {
        use crate::lexical::index::LexicalIndex;

        let index = index_with_id_segments(&[&[(0, "ida")], &[(1, "idb")]], &[]);
        let reader = index.reader().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        assert!(inverted.term_info_complete.get().is_none());
        inverted.live_doc_ids_for_term("_id", "ida").unwrap();
        // The search path's authority check now answers without reading the
        // dictionaries again.
        assert_eq!(inverted.term_info_complete.get(), Some(&true));
        assert!(inverted.term_info_is_authoritative());
    }

    #[test]
    fn live_doc_ids_for_term_fails_on_a_closed_reader() {
        use crate::lexical::reader::LexicalIndexReader;

        let index = index_with_id_segments(&[&[(0, "ida")]], &[]);
        let reader = crate::lexical::index::LexicalIndex::reader(&index).unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        // Clones share the closed flag.
        inverted.clone().close().unwrap();
        assert!(inverted.live_doc_ids_for_term("_id", "ida").is_err());
    }

    /// Issue #550: an existing id is looked up only in the segments whose own
    /// `_id` filter may hold it, not in every segment's dictionary.
    #[test]
    fn live_doc_ids_for_term_looks_an_id_up_only_where_its_segment_filter_may_hold_it() {
        use crate::lexical::index::LexicalIndex;

        // Eight segments of 50 ids each: an auto-merge starts only once the
        // count exceeds `max_segments` (100 by default), so none joins them.
        let ids: Vec<Vec<(u64, String)>> = (0..8u64)
            .map(|s| {
                (0..50u64)
                    .map(|i| (s * 50 + i, format!("s{s}i{i}")))
                    .collect()
            })
            .collect();
        let refs: Vec<Vec<(u64, &str)>> = ids
            .iter()
            .map(|segment| {
                segment
                    .iter()
                    .map(|(doc, id)| (*doc, id.as_str()))
                    .collect()
            })
            .collect();
        let commits: Vec<&[(u64, &str)]> = refs.iter().map(Vec::as_slice).collect();
        let index = index_with_id_segments(&commits, &[]);
        let reader = index.reader().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        assert_eq!(inverted.segment_count(), 8);

        test_hooks::take_dictionary_lookups();
        let mut lookups = Vec::new();
        for s in 0..8u64 {
            for i in [0u64, 17, 49] {
                assert_eq!(
                    inverted
                        .live_doc_ids_for_term("_id", &format!("s{s}i{i}"))
                        .unwrap(),
                    Some(vec![s * 50 + i]),
                    "s{s}i{i}"
                );
                lookups.push(test_hooks::take_dictionary_lookups());
            }
        }
        // The segment holding the id, and now and then one more for a false
        // positive (under 2% per segment). Probing every dictionary would
        // be 8 each.
        assert!(lookups.iter().all(|&n| n >= 1), "{lookups:?}");
        assert!(
            lookups.iter().sum::<usize>() <= lookups.len() + 3,
            "{lookups:?}"
        );
    }

    /// Issue #550: resolving an existing id scans one dictionary block, in
    /// the segment that holds it: the postings are read from the entry the
    /// lookup found, not looked up a second time.
    #[test]
    fn live_doc_ids_for_term_reads_the_postings_of_the_entry_it_found() {
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::structures::dictionary::take_block_scans;

        let ids: Vec<(u64, String)> = (0..300u64).map(|i| (i, format!("id{i:04}"))).collect();
        let refs: Vec<(u64, &str)> = ids.iter().map(|(doc, id)| (*doc, id.as_str())).collect();
        let index = index_with_id_segments(&[refs.as_slice()], &[]);
        let reader = index.reader().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();

        take_block_scans();
        for (doc, id) in &refs {
            assert_eq!(
                inverted.live_doc_ids_for_term("_id", id).unwrap(),
                Some(vec![*doc]),
                "{id}"
            );
            assert_eq!(take_block_scans(), 1, "{id}");
        }
    }

    /// A word of 2 to 6 letters over "abcde", from an LCG: many words share
    /// a prefix, or lie within an edit or two of each other.
    fn lcg_word(state: &mut u64) -> String {
        let mut next = || {
            *state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (*state >> 33) as usize
        };
        let len = 2 + next() % 5;
        (0..len)
            .map(|_| (b'a' + (next() % 5) as u8) as char)
            .collect()
    }

    /// Issue #550: multi-term expansion walks a segment's dictionary with a
    /// cursor. Prefix, fuzzy and regexp expansion find what a brute-force
    /// pass over every term of the field finds, under a short field name and
    /// under one of 16 bytes or more, whose blocks the block index cannot
    /// tell apart; the documents of the matches are those of their
    /// postings; and no term is looked up.
    ///
    /// Issue #1946: fuzzy expansion passes over the terms under a prefix its
    /// automaton rejects, so it runs over 0 to 3 edits (3 has no walker),
    /// fixed prefixes of 0 to 3 characters, both transposition settings, a
    /// multibyte pattern and one too long for the automaton, among terms of
    /// multibyte characters and terms longer than 16 bytes.
    #[test]
    fn expansion_matches_a_brute_force_pass_over_every_term() {
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::inverted::core::automaton::{
            Automaton, LevenshteinAutomaton, PrefixAutomaton, RegexAutomaton,
        };
        use crate::lexical::index::inverted::{InvertedIndex, InvertedIndexConfig};
        use crate::lexical::index::structures::dictionary::take_block_scans;
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        const LONG: &str = "a_field_named_at_length";
        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage, InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        for _ in 0..300 {
            let mut words = |count: usize| {
                (0..count)
                    .map(|_| lcg_word(&mut state))
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            let (mut body, mut long) = (words(6), words(6));
            // Multibyte words and words longer than 16 bytes, made of the
            // same letters as the others.
            let mut word = lcg_word(&mut state);
            word = word.replace('a', "é").replace('b', "日");
            body = format!("{body} {word} {}", lcg_word(&mut state).repeat(5));
            long = format!("{long} {word}");
            writer
                .add_document(
                    crate::Document::builder()
                        .add_text("body", body)
                        .add_text(LONG, long)
                        .build(),
                )
                .unwrap();
        }
        writer.commit().unwrap();
        let reader = index.reader().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        assert_eq!(inverted.segment_readers().len(), 1);
        let segment = inverted.segment_readers()[0].read().unwrap();
        let dictionary = segment.term_dictionary().unwrap().unwrap();

        let mut automata: Vec<(String, Box<dyn Automaton>)> = Vec::new();
        for prefix in ["", "a", "ab", "abc", "e", "eeeeee", "z"] {
            automata.push((
                format!("prefix {prefix:?}"),
                Box::new(PrefixAutomaton::new(prefix)),
            ));
        }
        let too_long = "abcde".repeat(26);
        for pattern in ["abcd", "cab", "ddde", "é日c", too_long.as_str()] {
            for edits in 0..=3 {
                for prefix_length in 0..=3 {
                    for transpositions in [true, false] {
                        automata.push((
                            format!(
                                "fuzzy {pattern}~{edits}, prefix {prefix_length}, transpositions {transpositions}"
                            ),
                            Box::new(LevenshteinAutomaton::new(
                                pattern,
                                edits,
                                prefix_length,
                                transpositions,
                            )),
                        ));
                    }
                }
            }
        }
        for pattern in ["a.c.*", "[bd]+", ".*e", "ab(c|d)e?"] {
            automata.push((
                format!("regexp {pattern}"),
                Box::new(RegexAutomaton::new(pattern).unwrap()),
            ));
        }

        let mut matched = 0;
        for field in ["body", LONG] {
            let prefix = format!("{field}:");
            let terms: Vec<(String, u64)> = dictionary
                .iter()
                .filter_map(|(key, info)| {
                    key.strip_prefix(&prefix)
                        .map(|term| (term.to_string(), info.doc_frequency))
                })
                .collect();
            assert!(terms.len() > 3 * 128, "{field}: {} terms", terms.len());
            assert!(
                terms.iter().any(|(term, _)| term.contains('日')),
                "{field}: multibyte terms"
            );
            for (label, automaton) in &automata {
                let expected: Vec<(String, u64)> = terms
                    .iter()
                    .filter(|(term, _)| automaton.matches(term))
                    .map(|(term, doc_frequency)| (term.to_string(), *doc_frequency))
                    .collect();
                let mut docs = RoaringTreemap::new();
                for (term, _) in &expected {
                    let mut postings = segment.postings(field, term).unwrap().unwrap();
                    while postings.next().unwrap() {
                        docs.insert(postings.doc_id());
                    }
                }
                matched += expected.len();

                take_block_scans();
                assert_eq!(
                    segment.matching_terms(field, automaton.as_ref()).unwrap(),
                    expected,
                    "{field}, {label}"
                );
                assert_eq!(
                    segment
                        .docs_of_matching_terms(field, automaton.as_ref())
                        .unwrap(),
                    docs,
                    "{field}, {label}"
                );
                assert_eq!(
                    take_block_scans(),
                    0,
                    "{field}, {label}: no term is looked up"
                );
            }
        }
        assert!(matched > 1_000, "the automata match terms: {matched}");
        let body_terms = dictionary
            .iter()
            .filter(|(key, _)| key.starts_with("body:") && key.len() > "body:".len() + 16)
            .count();
        assert!(body_terms > 0, "terms longer than 16 bytes");
    }

    /// A reader over one segment of 300 documents whose `body` holds 8
    /// words of [`lcg_word`].
    fn lcg_reader() -> Arc<dyn crate::lexical::LexicalIndexReader> {
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::inverted::{InvertedIndex, InvertedIndexConfig};
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage, InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for _ in 0..300 {
            let body = (0..8)
                .map(|_| lcg_word(&mut state))
                .collect::<Vec<_>>()
                .join(" ");
            writer
                .add_document(crate::Document::builder().add_text("body", body).build())
                .unwrap();
        }
        writer.commit().unwrap();
        index.reader().unwrap()
    }

    /// Issue #1946: a fuzzy walk checks fewer terms than the field holds,
    /// passing over those under a prefix its automaton rejects; compares a
    /// key with the start of its range only where the front coding does not
    /// tell that the key is in range; and runs the automaton over fewer
    /// characters than checking the same terms afresh does, resuming from
    /// what a term shares with the term checked before it. It finds what a
    /// brute-force pass finds.
    #[test]
    fn a_fuzzy_walk_skips_dead_prefixes_and_resumes() {
        use std::sync::Mutex;

        use crate::lexical::index::inverted::core::automaton::{
            self, Automaton, LevenshteinAutomaton, TermCheck, TermWalker,
        };

        /// Records the terms its walker checks.
        struct Recording {
            inner: LevenshteinAutomaton,
            checked: Mutex<Vec<String>>,
        }
        impl Automaton for Recording {
            fn matches(&self, candidate: &str) -> bool {
                self.inner.matches(candidate)
            }
            fn initial_seek_term(&self) -> Option<String> {
                self.inner.initial_seek_term()
            }
            fn walker(&self) -> Option<Box<dyn TermWalker + '_>> {
                Some(Box::new(RecordingWalker {
                    inner: self.inner.walker()?,
                    checked: &self.checked,
                }))
            }
        }
        struct RecordingWalker<'a> {
            inner: Box<dyn TermWalker + 'a>,
            checked: &'a Mutex<Vec<String>>,
        }
        impl TermWalker for RecordingWalker<'_> {
            fn check(&mut self, candidate: &str, shared: usize) -> TermCheck {
                self.checked.lock().unwrap().push(candidate.to_string());
                self.inner.check(candidate, shared)
            }
        }

        let reader = lcg_reader();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        assert_eq!(inverted.segment_readers().len(), 1);
        let segment = inverted.segment_readers()[0].read().unwrap();
        let dictionary = segment.term_dictionary().unwrap().unwrap();
        let terms: Vec<(String, u64)> = dictionary
            .iter()
            .filter_map(|(key, info)| {
                key.strip_prefix("body:")
                    .map(|term| (term.to_string(), info.doc_frequency))
            })
            .collect();
        assert!(terms.len() > 3 * 128, "{} terms", terms.len());
        for (pattern, edits, prefix_length) in [("abcd", 1, 0), ("abcd", 2, 0), ("cab", 1, 1)] {
            let label = format!("{pattern}~{edits}, prefix {prefix_length}");
            let recording = Recording {
                inner: LevenshteinAutomaton::new(pattern, edits, prefix_length, true),
                checked: Mutex::new(Vec::new()),
            };
            let expected: Vec<(String, u64)> = terms
                .iter()
                .filter(|(term, _)| recording.inner.matches(term))
                .cloned()
                .collect();
            test_hooks::take_bound_checks();
            automaton::test_hooks::take_steps();
            assert_eq!(
                segment.matching_terms("body", &recording).unwrap(),
                expected,
                "{label}"
            );
            let bound_checks = test_hooks::take_bound_checks();
            let steps = automaton::test_hooks::take_steps();
            let checked = recording.checked.into_inner().unwrap();
            assert!(
                checked.len() < terms.len(),
                "{label}: {} terms checked of {}",
                checked.len(),
                terms.len()
            );
            assert!(
                bound_checks <= dictionary.block_count() as usize + 2,
                "{label}: {bound_checks} keys compared with the start, {} blocks",
                dictionary.block_count()
            );
            let mut fresh = recording.inner.walker().unwrap();
            for term in &checked {
                fresh.check(term, 0);
            }
            let fresh_steps = automaton::test_hooks::take_steps();
            assert!(
                steps < fresh_steps,
                "{label}: {steps} characters run, {fresh_steps} afresh"
            );
        }
    }

    /// Issue #1946: a walker that tells a dead prefix longer than the term,
    /// which it must not, is not trusted: the walk moves on to the next
    /// term instead of skipping.
    #[test]
    fn a_dead_prefix_past_the_term_is_not_trusted() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::lexical::index::inverted::core::automaton::{Automaton, TermCheck, TermWalker};

        /// Matches nothing, and tells each term dead past its end.
        struct PastTheEnd {
            checked: AtomicUsize,
        }
        impl Automaton for PastTheEnd {
            fn matches(&self, _: &str) -> bool {
                false
            }
            fn initial_seek_term(&self) -> Option<String> {
                None
            }
            fn walker(&self) -> Option<Box<dyn TermWalker + '_>> {
                Some(Box::new(PastTheEndWalker(&self.checked)))
            }
        }
        struct PastTheEndWalker<'a>(&'a AtomicUsize);
        impl TermWalker for PastTheEndWalker<'_> {
            fn check(&mut self, candidate: &str, _: usize) -> TermCheck {
                self.0.fetch_add(1, Ordering::Relaxed);
                TermCheck::Dead(candidate.len() + 1)
            }
        }

        let reader = lcg_reader();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        let segment = inverted.segment_readers()[0].read().unwrap();
        let dictionary = segment.term_dictionary().unwrap().unwrap();
        let terms = dictionary
            .iter()
            .filter(|(key, _)| key.starts_with("body:"))
            .count();
        let automaton = PastTheEnd {
            checked: AtomicUsize::new(0),
        };
        assert_eq!(
            segment.matching_terms("body", &automaton).unwrap(),
            Vec::new()
        );
        assert_eq!(automaton.checked.load(Ordering::Relaxed), terms);
    }

    /// Issue #1946: a walker may tell a dead prefix shorter than the
    /// automaton's fixed prefix. The skip then lands past the walk's range,
    /// and the walk ends there, at the comparison with the range's start,
    /// instead of checking the terms after it.
    #[test]
    fn a_dead_prefix_shorter_than_the_range_ends_the_walk() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::lexical::index::inverted::core::automaton::{Automaton, TermCheck, TermWalker};

        /// Matches nothing under "ab", and tells each term dead after its
        /// first byte.
        struct ShortDead {
            checked: AtomicUsize,
        }
        impl Automaton for ShortDead {
            fn matches(&self, _: &str) -> bool {
                false
            }
            fn initial_seek_term(&self) -> Option<String> {
                Some("ab".to_string())
            }
            fn walker(&self) -> Option<Box<dyn TermWalker + '_>> {
                Some(Box::new(ShortDeadWalker(&self.checked)))
            }
        }
        struct ShortDeadWalker<'a>(&'a AtomicUsize);
        impl TermWalker for ShortDeadWalker<'_> {
            fn check(&mut self, _: &str, _: usize) -> TermCheck {
                self.0.fetch_add(1, Ordering::Relaxed);
                TermCheck::Dead(1)
            }
        }

        let reader = lcg_reader();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        let segment = inverted.segment_readers()[0].read().unwrap();
        let dictionary = segment.term_dictionary().unwrap().unwrap();
        let under = |prefix: &str| {
            dictionary
                .iter()
                .filter(|(key, _)| key.starts_with(prefix))
                .count()
        };
        assert!(under("body:ab") > 0 && under("body:b") > 0);
        let automaton = ShortDead {
            checked: AtomicUsize::new(0),
        };
        assert_eq!(
            segment.matching_terms("body", &automaton).unwrap(),
            Vec::new()
        );
        // The first term under "ab"; the skip past "a" lands on a term
        // under "b", which the walk does not check.
        assert_eq!(automaton.checked.load(Ordering::Relaxed), 1);
    }

    // ---- Committed `_id` filter, Issue #1420 -------------------------------

    /// `(generation, covered segments, keys inserted)` of a filter.
    fn filter_state(filter: &CommittedIdFilter) -> (u64, usize, u64) {
        let stats = filter.stats();
        (stats.generation, stats.covered_segments, stats.inserted)
    }

    #[test]
    fn id_filter_answers_an_absent_id_and_covers_only_new_segments() {
        use crate::lexical::index::LexicalIndex;

        let index = index_with_id_segments(&[&[(0, "ida"), (1, "idb")], &[(2, "idc")]], &[]);
        let reader = index.reader().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();

        // An id no segment holds is answered by the filter alone: the
        // reader never collects its dictionaries for the exact lookup.
        assert_eq!(
            inverted.live_doc_ids_for_term("_id", "zzz").unwrap(),
            Some(vec![])
        );
        assert!(inverted.term_dictionaries.get().is_none());
        assert_eq!(filter_state(&index.id_filter), (1, 2, 3));

        // A held id goes on to the exact lookup.
        assert_eq!(
            inverted.live_doc_ids_for_term("_id", "idc").unwrap(),
            Some(vec![2])
        );
        assert!(inverted.term_dictionaries.get().is_some());

        // A commit adds one segment; the next reader inserts only its key.
        let mut writer = index.writer().unwrap();
        writer
            .upsert_document(3, crate::Document::builder().add_text("_id", "idd").build())
            .unwrap();
        writer.commit().unwrap();
        assert_eq!(looked_up_ids(&index, "_id", "idd"), Some(vec![3]));
        assert_eq!(looked_up_ids(&index, "_id", "zzz"), Some(vec![]));
        assert_eq!(filter_state(&index.id_filter), (1, 3, 4));
    }

    /// A rebuild keeps only the rebuilding reader's segments, so a reader
    /// that covered an earlier generation must cover its own segments again
    /// before it trusts an "absent".
    #[test]
    fn id_filter_reader_covers_again_after_another_reader_rebuilt_it() {
        use crate::lexical::index::LexicalIndex;

        // Two segments of 1,000 ids each. A filter sized for its minimum of
        // 1,024 keys takes about 1,600 before it rebuilds, so covering the
        // second segment after the first one rebuilds it.
        let first: Vec<(u64, String)> = (0..1_000).map(|i| (i, format!("a{i}"))).collect();
        let second: Vec<(u64, String)> = (1_000..2_000).map(|i| (i, format!("b{i}"))).collect();
        fn as_refs(ids: &[(u64, String)]) -> Vec<(u64, &str)> {
            ids.iter()
                .map(|(doc_id, id)| (*doc_id, id.as_str()))
                .collect()
        }
        let index = index_with_id_segments(&[&as_refs(&first), &as_refs(&second)], &[]);
        let full = index.reader().unwrap();
        let infos = full
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap()
            .segment_infos
            .clone();
        assert_eq!(infos.len(), 2);

        // Two readers over one segment each, sharing a fresh filter.
        let filter = Arc::new(CommittedIdFilter::new());
        let reader_over = |info: &SegmentInfo| {
            InvertedIndexReader::new(
                vec![info.clone()],
                index.storage().clone(),
                InvertedIndexReaderConfig::default(),
            )
            .unwrap()
            .with_id_filter(Arc::clone(&filter))
        };
        let reader_a = reader_over(&infos[0]);
        let reader_b = reader_over(&infos[1]);

        assert_eq!(
            reader_a.live_doc_ids_for_term("_id", "a0").unwrap(),
            Some(vec![0])
        );
        assert_eq!(filter_state(&filter), (1, 1, 1_000));
        assert_eq!(
            reader_b.live_doc_ids_for_term("_id", "b1000").unwrap(),
            Some(vec![1_000])
        );
        let (generation, covered, _) = filter_state(&filter);
        assert_eq!(
            (generation, covered),
            (2, 1),
            "B's keys overflow it: rebuilt from B alone"
        );

        for (doc_id, id) in &first {
            assert_eq!(
                reader_a.live_doc_ids_for_term("_id", id).unwrap(),
                Some(vec![*doc_id]),
                "{id} must still resolve through the reader that covered generation 1"
            );
        }
        for (doc_id, id) in &second {
            assert_eq!(
                reader_b.live_doc_ids_for_term("_id", id).unwrap(),
                Some(vec![*doc_id]),
                "{id}"
            );
        }
    }

    #[test]
    fn id_filter_is_not_used_when_a_segment_has_no_dictionary() {
        let (storage, info) =
            docs_only_segment("filter_no_dict", &[(0, vec![("_id", text("ida"))])], false);
        let filter = Arc::new(CommittedIdFilter::new());
        let reader =
            InvertedIndexReader::new(vec![info], storage, InvertedIndexReaderConfig::default())
                .unwrap()
                .with_id_filter(Arc::clone(&filter));
        // Neither a held nor an absent id may be answered from the filter.
        assert_eq!(reader.live_doc_ids_for_term("_id", "ida").unwrap(), None);
        assert_eq!(reader.live_doc_ids_for_term("_id", "zzz").unwrap(), None);
        assert_eq!(filter_state(&filter), (1, 0, 0));
    }

    /// #1047: `has_doc_values` must reflect the schema's per-field
    /// `doc_values` flag on a real, on-disk segment -- a field declared
    /// `doc_values: false` gets no column, one left at the default does.
    #[test]
    fn has_doc_values_reflects_the_schemas_doc_values_flag() {
        use crate::lexical::core::field::{FieldOption, TextOption};
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::inverted::{InvertedIndex, InvertedIndexConfig};
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let mut fields = std::collections::HashMap::new();
        fields.insert(
            "title".to_string(),
            FieldOption::Text(TextOption::default()),
        );
        fields.insert(
            "internal_note".to_string(),
            FieldOption::Text(TextOption {
                doc_values: false,
                ..Default::default()
            }),
        );
        let config = InvertedIndexConfig {
            fields,
            ..Default::default()
        };

        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage, config).unwrap();
        let mut writer = index.writer().unwrap();
        writer
            .add_document(
                crate::Document::builder()
                    .add_text("title", "hello")
                    .add_text("internal_note", "shh")
                    .build(),
            )
            .unwrap();
        writer.commit().unwrap();

        let reader = index.reader().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        let segment = inverted.segment_readers()[0].read().unwrap();

        assert!(
            segment.doc_values_has_field("title").unwrap(),
            "a field without doc_values: false must get a column"
        );
        assert!(
            !segment.doc_values_has_field("internal_note").unwrap(),
            "doc_values: false must keep the field out of the segment's \
             DocValues directory entirely"
        );
    }

    /// #541 — `SegmentReader::postings` must never yield a deleted
    /// document, on either of its paths.
    ///
    /// The segment merge relies on this: its per-posting loop no longer
    /// re-checks the deletion set, because doing so could not ever fire
    /// and cost a membership test on the merge's innermost loop. That
    /// makes this invariant load-bearing rather than incidental, so it is
    /// pinned here — a test that fails when the invariant breaks is
    /// stronger protection than a runtime check that cannot.
    ///
    /// This test covers the normal path, where each block drops the deleted
    /// documents as it is decoded (Issue #589), over several blocks: one
    /// block deleted whole, deletions on blocks' edges, and walks by `next`,
    /// `skip_to` and `fill_block`, without and with the posting cache. The
    /// fixture is written by the real writer, which always emits a `.post`
    /// part, so the `scan_documents_for_term` fallback never runs here. The
    /// fallback's half of the invariant is pinned by
    /// `scan_fallback_never_yields_a_deleted_document` on a hand-built
    /// segment without a `.post` file (Issue #1194).
    #[test]
    fn postings_never_yields_a_deleted_document() {
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::inverted::{InvertedIndex, InvertedIndexConfig};
        use crate::maintenance::deletion::{DeletionConfig, DeletionManager};
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage.clone(), InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();

        // Four blocks of postings, the last a short one.
        let doc_count = 400u64;
        for _ in 0..doc_count {
            writer
                .add_document(crate::Document::builder().add_text("body", "alpha").build())
                .unwrap();
        }
        writer.commit().unwrap();

        let reader = index.reader().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        let info = inverted.segment_readers()[0]
            .read()
            .unwrap()
            .segment_info()
            .clone();

        // Delete every third document straight into the segment's `.delmap`.
        let manager = DeletionManager::new(
            DeletionConfig {
                enable_deletion_log: false,
                ..Default::default()
            },
            storage.clone(),
        )
        .unwrap();
        manager
            .initialize_segment(&info.segment_id, info.min_doc_id, info.max_doc_id)
            .unwrap();
        // Every third document, all of block 1, and the edges of the
        // others.
        let min = info.min_doc_id;
        let mut deleted_ids: Vec<u64> = (min..=info.max_doc_id)
            .step_by(3)
            .chain(min + 128..min + 256)
            .chain([min + 127, min + 256, min + 383, min + 384, info.max_doc_id])
            .collect();
        deleted_ids.sort_unstable();
        deleted_ids.dedup();
        for &doc_id in &deleted_ids {
            manager
                .delete_document(&info.segment_id, doc_id, "test")
                .unwrap();
        }
        manager.flush().unwrap();
        assert!(!deleted_ids.is_empty(), "the fixture must delete something");

        // Re-open with `has_deletions` set, the state the merge sees, and
        // with the posting cache, as a search does.
        let mut info_with_deletions = info.clone();
        info_with_deletions.has_deletions = true;
        let live: Vec<u64> = (min..=info.max_doc_id)
            .filter(|id| deleted_ids.binary_search(id).is_err())
            .collect();
        assert_eq!(live.len(), (doc_count as usize) - deleted_ids.len());
        for cache in [0, 1 << 20] {
            let segment = SegmentReader::open(info_with_deletions.clone(), storage.clone())
                .unwrap()
                .with_posting_cache_bytes(cache);
            let postings = || {
                segment
                    .postings("body", "alpha")
                    .unwrap()
                    .expect("term must have postings")
            };

            let mut iter = postings();
            let mut seen = Vec::new();
            while iter.next().unwrap() {
                seen.push(iter.doc_id());
            }
            assert_eq!(
                seen, live,
                "cache {cache}: postings must yield exactly the live documents; the merge \
                 relies on them yielding no deleted one"
            );

            // `skip_to` every id, deleted or not, lands on the next live one.
            let mut iter = postings();
            for id in min..=info.max_doc_id {
                let next_live = live.iter().copied().find(|&l| l >= id);
                assert_eq!(
                    iter.skip_to(id).unwrap(),
                    next_live.is_some(),
                    "skip_to {id}"
                );
                if let Some(next_live) = next_live {
                    assert_eq!(iter.doc_id(), next_live, "cache {cache}: skip_to {id}");
                }
            }

            let mut iter = postings();
            assert!(iter.next().unwrap());
            let mut filled = Vec::new();
            let mut docs = [0u64; 50];
            let mut tfs = [0f32; 50];
            loop {
                let (n, more) = iter.fill_block(&mut docs, &mut tfs).unwrap();
                filled.extend_from_slice(&docs[..n]);
                if !more {
                    break;
                }
            }
            assert_eq!(filled, live, "cache {cache}: fill_block");
        }
    }

    /// A posting list cannot hold more postings than its segment has
    /// documents. The reader caps the decode by the segment's document
    /// count — deleted documents included — so a list longer than that is
    /// refused as corruption before its buffers are sized (Issue #1220).
    #[test]
    fn postings_are_capped_by_the_segments_document_count() {
        let (storage, info) = segment_with_three_alphas();
        let segment = SegmentReader::open(info.clone(), storage.clone()).unwrap();
        assert!(
            segment.postings("body", "alpha").unwrap().is_some(),
            "the segment as written decodes"
        );
        // Loaded against the understated count, the dictionary would be
        // refused first (Issue #1235). The one loaded against the true count
        // lets the decode reach the posting-list bound.
        let dictionary = segment
            .term_dictionary()
            .unwrap()
            .expect("the segment has a term dictionary");

        let understated = SegmentInfo {
            doc_count: 1,
            ..info
        };
        let segment = SegmentReader::open(understated, storage).unwrap();
        segment.set_term_dictionary(dictionary);
        assert_alpha_rejected(
            &segment,
            "posting list: the header declares 3 postings but the segment holds only 1 \
             documents",
        );
    }

    /// Writes one segment of three documents, each holding `body:alpha`,
    /// and returns its storage and metadata.
    fn segment_with_three_alphas() -> (Arc<dyn crate::storage::Storage>, SegmentInfo) {
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::inverted::{InvertedIndex, InvertedIndexConfig};
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage.clone(), InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        for _ in 0..3 {
            writer
                .add_document(crate::Document::builder().add_text("body", "alpha").build())
                .unwrap();
        }
        writer.commit().unwrap();
        let reader = index.reader().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        let info = inverted.segment_readers()[0].read().unwrap().info.clone();
        (storage, info)
    }

    /// A term cannot occur in more documents than its segment holds, so a
    /// dictionary claiming so is refused when the segment loads it, naming
    /// the term (Issue #1235).
    #[test]
    fn a_dictionary_term_in_more_documents_than_its_segment_holds_is_rejected() {
        let (storage, info) = segment_with_three_alphas();
        let understated = SegmentInfo {
            doc_count: 1,
            ..info
        };
        let segment = SegmentReader::open(understated, storage).unwrap();
        match segment.term_info("body", "alpha") {
            Err(LaurusError::Index(msg)) => {
                assert!(
                    msg.contains(
                        "term dictionary: term \"body:alpha\" declares 3 documents but the \
                         segment holds only 1 documents — segment is corrupted"
                    ),
                    "{msg}"
                );
            }
            Err(other) => panic!("expected Index error, got {other:?}"),
            Ok(_) => panic!("a term in more documents than its segment must be rejected"),
        }
    }

    /// A term's statistics summed across segments saturate rather than
    /// overflow on the huge per-segment values a corrupt dictionary can
    /// carry (Issue #1224).
    #[test]
    fn cross_segment_term_statistics_saturate_at_u64_max() {
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::inverted::{InvertedIndex, InvertedIndexConfig};
        use crate::lexical::index::structures::dictionary::{TermDictionaryBuilder, TermInfo};
        use crate::lexical::reader::LexicalIndexReader;
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage.clone(), InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        for _ in 0..2 {
            writer
                .add_document(crate::Document::builder().add_text("body", "alpha").build())
                .unwrap();
            writer.commit().unwrap();
        }
        // A reader with segment readers of its own: the index shares its
        // segment readers with the readers it builds later (Issue #1423), and
        // the dictionaries injected below must not reach them.
        let inverted = InvertedIndexReader::new(
            index.load_segments().unwrap(),
            storage,
            InvertedIndexReaderConfig::default(),
        )
        .unwrap();
        assert_eq!(inverted.segment_readers().len(), 2);

        // Both segments' dictionaries claim 2^63 documents and occurrences.
        let mut builder = TermDictionaryBuilder::new();
        builder.add_term(
            "body:alpha".to_string(),
            TermInfo::new(0, 0, 1 << 63, 1 << 63),
        );
        let dict = Arc::new(builder.build().unwrap());
        for segment in inverted.segment_readers() {
            segment.read().unwrap().set_term_dictionary(dict.clone());
        }

        let info = inverted.term_info("body", "alpha").unwrap().unwrap();
        assert_eq!((info.doc_freq, info.total_freq), (u64::MAX, u64::MAX));
    }

    /// A term's statistics have the upper bounds of its blocks when one
    /// segment holds the term, wherever that segment is, and none when several
    /// do: the blocks of one of them would bound the documents of that one
    /// only. The answer from the cache is the same (Issue #2095).
    #[test]
    fn only_a_term_of_one_segment_has_the_bounds_of_its_blocks() {
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::inverted::{InvertedIndex, InvertedIndexConfig};
        use crate::lexical::reader::LexicalIndexReader;
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage, InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        // Documents of one length, so that no bound is dropped for the
        // difference between the segments' average lengths.
        for only_here in ["first", "second", "third"] {
            for _ in 0..200 {
                let doc = crate::Document::builder()
                    .add_text("body", format!("everywhere {only_here}"))
                    .build();
                writer.add_document(doc).unwrap();
            }
            writer.commit().unwrap();
        }
        let reader = index.reader().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        assert_eq!(inverted.segment_count(), 3);

        for (term, blocks) in [("everywhere", 0), ("first", 2), ("second", 2), ("third", 2)] {
            for lookup in ["from the segments", "from the cache"] {
                let info = inverted.term_info("body", term).unwrap().unwrap();
                assert_eq!(info.block_max.len(), blocks, "{term}, {lookup}");
                assert!(info.max_score_factor > 0.0, "{term}, {lookup}");
            }
        }
        assert_eq!(inverted.cache_stats().hits, 4);
    }

    // ---- A decoded posting list checked against its dictionary entry and
    // ---- its segment, Issue #1235 ---------------------------------------

    /// Writes one segment of 200 documents, all holding `body:alpha` and
    /// every second one `body:beta`, in the given layout. `alpha` spans two
    /// posting blocks (128 + 72), so its block-max array has two entries.
    /// Returns the storage, the segment's metadata and its term dictionary as
    /// the segment loads it.
    fn segment_with_alphas_and_betas(
        use_compound: bool,
    ) -> (
        Arc<dyn crate::storage::Storage>,
        SegmentInfo,
        Arc<BlockTermDictionary>,
    ) {
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::inverted::{InvertedIndex, InvertedIndexConfig};
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexConfig {
            use_compound,
            ..Default::default()
        };
        let index = InvertedIndex::create(storage.clone(), config).unwrap();
        let mut writer = index.writer().unwrap();
        for i in 0..200 {
            let body = if i % 2 == 0 { "alpha beta" } else { "alpha" };
            writer
                .add_document(crate::Document::builder().add_text("body", body).build())
                .unwrap();
        }
        writer.commit().unwrap();
        let reader = index.reader().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        let info = inverted.segment_readers()[0].read().unwrap().info.clone();
        assert_eq!(
            (info.doc_count, info.max_doc_id - info.min_doc_id),
            (200, 199),
            "the fixture's ids must be one contiguous range"
        );
        let dictionary = SegmentReader::open(info.clone(), storage.clone())
            .unwrap()
            .term_dictionary()
            .unwrap()
            .expect("the segment has a term dictionary");
        assert_eq!(
            dictionary.get("body:alpha").unwrap().block_max.len(),
            2,
            "the writer records one block-max entry per posting block"
        );
        (storage, info, dictionary)
    }

    /// `dictionary` rebuilt with `body:alpha`'s entry passed through `edit`.
    fn with_alpha_entry(
        dictionary: &BlockTermDictionary,
        edit: impl FnOnce(&mut TermInfo),
    ) -> Arc<BlockTermDictionary> {
        use crate::lexical::index::structures::dictionary::TermDictionaryBuilder;

        let mut edit = Some(edit);
        let mut builder = TermDictionaryBuilder::new();
        for (key, info) in dictionary.iter() {
            let mut info = info.clone();
            if key == "body:alpha" {
                (edit.take().expect("one entry per key"))(&mut info);
            }
            builder.add_term(key.to_string(), info);
        }
        assert!(edit.is_none(), "the dictionary holds body:alpha");
        Arc::new(builder.build().unwrap())
    }

    /// Opens the segment described by `info`, with `dictionary` in place of
    /// the one it would load — which also skips the load's own checks.
    fn open_with_dictionary(
        storage: &Arc<dyn crate::storage::Storage>,
        info: SegmentInfo,
        dictionary: Arc<BlockTermDictionary>,
    ) -> SegmentReader {
        let segment = SegmentReader::open(info, storage.clone()).unwrap();
        segment.set_term_dictionary(dictionary);
        segment
    }

    /// `(doc_id, term_freq)` for every posting `postings(field, term)` yields.
    fn posting_entries(segment: &SegmentReader, field: &str, term: &str) -> Vec<(u64, u64)> {
        let mut iter = segment
            .postings(field, term)
            .unwrap()
            .unwrap_or_else(|| panic!("{field}:{term} must have postings"));
        let mut entries = Vec::new();
        while iter.next().unwrap() {
            entries.push((iter.doc_id(), iter.term_freq()));
        }
        entries
    }

    /// The documents of `body` terms that start with `prefix`.
    fn docs_with_prefix(segment: &SegmentReader, prefix: &str) -> Result<Vec<u64>> {
        use crate::lexical::index::inverted::core::automaton::PrefixAutomaton;

        let docs = segment.docs_of_matching_terms("body", &PrefixAutomaton::new(prefix))?;
        Ok(docs.iter().collect())
    }

    /// Issue #2041: a segment gives the live documents of a multi-term
    /// query as a bit set once the matching terms' doc ids reach 1/128 of
    /// its span, and as a set below it; either way they are the documents
    /// that hold a matching term, without the segment's deletions. Its
    /// documents start above doc id 0, and the deletions include both ends
    /// of its span. A reader over two segments gives their union as a set.
    #[test]
    fn matching_docs_are_a_bit_set_once_dense() {
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::inverted::core::automaton::PrefixAutomaton;
        use crate::lexical::index::inverted::{InvertedIndex, InvertedIndexConfig};
        use crate::lexical::reader::MatchingDocs;
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        // `t<doc % 97>` spreads every document over 97 short lists, `common`
        // is in every one, and `rare` in 7 of the second segment's 3,000,
        // under the 23 ids at which it turns dense.
        let body = |doc: u64| {
            let mut words = format!("common t{}", doc % 97);
            if doc.is_multiple_of(500) {
                words.push_str(" rare");
            }
            words
        };
        let deleted = |doc: u64| doc.is_multiple_of(11) || doc == 300 || doc == 3_299;
        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage, InvertedIndexConfig::default()).unwrap();
        for docs in [0..300u64, 300..3_300] {
            let mut writer = index.writer().unwrap();
            for doc in docs {
                let document = crate::Document::builder()
                    .add_text("body", body(doc))
                    .build();
                writer.upsert_document(doc, document).unwrap();
            }
            writer.commit().unwrap();
        }
        let mut writer = index.writer().unwrap();
        for doc in (0..3_300).filter(|&doc| deleted(doc)) {
            writer.delete_document(doc).unwrap();
        }
        writer.commit().unwrap();

        let reader = index.reader().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        assert_eq!(inverted.segment_count(), 2);
        let segment = inverted.segment_readers()[1].read().unwrap();
        assert_eq!(
            (segment.info.min_doc_id, segment.info.max_doc_id),
            (300, 3_299)
        );

        let expected = |docs: std::ops::Range<u64>, prefix: &str| -> RoaringTreemap {
            docs.filter(|&doc| {
                !deleted(doc) && body(doc).split(' ').any(|word| word.starts_with(prefix))
            })
            .collect()
        };
        for (prefix, dense) in [("t", true), ("co", true), ("ra", false), ("x", false)] {
            let automaton = PrefixAutomaton::new(prefix);
            let docs = segment.matching_docs("body", &automaton).unwrap();
            assert_eq!(matches!(docs, MatchingDocs::Dense(_)), dense, "{prefix}");
            assert_eq!(
                docs.into_treemap(),
                expected(300..3_300, prefix),
                "{prefix}"
            );
            assert_eq!(
                segment.docs_of_matching_terms("body", &automaton).unwrap(),
                expected(300..3_300, prefix),
                "{prefix}"
            );
            let all = reader.matching_docs("body", &automaton).unwrap().unwrap();
            assert!(matches!(all, MatchingDocs::Sparse(_)), "{prefix}");
            assert_eq!(all.into_treemap(), expected(0..3_300, prefix), "{prefix}");
        }
    }

    /// For a top-k search, a segment keeps unread the lists of the 16 terms
    /// with the most documents among those with more than 512, whatever the
    /// order the walk meets them in, opened without its deleted documents,
    /// and gathers the others (Issue #2045). The kept lists and the gathered
    /// documents together are the documents of every matching term.
    #[test]
    fn a_segment_keeps_its_most_frequent_terms_unread() {
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::inverted::core::automaton::PrefixAutomaton;
        use crate::lexical::index::inverted::{InvertedIndex, InvertedIndexConfig};
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        // Rank `k` is in every `(k + 2)`th document: 6,000 down to 521
        // documents for ranks 0 to 21, over 512, then 500 and 480. The
        // names scatter the ranks over the order of the terms, so the walk
        // meets them out of order and evicts terms it kept. `other` is in
        // every document, outside the prefix.
        const DOCS: u64 = 12_000;
        const RANKS: u64 = 24;
        let name = |rank: u64| format!("w{:02}", (rank * 7) % RANKS);
        let body = |doc: u64| {
            let mut words = String::from("other");
            for rank in (0..RANKS).filter(|rank| doc.is_multiple_of(rank + 2)) {
                words.push(' ');
                words.push_str(&name(rank));
            }
            words
        };
        let deleted = |doc: u64| doc.is_multiple_of(13) || doc == 1;
        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexConfig {
            max_buffered_docs: 20_000,
            ..Default::default()
        };
        let index = InvertedIndex::create(storage, config).unwrap();
        let mut writer = index.writer().unwrap();
        for doc in 1..=DOCS {
            let document = crate::Document::builder()
                .add_text("body", body(doc))
                .build();
            writer.upsert_document(doc, document).unwrap();
        }
        writer.commit().unwrap();
        let mut writer = index.writer().unwrap();
        for doc in (1..=DOCS).filter(|&doc| deleted(doc)) {
            writer.delete_document(doc).unwrap();
        }
        writer.commit().unwrap();

        let reader = index.reader().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        assert_eq!(inverted.segment_count(), 1);
        let segment = inverted.segment_readers()[0].read().unwrap();
        let automaton = PrefixAutomaton::new("w");
        let expected: RoaringTreemap = (1..=DOCS)
            .filter(|&doc| !deleted(doc) && body(doc).contains(" w"))
            .collect();

        let (docs, kept) = segment
            .matching_docs_keeping("body", &automaton, KEEP_UNREAD)
            .unwrap();
        let kept_names: std::collections::BTreeSet<String> =
            kept.iter().map(|(term, _)| term.clone()).collect();
        let most: std::collections::BTreeSet<String> = (0..16).map(name).collect();
        assert_eq!(kept_names, most);
        assert!(
            kept.iter()
                .all(|(_, info)| info.doc_frequency > READ_AT_MOST)
        );
        let mut gathered = docs.into_treemap();
        let gathered_only: RoaringTreemap = (1..=DOCS)
            .filter(|&doc| !deleted(doc) && (16..RANKS).any(|rank| doc.is_multiple_of(rank + 2)))
            .collect();
        assert_eq!(gathered, gathered_only);

        let blended = segment.blended_matching_docs("body", &automaton).unwrap();
        assert_eq!(blended.postings.len(), 16);
        // The kept lists' costs, which the matcher's budget of moves comes
        // from, count their documents, deleted ones included.
        let kept_docs: u64 = (0..16).map(|rank| DOCS / (rank + 2)).sum();
        let costs: u64 = blended
            .postings
            .iter()
            .map(|postings| postings.cost())
            .sum();
        assert_eq!(costs, kept_docs);
        assert!(expected.iter().all(|doc| blended.doc_ids.contains(&doc)));
        for mut postings in blended.postings {
            while postings.next().unwrap() {
                let doc = postings.doc_id();
                assert!(!deleted(doc), "{doc}");
                gathered.insert(doc);
            }
        }
        assert_eq!(gathered, expected);
        assert_eq!(blended.docs.into_treemap(), gathered_only);

        // Keeping none is `matching_docs`.
        let (docs, kept) = segment
            .matching_docs_keeping("body", &automaton, 0)
            .unwrap();
        assert!(kept.is_empty());
        assert_eq!(docs.into_treemap(), expected);
        assert_eq!(
            segment
                .matching_docs("body", &automaton)
                .unwrap()
                .into_treemap(),
            expected
        );
    }

    /// Asserts that `body:alpha`'s postings are refused as corruption with a
    /// message naming the segment, the term and `what`, read whole and as far
    /// as their doc ids (Issue #1740). Read whole means walked to the end
    /// with every posting's positions: a list checks what it can when it is
    /// opened, and the rest as its blocks are decoded (Issue #589).
    fn assert_alpha_rejected(segment: &SegmentReader, what: &str) {
        assert_rejected(segment, what, read_alpha(segment));
        assert_rejected(segment, what, docs_with_prefix(segment, "al").map(|_| ()));
        // As an id is looked up (Issue #2084).
        let term_info = segment.term_info("body", "alpha").unwrap().unwrap();
        let looked_up =
            segment.live_doc_ids_with_term_info("body", "alpha", &term_info, &mut Vec::new());
        assert_rejected(segment, what, looked_up);
    }

    /// Walk `body:alpha`'s postings to the end, reading every posting's
    /// positions.
    fn read_alpha(segment: &SegmentReader) -> Result<()> {
        if let Some(mut postings) = segment.postings("body", "alpha")? {
            while postings.next()? {
                postings.positions()?;
            }
        }
        Ok(())
    }

    fn assert_rejected(segment: &SegmentReader, what: &str, read: Result<()>) {
        match read {
            Err(LaurusError::Index(msg)) => {
                assert!(msg.contains(what), "{msg}");
                assert!(msg.contains("segment is corrupted"), "{msg}");
                assert!(
                    msg.contains(&format!("segment {}: body:alpha:", segment.info.segment_id)),
                    "the error names the segment and the term: {msg}"
                );
            }
            Err(other) => panic!("expected Index error, got {other:?}"),
            Ok(_) => panic!("postings refused for `{what}` were accepted"),
        }
    }

    /// A segment the writer produced passes every check against its
    /// dictionary entry and yields the postings it was written with, in both
    /// layouts: a compound container's part reports positions relative to
    /// the part, as the loose file does (Issue #1235). A dictionary rebuilt
    /// from the loaded one passes too, so the tests below that doctor one
    /// entry of it are refused for that entry alone.
    #[test]
    fn postings_matching_their_dictionary_entry_and_segment_decode_unchanged() {
        for use_compound in [false, true] {
            let (storage, info, dictionary) = segment_with_alphas_and_betas(use_compound);
            let all: Vec<(u64, u64)> = (info.min_doc_id..=info.max_doc_id)
                .map(|id| (id, 1))
                .collect();
            let every_second: Vec<(u64, u64)> = all.iter().copied().step_by(2).collect();

            let loaded = SegmentReader::open(info.clone(), storage.clone()).unwrap();
            assert_eq!(posting_entries(&loaded, "body", "alpha"), all);
            assert_eq!(posting_entries(&loaded, "body", "beta"), every_second);

            let rebuilt =
                open_with_dictionary(&storage, info, with_alpha_entry(&dictionary, |_| {}));
            assert_eq!(posting_entries(&rebuilt, "body", "alpha"), all);
            assert_eq!(posting_entries(&rebuilt, "body", "beta"), every_second);

            let ids = |entries: &[(u64, u64)]| -> Vec<u64> {
                entries.iter().map(|(id, _)| *id).collect()
            };
            for segment in [&loaded, &rebuilt] {
                for (prefix, expected) in [
                    ("", ids(&all)),
                    ("a", ids(&all)),
                    ("alpha", ids(&all)),
                    ("b", ids(&every_second)),
                    ("alphabet", Vec::new()),
                    ("c", Vec::new()),
                ] {
                    assert_eq!(
                        docs_with_prefix(segment, prefix).unwrap(),
                        expected,
                        "{prefix}"
                    );
                }
            }
        }
    }

    /// A dictionary offset pointing at another term's list decodes cleanly;
    /// the list's own key gives it away (Issue #1235).
    #[test]
    fn a_dictionary_entry_leading_to_another_terms_list_is_rejected() {
        let (storage, info, dictionary) = segment_with_alphas_and_betas(true);
        let beta = dictionary.get("body:beta").unwrap();
        let doctored = with_alpha_entry(&dictionary, |alpha| {
            alpha.posting_offset = beta.posting_offset;
            alpha.posting_length = beta.posting_length;
        });
        let segment = open_with_dictionary(&storage, info, doctored);
        assert_alpha_rejected(
            &segment,
            "the dictionary entry leads to the list of \"body:beta\"",
        );
    }

    /// A dictionary entry whose span runs past the end of the postings part
    /// is refused before any of the list is read (Issue #589), in both
    /// layouts: a compound container's part is a window of its own size.
    #[test]
    fn a_dictionary_entry_past_the_postings_part_is_rejected() {
        for use_compound in [false, true] {
            let (storage, info, dictionary) = segment_with_alphas_and_betas(use_compound);
            let doctored = with_alpha_entry(&dictionary, |alpha| {
                alpha.posting_offset += 1 << 20;
            });
            let segment = open_with_dictionary(&storage, info, doctored);
            assert_alpha_rejected(&segment, "bytes of the postings part");
        }
    }

    /// A list must hold as many postings as its dictionary entry counts
    /// documents (Issue #1235). The doctored count stays within the segment's
    /// document count, which the dictionary load bounds.
    #[test]
    fn a_posting_count_differing_from_the_document_frequency_is_rejected() {
        let (storage, info, dictionary) = segment_with_alphas_and_betas(true);
        let doctored = with_alpha_entry(&dictionary, |alpha| alpha.doc_frequency -= 1);
        let segment = open_with_dictionary(&storage, info, doctored);
        assert_alpha_rejected(
            &segment,
            "holds 200 postings but the dictionary declares 199 documents",
        );
    }

    /// The list must fill exactly the span the dictionary entry gives it,
    /// one byte short or long included (Issue #1235). Opening it checks this
    /// against its directory, so a read of the doc ids alone is refused too
    /// (Issue #589).
    #[test]
    fn a_posting_list_ending_off_its_recorded_length_is_rejected() {
        let (storage, info, dictionary) = segment_with_alphas_and_betas(true);
        let length = dictionary.get("body:alpha").unwrap().posting_length;
        for doctored_length in [length - 1, length + 1] {
            let doctored =
                with_alpha_entry(&dictionary, |alpha| alpha.posting_length = doctored_length);
            let segment = open_with_dictionary(&storage, info.clone(), doctored);
            assert_alpha_rejected(&segment, "bytes follow it");
        }
        // A span too short for the list's directory.
        let doctored = with_alpha_entry(&dictionary, |alpha| alpha.posting_length = 20);
        let segment = open_with_dictionary(&storage, info, doctored);
        assert_alpha_rejected(&segment, "the directory of 2 blocks is longer than");
    }

    /// A doc id outside the segment's `[min_doc_id, max_doc_id]` is not the
    /// segment's document (Issue #1235). The dictionary is the one loaded
    /// against the true metadata, so only the range can refuse the list.
    #[test]
    fn a_posting_outside_the_segments_doc_id_range_is_rejected() {
        let (storage, info, dictionary) = segment_with_alphas_and_betas(true);
        let (min, max) = (info.min_doc_id, info.max_doc_id);

        let raised_min = SegmentInfo {
            min_doc_id: min + 1,
            ..info.clone()
        };
        let segment = open_with_dictionary(&storage, raised_min, dictionary.clone());
        assert_alpha_rejected(
            &segment,
            &format!("doc id {min} is below the segment's min_doc_id {}", min + 1),
        );

        let lowered_max = SegmentInfo {
            max_doc_id: max - 1,
            ..info
        };
        let segment = open_with_dictionary(&storage, lowered_max, dictionary);
        assert_alpha_rejected(
            &segment,
            &format!("doc id {max} is above the segment's max_doc_id {}", max - 1),
        );
    }

    /// Each block-max entry must end where its posting block does (Issue
    /// #1235). A last entry ending one id early would make the scorer treat
    /// the term's last document as past its final block, unable to score.
    #[test]
    fn a_block_max_entry_off_its_blocks_last_doc_id_is_rejected() {
        let (storage, info, dictionary) = segment_with_alphas_and_betas(true);
        let max = info.max_doc_id;
        let doctored = with_alpha_entry(&dictionary, |alpha| {
            alpha.block_max.last_mut().unwrap().last_doc_id -= 1;
        });
        let segment = open_with_dictionary(&storage, info, doctored);
        assert_alpha_rejected(
            &segment,
            &format!(
                "block-max entry 1 ends at doc id {}, but block 1 of the list ends at {max}",
                max - 1
            ),
        );
    }

    /// A block-max array must have one entry per posting block (Issue
    /// #1235): one cut short leaves the last block's documents past the
    /// array, where the scorer skips them.
    #[test]
    fn a_block_max_array_of_the_wrong_length_is_rejected() {
        use crate::lexical::index::structures::dictionary::BlockMax;

        let (storage, info, dictionary) = segment_with_alphas_and_betas(true);

        let truncated = with_alpha_entry(&dictionary, |alpha| {
            alpha.block_max.pop();
        });
        let segment = open_with_dictionary(&storage, info.clone(), truncated);
        assert_alpha_rejected(
            &segment,
            "the dictionary has 1 block-max entries for 200 postings, not 2",
        );

        let extended = with_alpha_entry(&dictionary, |alpha| {
            alpha.block_max.push(BlockMax {
                last_doc_id: info.max_doc_id + 1,
                max_factor: 1.0,
            });
        });
        let segment = open_with_dictionary(&storage, info, extended);
        assert_alpha_rejected(
            &segment,
            "the dictionary has 3 block-max entries for 200 postings, not 2",
        );
    }

    /// An empty block-max array means "no per-block bounds" — the scorer
    /// falls back to the term-level one — so it is accepted for a non-empty
    /// list (Issue #1235).
    #[test]
    fn an_empty_block_max_array_is_accepted() {
        let (storage, info, dictionary) = segment_with_alphas_and_betas(true);
        let all: Vec<(u64, u64)> = (info.min_doc_id..=info.max_doc_id)
            .map(|id| (id, 1))
            .collect();
        let doctored = with_alpha_entry(&dictionary, |alpha| alpha.block_max.clear());
        let segment = open_with_dictionary(&storage, info, doctored);
        assert_eq!(posting_entries(&segment, "body", "alpha"), all);
    }

    /// #553 — the production decoder selector, end to end.
    ///
    /// `SegmentReader::postings` is the only place that chooses a
    /// posting decoder for a real segment, and it had **no test at all**
    /// before this change — which is how the `posting_format >= 2`
    /// ordered comparison could have survived a format bump and silently
    /// misparsed v3 payloads.
    ///
    /// This drives the whole production path: `InvertedIndexWriter`
    /// writes a real segment (v5 postings + a v5 dictionary since Issue
    /// #589), and the reader reads it back block by block. The unit tests
    /// around `encode_v5` and `PostingBlocks` never touch this wiring.
    #[test]
    fn segment_reader_decodes_postings_written_by_the_writer() {
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::inverted::{InvertedIndex, InvertedIndexConfig};
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage, InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();

        // Enough documents to push the term past the bit-packed block
        // boundary, so the decode exercises full blocks plus a tail.
        let doc_count = 200u64;
        for i in 0..doc_count {
            writer
                .add_document(
                    crate::Document::builder()
                        .add_text("body", if i % 2 == 0 { "alpha beta" } else { "alpha" })
                        .build(),
                )
                .unwrap();
        }
        writer.commit().unwrap();

        let reader = index.reader().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        let segment = inverted.segment_readers()[0].clone();
        let segment = segment.read().unwrap();

        // The segment the writer just produced must be stamped v5 (Issue
        // #589), or the reads below are not testing what they claim to.
        let dict = segment
            .term_dictionary()
            .unwrap()
            .expect("segment must have a term dictionary");
        assert_eq!(
            dict.posting_format_version(),
            5,
            "the writer must produce v5 segments"
        );

        // "alpha" is in every document; "beta" in the even ones.
        let mut iter = segment
            .postings("body", "alpha")
            .unwrap()
            .expect("alpha must have postings");
        // `doc_id()` is only valid after a `next()` that returned true,
        // so the iterator starts positioned before the first posting.
        let mut seen = Vec::new();
        while iter.next().unwrap() {
            seen.push(iter.doc_id());
        }
        assert_eq!(
            seen.len(),
            doc_count as usize,
            "every document contains 'alpha'"
        );
        assert!(
            seen.windows(2).all(|w| w[0] < w[1]),
            "doc ids must come back strictly ascending"
        );

        let mut iter = segment
            .postings("body", "beta")
            .unwrap()
            .expect("beta must have postings");
        let mut even = Vec::new();
        while iter.next().unwrap() {
            even.push(iter.doc_id());
        }
        assert_eq!(
            even.len(),
            (doc_count / 2) as usize,
            "'beta' is only in the even documents"
        );
    }

    /// A merge writes v5 too, as it replays the segments into a writer:
    /// two v5 segments merged by `optimize` make one v5 segment that holds
    /// every posting, and an index reopened from storage reads it back
    /// (Issues #1929, #589).
    #[test]
    fn merged_and_reopened_segments_are_v5() {
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::inverted::{InvertedIndex, InvertedIndexConfig};
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        // The posting format and the number of "alpha" postings of each
        // segment, the postings checked to ascend.
        fn versions_and_alphas(index: &InvertedIndex) -> Vec<(u32, usize)> {
            let reader = index.reader().unwrap();
            let inverted = reader
                .as_any()
                .downcast_ref::<InvertedIndexReader>()
                .unwrap();
            let mut found = Vec::new();
            for segment in inverted.segment_readers() {
                let segment = segment.read().unwrap();
                let version = segment
                    .term_dictionary()
                    .unwrap()
                    .expect("segment must have a term dictionary")
                    .posting_format_version();
                let mut iter = segment
                    .postings("body", "alpha")
                    .unwrap()
                    .expect("alpha must have postings");
                let mut ids = Vec::new();
                while iter.next().unwrap() {
                    ids.push(iter.doc_id());
                }
                assert!(ids.windows(2).all(|w| w[0] < w[1]), "{ids:?}");
                found.push((version, ids.len()));
            }
            found
        }

        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage.clone(), InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        // Two commits of 150 documents: two segments, each with lists past
        // the bit-packed block boundary.
        for _ in 0..2 {
            for i in 0..150 {
                writer
                    .add_document(
                        crate::Document::builder()
                            .add_text("body", if i % 2 == 0 { "alpha beta" } else { "alpha" })
                            .build(),
                    )
                    .unwrap();
            }
            writer.commit().unwrap();
        }
        drop(writer);
        assert_eq!(versions_and_alphas(&index), vec![(5, 150), (5, 150)]);

        index.optimize().unwrap();
        assert_eq!(versions_and_alphas(&index), vec![(5, 300)]);

        drop(index);
        let reopened = InvertedIndex::open(storage, InvertedIndexConfig::default()).unwrap();
        assert_eq!(versions_and_alphas(&reopened), vec![(5, 300)]);
    }

    #[test]
    fn test_advanced_posting_iterator() {
        let postings = vec![
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 1,
                frequency: 1,
                positions: Some(vec![0]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 3,
                frequency: 1,
                positions: Some(vec![0]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 5,
                frequency: 1,
                positions: Some(vec![0]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 7,
                frequency: 1,
                positions: Some(vec![0]),
                weight: 1.0,
            },
            crate::lexical::index::inverted::core::posting::Posting {
                doc_id: 9,
                frequency: 1,
                positions: Some(vec![0]),
                weight: 1.0,
            },
        ];

        let mut iter = InvertedIndexPostingIterator::with_blocks(postings, 2);

        // Test skip_to functionality
        assert!(iter.skip_to(5).unwrap());
        assert_eq!(iter.doc_id(), 5);

        // Test next
        assert!(iter.next().unwrap());
        assert_eq!(iter.doc_id(), 7);

        // Test skip past end
        assert!(!iter.skip_to(15).unwrap());
        assert_eq!(iter.doc_id(), u64::MAX);
    }

    /// #576: building an iterator from an `Arc<DecodedPostingList>` must share
    /// the backing arrays (an `Arc::clone` refcount bump), not deep-copy them —
    /// this is what removes the per-query SoA clone that dominated multi-segment
    /// BM25 search. Two iterators over the same shared list must keep
    /// independent cursors and return identical results.
    #[test]
    fn from_decoded_soa_arc_shares_backing_without_deep_clone() {
        use crate::lexical::index::inverted::core::posting::DecodedPostingList;

        let doc_ids = vec![2u32, 4, 6, 8, 10];
        let shared = Arc::new(DecodedPostingList {
            term: "t".to_string(),
            doc_ids: doc_ids.clone(),
            frequencies: vec![1, 1, 1, 1, 1],
            weights: Vec::new(),
            positions: None,
            total_frequency: 5,
            doc_frequency: 5,
        });
        assert_eq!(Arc::strong_count(&shared), 1);

        // Each iterator must hold an `Arc::clone`, not a deep copy.
        let mut it_a = InvertedIndexPostingIterator::from_decoded_soa_arc(Arc::clone(&shared));
        let mut it_b = InvertedIndexPostingIterator::from_decoded_soa_arc(Arc::clone(&shared));
        assert_eq!(
            Arc::strong_count(&shared),
            3,
            "both iterators must share the cached Arc (no deep clone)"
        );

        // Independent cursors: advancing one must not move the other.
        assert!(it_a.skip_to(6).unwrap());
        assert_eq!(it_a.doc_id(), 6);
        assert!(it_b.next().unwrap());
        assert_eq!(it_b.doc_id(), 2);

        // Full sweep over `it_b` matches the source doc ids.
        let mut seen = vec![it_b.doc_id()];
        while it_b.next().unwrap() {
            seen.push(it_b.doc_id());
        }
        assert_eq!(seen, vec![2, 4, 6, 8, 10]);

        // Dropping the iterators releases their Arc references.
        drop(it_a);
        drop(it_b);
        assert_eq!(Arc::strong_count(&shared), 1);
    }

    /// `skip_to` from a fresh iterator must agree with a naive linear scan
    /// across a sweep of corpus sizes and target positions. The sizes sit
    /// below, at and around powers of two, among them those the galloping
    /// probes reach (Issue #1854).
    #[test]
    fn test_skip_to_matches_linear_scan() {
        use crate::lexical::index::inverted::core::posting::Posting;

        for &n in &[1usize, 7, 8, 9, 63, 64, 65, 511, 513, 4_095, 4_097, 5_000] {
            // Build posting list with doc_id = i * 3 + 7 — gaps + offset
            // so equality-on-boundary cases get exercised, not just
            // contiguous ranges.
            let postings: Vec<Posting> = (0..n as u64)
                .map(|i| Posting::with_frequency(i * 3 + 7, 1))
                .collect();
            let doc_ids: Vec<u64> = postings.iter().map(|p| p.doc_id).collect();

            // Pick a handful of target doc ids: before first, exactly
            // first/last, one past every level boundary, and well past
            // end-of-list.
            let mut targets: Vec<u64> = vec![0, doc_ids[0]];
            if n > 1 {
                targets.push(doc_ids[n / 2]);
                targets.push(doc_ids[n / 2] + 1);
            }
            targets.push(doc_ids[n - 1]);
            targets.push(doc_ids[n - 1] + 1);
            targets.push(doc_ids[n - 1] + 1000);
            // Anything beyond u32::MAX must exhaust the iterator.
            targets.push(u64::from(u32::MAX) + 1);

            for &target in &targets {
                let mut iter = InvertedIndexPostingIterator::new(postings.clone());
                let got = iter.skip_to(target).unwrap();

                // Linear-scan reference: the first doc id >= target.
                let want_idx = doc_ids.iter().position(|&d| d >= target);
                match want_idx {
                    Some(idx) => {
                        assert!(got, "expected hit at target={target} n={n}");
                        assert_eq!(
                            iter.doc_id(),
                            doc_ids[idx],
                            "wrong doc_id at target={target} n={n}"
                        );
                    }
                    None => {
                        assert!(!got, "expected miss at target={target} n={n}");
                        assert_eq!(
                            iter.doc_id(),
                            u64::MAX,
                            "exhausted iter should report u64::MAX (target={target} n={n})"
                        );
                    }
                }
            }
        }
    }

    /// Repeated `skip_to` calls must advance monotonically without
    /// regressing. After `skip_to(x)` lands at index `i`, a subsequent
    /// `skip_to(y)` with `y > x` must land at index ≥ `i`. This is the
    /// invariant block-max MaxScore and conjunction matchers rely on.
    #[test]
    fn test_skip_to_is_monotonic() {
        use crate::lexical::index::inverted::core::posting::Posting;

        let n: usize = 2_048;
        let postings: Vec<Posting> = (0..n as u64)
            .map(|i| Posting::with_frequency(i * 2 + 1, 1))
            .collect();
        let mut iter = InvertedIndexPostingIterator::new(postings);
        let mut prev_doc: u64 = 0;
        for target in (50..n as u64 * 2).step_by(101) {
            assert!(iter.skip_to(target).unwrap(), "target={target}");
            let current = iter.doc_id();
            assert!(
                current >= prev_doc,
                "regressed: prev={prev_doc} current={current} target={target}"
            );
            assert!(
                current >= target,
                "landed before target: current={current} target={target}"
            );
            prev_doc = current;
        }
    }

    /// Postings with the given doc ids, each with frequency 1.
    fn postings_with_doc_ids(
        doc_ids: &[u64],
    ) -> Vec<crate::lexical::index::inverted::core::posting::Posting> {
        doc_ids
            .iter()
            .map(|&d| crate::lexical::index::inverted::core::posting::Posting::with_frequency(d, 1))
            .collect()
    }

    /// One posting list over `doc_ids`, shared by the iterators of a test so
    /// that each case takes a fresh iterator without rebuilding the list.
    fn shared_posting_list(doc_ids: &[u64]) -> Arc<DecodedPostingList> {
        InvertedIndexPostingIterator::new(postings_with_doc_ids(doc_ids)).data
    }

    /// An iterator over `data` in the state `cursor + 1` calls of `next()`
    /// leave it in: the posting at `cursor` consumed (Issue #1854).
    fn iterator_at(data: &Arc<DecodedPostingList>, cursor: usize) -> InvertedIndexPostingIterator {
        let mut iter = InvertedIndexPostingIterator::from_decoded_soa_arc(Arc::clone(data));
        iter.started = true;
        iter.position = cursor;
        iter
    }

    /// The index `skip_to(target)` must land on from `from`: the first
    /// posting at or after `from` whose doc id is at least `target`, or the
    /// list's length when there is none. `doc_ids` strictly ascend, so a
    /// `partition_point` over the suffix finds what a linear scan would.
    fn expected_landing(doc_ids: &[u64], from: usize, target: u64) -> usize {
        let from = from.min(doc_ids.len());
        from + doc_ids[from..].partition_point(|&d| d < target)
    }

    /// Check one `skip_to(target)` from an iterator whose cursor is at
    /// `from` against [`expected_landing`]: its return value, the doc id it
    /// lands on, and the doc id the following `next()` gives, which pins
    /// the landing position and not only its doc id (Issue #1854).
    fn check_skip_from(
        iter: &mut InvertedIndexPostingIterator,
        doc_ids: &[u64],
        from: usize,
        target: u64,
        label: &str,
    ) {
        let want = expected_landing(doc_ids, from, target);
        let got = iter.skip_to(target).unwrap();
        assert_eq!(got, want < doc_ids.len(), "{label}: return value");
        let want_doc = doc_ids.get(want).copied().unwrap_or(u64::MAX);
        assert_eq!(iter.doc_id(), want_doc, "{label}: landed doc id");
        let want_next = doc_ids.get(want + 1).copied();
        assert_eq!(
            iter.next().unwrap(),
            want_next.is_some(),
            "{label}: next() after the landing"
        );
        assert_eq!(
            iter.doc_id(),
            want_next.unwrap_or(u64::MAX),
            "{label}: doc id after next()"
        );
    }

    /// `skip_to` from every cursor of short lists lands where a scan from
    /// that cursor would (Issue #1854): from a fresh iterator, from every
    /// position `next()` reaches, and from the exhausted one, to every doc
    /// id, the ids beside them, past the end and past `u32`.
    #[test]
    fn skip_to_from_every_cursor_matches_the_reference() {
        let sizes: Vec<usize> = (0..=40).chain(63..=65).chain(127..=129).collect();
        for n in sizes {
            let doc_ids: Vec<u64> = (0..n as u64).map(|i| i * 3 + 7).collect();
            let data = shared_posting_list(&doc_ids);
            let mut targets = vec![0, u64::from(u32::MAX), u64::from(u32::MAX) + 1, u64::MAX];
            for &d in &doc_ids {
                targets.extend([d - 1, d, d + 1]);
            }
            if let Some(&last) = doc_ids.last() {
                targets.push(last + 1000);
            }
            for &target in &targets {
                let mut fresh =
                    InvertedIndexPostingIterator::from_decoded_soa_arc(Arc::clone(&data));
                check_skip_from(
                    &mut fresh,
                    &doc_ids,
                    0,
                    target,
                    &format!("n={n} fresh target={target}"),
                );
                // `p + 1` calls of `next()` leave the cursor at `p`; at
                // `p == n` the iterator is exhausted.
                for p in 0..=n {
                    let mut iter =
                        InvertedIndexPostingIterator::from_decoded_soa_arc(Arc::clone(&data));
                    for _ in 0..=p {
                        iter.next().unwrap();
                    }
                    check_skip_from(
                        &mut iter,
                        &doc_ids,
                        p,
                        target,
                        &format!("n={n} cursor={p} target={target}"),
                    );
                }
            }
        }
    }

    /// `skip_to` on a long list, from cursors near its start, middle and
    /// end, to targets `d` postings ahead for every `d` around a power of
    /// two up to 2^17, and to the postings around the edges of the skip
    /// table's windows (Issue #1854).
    #[test]
    fn skip_to_gallop_edges_on_a_long_list() {
        let n = (1usize << 17) + 3;
        let doc_ids: Vec<u64> = (0..n as u64).map(|i| i * 3 + 7).collect();
        let data = shared_posting_list(&doc_ids);
        let mut distances = vec![0usize, 1, 2];
        for k in 1..=17 {
            let power = 1usize << k;
            distances.extend([power - 1, power, power + 1]);
        }
        for p in [0, 1, 7, 8, 9, 4095, n / 2, n - 1025, n - 3, n - 1] {
            let mut targets = Vec::new();
            for &d in &distances {
                match doc_ids.get(p + d) {
                    Some(&doc) => targets.extend([doc - 1, doc, doc + 1]),
                    None => targets.push(doc_ids[n - 1] + 1),
                }
            }
            for stride in [8usize, 64, 512, 4096] {
                let edge = (p / stride + 1) * stride;
                for i in [edge - 1, edge, edge + 1] {
                    if let Some(&doc) = doc_ids.get(i) {
                        targets.push(doc);
                    }
                }
            }
            for &target in &targets {
                let mut iter = iterator_at(&data, p);
                check_skip_from(
                    &mut iter,
                    &doc_ids,
                    p,
                    target,
                    &format!("cursor={p} target={target}"),
                );
            }
        }
    }

    /// A cursor already at or past the target stays put, and `next()` then
    /// moves past it (Issue #1854): Block-Max WAND called `skip_to` without
    /// checking the current doc id first.
    #[test]
    fn skip_to_stays_when_the_cursor_reaches_the_target() {
        let doc_ids: Vec<u64> = (0..100u64).map(|i| i * 3 + 7).collect();
        let data = shared_posting_list(&doc_ids);
        let p = 40;
        for target in [doc_ids[p], doc_ids[p] - 1, 0] {
            let mut iter = InvertedIndexPostingIterator::from_decoded_soa_arc(Arc::clone(&data));
            for _ in 0..=p {
                iter.next().unwrap();
            }
            assert!(iter.skip_to(target).unwrap(), "target={target}");
            assert_eq!(iter.doc_id(), doc_ids[p], "target={target}");
            assert!(iter.next().unwrap(), "target={target}");
            assert_eq!(iter.doc_id(), doc_ids[p + 1], "target={target}");
        }
    }

    /// `skip_to` before any `next()` can land on the first posting, and
    /// `next()` after `skip_to` moves past the landing (Issue #1854).
    #[test]
    fn skip_to_before_next_takes_the_first_posting_and_next_moves_past_the_landing() {
        let doc_ids: Vec<u64> = (0..50u64).map(|i| i * 3 + 7).collect();
        let data = shared_posting_list(&doc_ids);

        let mut iter = InvertedIndexPostingIterator::from_decoded_soa_arc(Arc::clone(&data));
        assert!(iter.skip_to(0).unwrap());
        assert_eq!(iter.doc_id(), doc_ids[0]);
        assert!(iter.next().unwrap());
        assert_eq!(iter.doc_id(), doc_ids[1]);

        let mut iter = InvertedIndexPostingIterator::from_decoded_soa_arc(Arc::clone(&data));
        assert!(iter.skip_to(doc_ids[10]).unwrap());
        assert_eq!(iter.doc_id(), doc_ids[10]);
        assert!(iter.next().unwrap());
        assert_eq!(iter.doc_id(), doc_ids[11]);
    }

    /// `skip_to` after the iterator is exhausted, and `next()` called once
    /// more, reports the end without indexing past it (Issue #1854).
    #[test]
    fn skip_to_after_exhaustion_is_false() {
        let doc_ids: Vec<u64> = (0..20u64).map(|i| i * 3 + 7).collect();
        let mut iter = InvertedIndexPostingIterator::new(postings_with_doc_ids(&doc_ids));
        while iter.next().unwrap() {}
        assert!(!iter.next().unwrap());
        for target in [0, doc_ids[5], u64::MAX] {
            assert!(!iter.skip_to(target).unwrap(), "target={target}");
            assert_eq!(iter.doc_id(), u64::MAX, "target={target}");
        }
    }

    /// `skip_to` on an empty posting list finds nothing (Issue #1854).
    #[test]
    fn skip_to_on_an_empty_list_is_false() {
        let mut iter = InvertedIndexPostingIterator::new(Vec::new());
        assert!(!iter.skip_to(0).unwrap());
        assert_eq!(iter.doc_id(), u64::MAX);
        assert!(!iter.next().unwrap());
    }

    /// A target past `u32` exhausts the iterator, while `u32::MAX` itself is
    /// a doc id `skip_to` lands on (Issue #1854): a check written as
    /// `>= u32::MAX`, or a target truncated to `u32`, would land wrongly.
    #[test]
    fn skip_to_targets_beyond_u32() {
        let max = u64::from(u32::MAX);
        let doc_ids = [5, 1u64 << 31, max - 1, max];
        let data = shared_posting_list(&doc_ids);
        let fresh = || InvertedIndexPostingIterator::from_decoded_soa_arc(Arc::clone(&data));

        let mut iter = fresh();
        assert!(iter.skip_to(max).unwrap());
        assert_eq!(iter.doc_id(), max);
        for target in [max + 1, u64::MAX, (1u64 << 32) + 5] {
            let mut iter = fresh();
            assert!(!iter.skip_to(target).unwrap(), "target={target}");
            assert_eq!(iter.doc_id(), u64::MAX, "target={target}");
        }
    }

    /// A seeded random mix of `next()` and `skip_to` over a list with
    /// random gaps matches a reference cursor at every step (Issue #1854).
    /// The targets are up to 2^17 doc ids ahead, and sometimes behind.
    #[test]
    fn skip_to_and_next_sequences_match_a_reference_cursor() {
        use rand::rngs::StdRng;
        use rand::{RngExt, SeedableRng};

        let mut rng = StdRng::seed_from_u64(1854);
        let mut doc_ids = Vec::with_capacity(200_000);
        let mut doc = 0u64;
        for _ in 0..200_000 {
            doc += rng.random_range(1..=4u64);
            doc_ids.push(doc);
        }
        let n = doc_ids.len();
        let data = shared_posting_list(&doc_ids);
        let fresh = || InvertedIndexPostingIterator::from_decoded_soa_arc(Arc::clone(&data));

        let mut iter = fresh();
        // `None` until a posting is consumed; then the cursor's index.
        let mut cursor: Option<usize> = None;
        for step in 0..50_000 {
            if rng.random_range(0..4u32) == 0 {
                let want = cursor.map_or(0, |c| c + 1);
                assert_eq!(iter.next().unwrap(), want < n, "step {step}: next()");
                cursor = Some(want);
            } else {
                let from = cursor.unwrap_or(0);
                let base = doc_ids[from.min(n - 1)];
                let scale = rng.random_range(0..=17u32);
                let delta = rng.random_range(0..(1u64 << scale));
                let target = if rng.random_range(0..8u32) == 0 {
                    base.saturating_sub(delta)
                } else {
                    base + delta
                };
                let want = expected_landing(&doc_ids, from, target);
                assert_eq!(
                    iter.skip_to(target).unwrap(),
                    want < n,
                    "step {step}: skip_to({target}) from {from}"
                );
                cursor = Some(want);
            }
            let at = cursor.unwrap();
            assert_eq!(
                iter.doc_id(),
                doc_ids.get(at).copied().unwrap_or(u64::MAX),
                "step {step}"
            );
            if at >= n {
                iter = fresh();
                cursor = None;
            }
        }
    }

    /// Issue #588: `fill_block`, which copies from the decoded arrays, copies
    /// what reading one posting at a time copies (the trait's default), says
    /// whether a posting is left as that reading does, and leaves the cursor
    /// where that reading leaves it. From every cursor of a list, with
    /// buffers of 0 to 9; and before the first `next()`, on an empty list,
    /// and on a list with fewer frequencies than doc ids, where it reads one
    /// posting at a time itself.
    #[test]
    /// Issues #588, #2024: `fill_until` copies what reading one posting at
    /// a time copies, from each cursor, into buffers of each size, up to
    /// limits before, on, between and past the doc ids, and none.
    fn fill_until_copies_what_reading_one_posting_at_a_time_copies() {
        use crate::lexical::reader::fill_postings_one_at_a_time;

        let postings: Vec<Posting> = (0..40u64)
            .map(|i| Posting::with_frequency(3 * i + i % 2, 1 + (i % 7) as u32))
            .collect();
        let full = InvertedIndexPostingIterator::new(postings).data;
        let mut short = (*full).clone();
        short.frequencies.truncate(25);
        let short = Arc::new(short);
        let empty = InvertedIndexPostingIterator::new(Vec::new()).data;

        let mut copied = 0;
        for (label, data) in [("full", &full), ("short", &short), ("empty", &empty)] {
            let n = data.doc_ids.len();
            // `None`: before the first `next()`; `Some(c)`: after `c + 1`
            // calls of `next()`, the last of them past the end when `c == n`.
            for start in std::iter::once(None).chain((0..=n).map(Some)) {
                for (capacity, upto) in (0..10).flat_map(|c| {
                    [u64::MAX, 0, 1, 30, 31, 61, 119, 1 << 40].map(move |upto| (c, upto))
                }) {
                    let at = || {
                        let mut iter =
                            InvertedIndexPostingIterator::from_decoded_soa_arc(Arc::clone(data));
                        for _ in 0..start.map_or(0, |c| c + 1) {
                            iter.next().unwrap();
                        }
                        iter
                    };
                    let (mut actual, mut expected) = (at(), at());
                    let (mut docs, mut tfs) = (vec![0u64; capacity], vec![0f32; capacity]);
                    let (mut want_docs, mut want_tfs) = (docs.clone(), tfs.clone());
                    let got = if upto == u64::MAX {
                        actual.fill_block(&mut docs, &mut tfs).unwrap()
                    } else {
                        actual.fill_until(upto, &mut docs, &mut tfs).unwrap()
                    };
                    let want = fill_postings_one_at_a_time(
                        &mut expected,
                        upto,
                        &mut want_docs,
                        &mut want_tfs,
                    )
                    .unwrap();
                    let case =
                        format!("{label} list, start {start:?}, capacity {capacity}, upto {upto}");
                    assert_eq!(got, want, "{case}: count and whether a posting is left");
                    assert_eq!(docs[..got.0], want_docs[..want.0], "{case}: doc ids");
                    let bits = |tfs: &[f32]| tfs.iter().map(|tf| tf.to_bits()).collect::<Vec<_>>();
                    assert_eq!(
                        bits(&tfs[..got.0]),
                        bits(&want_tfs[..want.0]),
                        "{case}: frequencies"
                    );
                    assert_eq!(
                        (actual.position, actual.started, actual.doc_id()),
                        (expected.position, expected.started, expected.doc_id()),
                        "{case}: cursor"
                    );
                    copied += got.0;
                }
            }
        }
        // Each list's postings, copied from each cursor in buffers of 1 to 9,
        // to each limit.
        assert!(copied > 10_000, "{copied} postings copied");
    }

    // ---- `MergedPostingIterator::skip_to`, Issue #1859 ----------------

    /// The term frequency the tests give `child`'s posting of `doc`, so that
    /// `term_freq()` names the child a merged iterator landed on
    /// (Issue #1859).
    fn merged_test_freq(child: usize, doc: u64) -> u32 {
        (child as u32 + 1) * 10_000 + (doc % 10_000) as u32
    }

    /// The doc ids of `n` children of a merged iterator holding `total`
    /// postings between them, then one empty child (Issue #1859). The doc
    /// ids ascend with gaps of 1 to 4 drawn from `seed`, and `layout` says
    /// how they are dealt:
    ///
    /// - `"interleaved"`: the `i`-th posting to child `i % n`;
    /// - `"runs"`: each child a run of consecutive postings, of 1, 2 or 3
    ///   shares in turn;
    /// - `"random"`: the first `n` postings one to each child, the rest
    ///   each to a child drawn at random.
    ///
    /// Each of the `n` children holds a posting when `total` is at least
    /// `3 * n`.
    fn merged_test_children(layout: &str, n: usize, total: usize, seed: u64) -> Vec<Vec<u64>> {
        use rand::rngs::StdRng;
        use rand::{RngExt, SeedableRng};

        let mut rng = StdRng::seed_from_u64(seed);
        let mut doc = 0u64;
        let docs: Vec<u64> = (0..total)
            .map(|_| {
                doc += rng.random_range(1..=4u64);
                doc
            })
            .collect();
        let mut children = vec![Vec::new(); n + 1];
        match layout {
            "interleaved" => {
                for (i, &d) in docs.iter().enumerate() {
                    children[i % n].push(d);
                }
            }
            "runs" => {
                let shares: usize = (0..n).map(|c| 1 + c % 3).sum();
                let mut start = 0;
                for (c, child) in children.iter_mut().take(n).enumerate() {
                    let end = if c + 1 == n {
                        total
                    } else {
                        start + total * (1 + c % 3) / shares
                    };
                    child.extend_from_slice(&docs[start..end]);
                    start = end;
                }
            }
            "random" => {
                for (i, &d) in docs.iter().enumerate() {
                    let c = if i < n { i } else { rng.random_range(0..n) };
                    children[c].push(d);
                }
            }
            _ => unreachable!("unknown layout {layout}"),
        }
        children
    }

    /// Each child's posting list, with [`merged_test_freq`] as the
    /// frequencies, shared by the iterators of a test (Issue #1859).
    fn merged_test_lists(children: &[Vec<u64>]) -> Vec<Arc<DecodedPostingList>> {
        children
            .iter()
            .enumerate()
            .map(|(c, ids)| {
                let postings = ids
                    .iter()
                    .map(|&d| Posting::with_frequency(d, merged_test_freq(c, d)))
                    .collect();
                InvertedIndexPostingIterator::new(postings).data
            })
            .collect()
    }

    /// A fresh merged iterator over `lists` (Issue #1859).
    fn merged_test_iterator(lists: &[Arc<DecodedPostingList>]) -> MergedPostingIterator {
        let iterators = lists
            .iter()
            .map(|list| {
                Box::new(InvertedIndexPostingIterator::from_decoded_soa_arc(
                    Arc::clone(list),
                )) as Box<dyn PostingIterator>
            })
            .collect();
        MergedPostingIterator::new(iterators).unwrap()
    }

    /// The postings `children` hold as `(doc id, term frequency)`, in doc
    /// id order: what a walk over the merged iterator reads (Issue #1859).
    fn merged_test_reference(children: &[Vec<u64>]) -> Vec<(u64, u64)> {
        let mut all: Vec<(u64, u64)> = children
            .iter()
            .enumerate()
            .flat_map(|(c, ids)| {
                ids.iter()
                    .map(move |&d| (d, u64::from(merged_test_freq(c, d))))
            })
            .collect();
        all.sort_unstable();
        all
    }

    /// Check one `skip_to(target)` of a merged iterator whose cursor is at
    /// `from` in `reference` (Issue #1859): its return value, the doc id and
    /// the term frequency it lands on, which name the child, and the doc id
    /// the following `next()` gives, which pins the landing position.
    fn check_merged_skip_from(
        iter: &mut dyn PostingIterator,
        reference: &[(u64, u64)],
        from: usize,
        target: u64,
        label: &str,
    ) {
        let from = from.min(reference.len());
        let want = from + reference[from..].partition_point(|&(d, _)| d < target);
        assert_eq!(
            iter.skip_to(target).unwrap(),
            want < reference.len(),
            "{label}: return value"
        );
        let (want_doc, want_freq) = reference.get(want).copied().unwrap_or((u64::MAX, 0));
        assert_eq!(iter.doc_id(), want_doc, "{label}: landed doc id");
        assert_eq!(iter.term_freq(), want_freq, "{label}: landed child");
        let want_next = reference.get(want + 1).map(|&(d, _)| d);
        assert_eq!(
            iter.next().unwrap(),
            want_next.is_some(),
            "{label}: next() after the landing"
        );
        assert_eq!(
            iter.doc_id(),
            want_next.unwrap_or(u64::MAX),
            "{label}: doc id after next()"
        );
    }

    /// `skip_to` on a merged iterator lands where a walk over the merged
    /// postings would (Issue #1859): from a fresh iterator, from every
    /// cursor `next()` reaches and from the exhausted one, to every doc id,
    /// the ids beside them, past the end and past `u32`. The children are
    /// laid out three ways, in the linear form (8 children or fewer) and in
    /// the heap.
    #[test]
    fn merged_skip_to_from_every_cursor_matches_a_walk() {
        for n in [2usize, 3, 8, 9, 20] {
            for layout in ["interleaved", "runs", "random"] {
                let children = merged_test_children(layout, n, 4 * n + 7, 1859 + n as u64);
                assert!(
                    children[..n].iter().all(|c| !c.is_empty()),
                    "n={n} {layout}: every child holds a posting"
                );
                let lists = merged_test_lists(&children);
                let reference = merged_test_reference(&children);
                let mut targets = vec![0, u64::from(u32::MAX), u64::from(u32::MAX) + 1, u64::MAX];
                for &(d, _) in &reference {
                    targets.extend([d - 1, d, d + 1]);
                }
                targets.push(reference.last().unwrap().0 + 1000);
                for &target in &targets {
                    let label = format!("n={n} {layout} target={target}");
                    let mut fresh = merged_test_iterator(&lists);
                    assert_eq!(
                        matches!(fresh.inner, MergeImpl::Heap(_)),
                        n > LINEAR_THRESHOLD,
                        "{label}: form"
                    );
                    check_merged_skip_from(
                        &mut fresh,
                        &reference,
                        0,
                        target,
                        &format!("{label} fresh"),
                    );
                    // `p + 1` calls of `next()` leave the cursor at `p`; at
                    // `p == reference.len()` the iterator is exhausted.
                    for p in 0..=reference.len() {
                        let mut iter = merged_test_iterator(&lists);
                        for _ in 0..=p {
                            iter.next().unwrap();
                        }
                        check_merged_skip_from(
                            &mut iter,
                            &reference,
                            p,
                            target,
                            &format!("{label} cursor={p}"),
                        );
                    }
                }
            }
        }
    }

    /// A seeded random mix of `next()` and `skip_to` on a merged iterator
    /// matches a reference cursor at every step (Issue #1859), in the
    /// linear form and in the heap. The targets are up to 2^12 doc ids
    /// ahead, and sometimes behind.
    #[test]
    fn merged_skip_to_and_next_sequences_match_a_reference_cursor() {
        use rand::rngs::StdRng;
        use rand::{RngExt, SeedableRng};

        for n in [3usize, 8, 9, 20] {
            for layout in ["interleaved", "runs", "random"] {
                let children = merged_test_children(layout, n, 20_000, 18_590 + n as u64);
                let lists = merged_test_lists(&children);
                let reference = merged_test_reference(&children);
                let len = reference.len();
                let mut rng = StdRng::seed_from_u64(1859 * n as u64);
                let mut iter = merged_test_iterator(&lists);
                // `None` until a posting is consumed; then the cursor's index.
                let mut cursor: Option<usize> = None;
                for step in 0..5_000 {
                    let label = format!("n={n} {layout} step {step}");
                    if rng.random_range(0..4u32) == 0 {
                        let want = cursor.map_or(0, |c| c + 1);
                        assert_eq!(iter.next().unwrap(), want < len, "{label}: next()");
                        cursor = Some(want);
                    } else {
                        let from = cursor.unwrap_or(0);
                        let base = reference[from.min(len - 1)].0;
                        let scale = rng.random_range(0..=12u32);
                        let delta = rng.random_range(0..(1u64 << scale));
                        let target = if rng.random_range(0..8u32) == 0 {
                            base.saturating_sub(delta)
                        } else {
                            base + delta
                        };
                        let want = from + reference[from..].partition_point(|&(d, _)| d < target);
                        assert_eq!(
                            iter.skip_to(target).unwrap(),
                            want < len,
                            "{label}: skip_to({target}) from {from}"
                        );
                        cursor = Some(want);
                    }
                    let at = cursor.unwrap();
                    let (want_doc, want_freq) = reference.get(at).copied().unwrap_or((u64::MAX, 0));
                    assert_eq!(iter.doc_id(), want_doc, "{label}: doc id");
                    assert_eq!(iter.term_freq(), want_freq, "{label}: child");
                    if at >= len {
                        iter = merged_test_iterator(&lists);
                        cursor = None;
                    }
                }
            }
        }
    }

    /// A target past `u32` exhausts a merged iterator, while `u32::MAX`
    /// itself is a doc id `skip_to` lands on, in the linear form and in the
    /// heap (Issue #1859).
    #[test]
    fn merged_skip_to_targets_beyond_u32() {
        let max = u64::from(u32::MAX);
        for extra in [0usize, 8] {
            let mut children = vec![vec![5, max - 1], vec![1u64 << 31, max]];
            children.extend((0..extra).map(|c| vec![10 + c as u64]));
            let lists = merged_test_lists(&children);
            let label = format!("{} children", children.len());

            let mut iter = merged_test_iterator(&lists);
            assert!(iter.skip_to(max).unwrap(), "{label}");
            assert_eq!(iter.doc_id(), max, "{label}");
            assert_eq!(
                iter.term_freq(),
                u64::from(merged_test_freq(1, max)),
                "{label}"
            );
            for target in [max + 1, u64::MAX, (1u64 << 32) + 5] {
                let mut iter = merged_test_iterator(&lists);
                assert!(!iter.skip_to(target).unwrap(), "{label} target={target}");
                assert_eq!(iter.doc_id(), u64::MAX, "{label} target={target}");
                assert!(!iter.next().unwrap(), "{label} target={target}");
            }
        }
    }

    /// The `next()` and `skip_to()` calls a [`CountingChild`] got
    /// (Issue #1859).
    #[derive(Debug, Default)]
    struct ChildCalls {
        next: std::sync::atomic::AtomicUsize,
        skip_to: std::sync::atomic::AtomicUsize,
    }

    /// A child of a merged iterator that counts its `next()` and
    /// `skip_to()` calls into `calls` (Issue #1859).
    #[derive(Debug)]
    struct CountingChild {
        inner: InvertedIndexPostingIterator,
        calls: Arc<ChildCalls>,
    }

    impl PostingIterator for CountingChild {
        fn doc_id(&self) -> u64 {
            self.inner.doc_id()
        }

        fn term_freq(&self) -> u64 {
            self.inner.term_freq()
        }

        fn positions(&self) -> Result<Vec<u64>> {
            self.inner.positions()
        }

        fn next(&mut self) -> Result<bool> {
            self.calls.next.fetch_add(1, Ordering::Relaxed);
            self.inner.next()
        }

        fn skip_to(&mut self, target: u64) -> Result<bool> {
            self.calls.skip_to.fetch_add(1, Ordering::Relaxed);
            self.inner.skip_to(target)
        }

        fn cost(&self) -> u64 {
            self.inner.cost()
        }
    }

    /// A merged iterator over counting children of `lists`, and the
    /// children's call counts (Issue #1859).
    fn counted_merged_iterator(
        lists: &[Arc<DecodedPostingList>],
    ) -> (MergedPostingIterator, Vec<Arc<ChildCalls>>) {
        let calls: Vec<Arc<ChildCalls>> = lists.iter().map(|_| Arc::default()).collect();
        let iterators = lists
            .iter()
            .zip(&calls)
            .map(|(list, calls)| {
                Box::new(CountingChild {
                    inner: InvertedIndexPostingIterator::from_decoded_soa_arc(Arc::clone(list)),
                    calls: Arc::clone(calls),
                }) as Box<dyn PostingIterator>
            })
            .collect();
        (MergedPostingIterator::new(iterators).unwrap(), calls)
    }

    /// The `(next(), skip_to())` calls each child got since the last call,
    /// which resets them (Issue #1859).
    fn take_child_calls(calls: &[Arc<ChildCalls>]) -> Vec<(usize, usize)> {
        calls
            .iter()
            .map(|c| {
                (
                    c.next.swap(0, Ordering::Relaxed),
                    c.skip_to.swap(0, Ordering::Relaxed),
                )
            })
            .collect()
    }

    /// One `skip_to` moves each child behind the target at most once by
    /// `next()` and once by its own `skip_to`, and leaves the children at
    /// or past the target alone: it does not walk the postings with
    /// `next()` (Issue #1859). A target that is the next posting moves one
    /// child by one `next()` only, which is what `next()` itself costs.
    /// Checked in the linear form and in the heap, with the children
    /// interleaved, where every child is behind a far target, and in runs,
    /// where the children after the target's run are past it.
    #[test]
    fn merged_skip_to_moves_each_child_behind_the_target_at_most_once() {
        for n in [3usize, 8, 9, 12] {
            for layout in ["interleaved", "runs"] {
                let children = merged_test_children(layout, n, 400 * n, 1859);
                let lists = merged_test_lists(&children);
                let reference = merged_test_reference(&children);
                let (mut iter, calls) = counted_merged_iterator(&lists);
                assert_eq!(
                    matches!(iter.inner, MergeImpl::Heap(_)),
                    n > LINEAR_THRESHOLD,
                    "n={n} {layout}: form"
                );
                assert!(iter.next().unwrap());

                // The next posting.
                take_child_calls(&calls);
                assert!(iter.skip_to(reference[1].0).unwrap(), "n={n} {layout}");
                assert_eq!(iter.doc_id(), reference[1].0, "n={n} {layout}");
                let near = take_child_calls(&calls);
                assert_eq!(
                    near.iter().map(|&(next, _)| next).sum::<usize>(),
                    1,
                    "n={n} {layout}: next() calls to the next posting, {near:?}"
                );
                assert_eq!(
                    near.iter().map(|&(_, skip)| skip).sum::<usize>(),
                    0,
                    "n={n} {layout}: skip_to() calls to the next posting, {near:?}"
                );

                // A far target.
                let target = if layout == "runs" {
                    let run = &children[n - 2];
                    run[run.len() / 2]
                } else {
                    reference[reference.len() * 3 / 4].0
                };
                // Where each child is before the far target.
                let before: Vec<u64> = children
                    .iter()
                    .map(|ids| {
                        ids.iter()
                            .copied()
                            .find(|&d| d >= reference[1].0)
                            .unwrap_or(u64::MAX)
                    })
                    .collect();
                assert!(iter.skip_to(target).unwrap(), "n={n} {layout}");
                assert_eq!(iter.doc_id(), target, "n={n} {layout}");
                let far = take_child_calls(&calls);
                for (c, &(next, skip)) in far.iter().enumerate() {
                    let label = format!("n={n} {layout} child {c}");
                    if before[c] < target {
                        assert!(
                            next <= 1 && skip <= 1 && next + skip >= 1,
                            "{label}: behind the target, moved by {next} next() and \
                             {skip} skip_to() calls"
                        );
                    } else {
                        assert_eq!(
                            (next, skip),
                            (0, 0),
                            "{label}: at or past the target, (next(), skip_to()) calls"
                        );
                    }
                }
            }
        }
    }

    /// A child of a merged iterator whose every `skip_to` moves it by one
    /// posting and then fails (Issue #1859).
    #[derive(Debug)]
    struct FailingChild(InvertedIndexPostingIterator);

    impl PostingIterator for FailingChild {
        fn doc_id(&self) -> u64 {
            self.0.doc_id()
        }

        fn term_freq(&self) -> u64 {
            self.0.term_freq()
        }

        fn positions(&self) -> Result<Vec<u64>> {
            self.0.positions()
        }

        fn next(&mut self) -> Result<bool> {
            self.0.next()
        }

        fn skip_to(&mut self, _target: u64) -> Result<bool> {
            self.0.next()?;
            Err(LaurusError::index("a failing child"))
        }

        fn cost(&self) -> u64 {
            self.0.cost()
        }
    }

    /// When a child's `skip_to` fails, the merged iterator returns the error
    /// and stays on the minimum of the children it still holds, the failing
    /// one on the posting its `skip_to` left it on: `doc_id()` and
    /// `term_freq()` name the same posting, and `next()` goes on from it
    /// (Issue #1859). In both forms another child runs out before the
    /// failing one is reached.
    #[test]
    fn merged_skip_to_stays_on_a_child_it_holds_when_a_child_fails() {
        let child = |c: usize, ids: &[u64]| {
            InvertedIndexPostingIterator::new(
                ids.iter()
                    .map(|&d| Posting::with_frequency(d, merged_test_freq(c, d)))
                    .collect(),
            )
        };
        /// The form, the children, and the `(doc id, child)` the iterator
        /// is on after the error, then after each `next()`.
        type Case = (
            &'static str,
            Vec<Box<dyn PostingIterator>>,
            Vec<(u64, usize)>,
        );
        let cases: Vec<Case> = vec![
            // One posting moves the failing child from 2 to 5; child 0 runs
            // out by `skip_to`; the failing child's `skip_to` moves it to 20.
            (
                "linear",
                vec![
                    Box::new(child(0, &[3])),
                    Box::new(FailingChild(child(1, &[2, 5, 20, 30]))),
                ],
                vec![(20, 1), (30, 1)],
            ),
            // One posting takes child 0 out; child 1 runs out by `skip_to`;
            // the failing child's `skip_to` moves it from 5 to 7.
            (
                "heap",
                {
                    let mut children: Vec<Box<dyn PostingIterator>> = vec![
                        Box::new(child(0, &[3])),
                        Box::new(child(1, &[4])),
                        Box::new(FailingChild(child(2, &[5, 7, 20]))),
                    ];
                    children.extend((3..11).map(|c| {
                        Box::new(child(c, &[1_000 + c as u64])) as Box<dyn PostingIterator>
                    }));
                    children
                },
                vec![(7, 2), (20, 2), (1_003, 3)],
            ),
        ];
        for (form, children, expected) in cases {
            let mut iter = MergedPostingIterator::new(children).unwrap();
            assert_eq!(
                matches!(iter.inner, MergeImpl::Heap(_)),
                form == "heap",
                "{form}: form"
            );
            assert!(iter.next().unwrap(), "{form}");

            assert!(iter.skip_to(10).is_err(), "{form}: the child's error");
            for (step, &(doc, child)) in expected.iter().enumerate() {
                if step > 0 {
                    assert!(iter.next().unwrap(), "{form}: next() {step}");
                }
                assert_eq!(iter.doc_id(), doc, "{form}: doc id, step {step}");
                assert_eq!(
                    iter.term_freq(),
                    u64::from(merged_test_freq(child, doc)),
                    "{form}: the posting of that doc id, step {step}"
                );
            }
        }
    }

    /// Over a reader of several segments, a term's `postings()` is a merged
    /// iterator whose `skip_to` and `next()` follow the segments' own
    /// postings (Issue #1859). The documents are interleaved over three
    /// segments, one is deleted, and one is added again in a later segment.
    #[test]
    fn merged_postings_of_a_reader_follow_its_segments() {
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::reader::LexicalIndexReader;
        use rand::rngs::StdRng;
        use rand::{RngExt, SeedableRng};

        let ids: Vec<String> = (0..300u64).map(|i| format!("id{i}")).collect();
        let mut commits: Vec<Vec<(u64, &str)>> = vec![Vec::new(); 3];
        for i in 0..300u64 {
            commits[(i % 3) as usize].push((i, ids[i as usize].as_str()));
        }
        // Doc 31 was in the second commit; added again in the third, its
        // first copy is deleted.
        commits[2].push((31, "id31"));
        let commit_refs: Vec<&[(u64, &str)]> = commits.iter().map(Vec::as_slice).collect();
        let index = index_with_id_segments(&commit_refs, &[30]);
        let reader = index.reader().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        assert!(inverted.segment_count() >= 3, "three segments or more");

        // The reference: what each segment's own postings hold, merged.
        let mut reference: Vec<(u64, u64)> = Vec::new();
        for segment in inverted.segment_readers() {
            if let Some(mut postings) = segment.read().unwrap().postings("body", "alpha").unwrap() {
                while postings.next().unwrap() {
                    reference.push((postings.doc_id(), postings.term_freq()));
                }
            }
        }
        reference.sort_unstable();
        let docs: Vec<u64> = reference.iter().map(|&(d, _)| d).collect();
        assert!(!docs.contains(&30), "the deleted document is not a posting");
        assert_eq!(docs.iter().filter(|&&d| d == 31).count(), 1, "doc 31 once");
        assert_eq!(docs.len(), 299);

        let fresh = || inverted.postings("body", "alpha").unwrap().unwrap();
        assert!(
            format!("{:?}", fresh()).starts_with("MergedPostingIterator"),
            "a term over several segments reads through the merged iterator"
        );
        let mut targets = vec![0, u64::MAX];
        for &d in &docs {
            targets.extend([d.saturating_sub(1), d, d + 1]);
        }
        for &target in &targets {
            for from in [0usize, 1, 100, 297, 298, 299] {
                let mut iter = fresh();
                for _ in 0..=from {
                    iter.next().unwrap();
                }
                check_merged_skip_from(
                    iter.as_mut(),
                    &reference,
                    from,
                    target,
                    &format!("cursor={from} target={target}"),
                );
            }
        }

        let mut rng = StdRng::seed_from_u64(1859);
        let mut iter = fresh();
        let mut cursor: Option<usize> = None;
        for step in 0..2_000 {
            if rng.random_range(0..3u32) == 0 {
                let want = cursor.map_or(0, |c| c + 1);
                assert_eq!(iter.next().unwrap(), want < docs.len(), "step {step}");
                cursor = Some(want);
            } else {
                let from = cursor.unwrap_or(0);
                let target = docs[from.min(docs.len() - 1)] + rng.random_range(0..64u64);
                let want = from + docs[from..].partition_point(|&d| d < target);
                assert_eq!(
                    iter.skip_to(target).unwrap(),
                    want < docs.len(),
                    "step {step}"
                );
                cursor = Some(want);
            }
            let at = cursor.unwrap();
            assert_eq!(
                iter.doc_id(),
                docs.get(at).copied().unwrap_or(u64::MAX),
                "step {step}"
            );
            if at >= docs.len() {
                iter = fresh();
                cursor = None;
            }
        }
    }

    #[test]
    fn test_cache_manager() {
        let cache = CacheManager::new(1024);
        let key = "field:term".to_string();
        let term_info = TermInfo::new(100, 50, 5, 10);

        // Test cache miss
        assert!(cache.get_term_info(&key).is_none());

        // Test cache insertion and hit
        cache.cache_term_info(key.clone(), term_info.clone());
        let cached = cache.get_term_info(&key).unwrap();
        assert_eq!(cached.doc_frequency, term_info.doc_frequency);

        // Test cache statistics
        let stats = cache.stats();
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 1);
        assert!(stats.hit_ratio() > 0.0);
    }

    /// The term cache must evict the least-recently-used entry — not a random
    /// one — when it reaches capacity (Issue #593).
    #[test]
    fn test_cache_manager_lru_eviction() {
        // Two entries fit, and not a third.
        let one = cached_term_bytes("a", &TermInfo::new(1, 1, 1, 1));
        let cache = CacheManager::new(2 * one + one / 2);

        cache.cache_term_info("a".to_string(), TermInfo::new(1, 1, 1, 1));
        cache.cache_term_info("b".to_string(), TermInfo::new(2, 2, 2, 2));

        // Touch "a" so "b" becomes the least-recently-used entry.
        assert!(cache.get_term_info("a").is_some());

        // Inserting "c" must evict "b" (the LRU victim), keeping "a" and "c".
        cache.cache_term_info("c".to_string(), TermInfo::new(3, 3, 3, 3));

        assert!(
            cache.get_term_info("a").is_some(),
            "recently-used 'a' survives"
        );
        assert!(
            cache.get_term_info("c").is_some(),
            "just-inserted 'c' survives"
        );
        assert!(
            cache.get_term_info("b").is_none(),
            "least-recently-used 'b' must be evicted, not a random entry"
        );
    }

    /// The term cache reserves nothing for its budget (Issue #1431): a
    /// `usize::MAX` budget, whose up-front table could never be allocated,
    /// still builds a cache that holds entries.
    #[test]
    fn test_cache_manager_does_not_reserve_its_budget() {
        let cache = CacheManager::new(usize::MAX);
        cache.cache_term_info("a".to_string(), TermInfo::new(1, 1, 7, 1));

        assert_eq!(cache.get_term_info("a").unwrap().doc_frequency, 7);
        assert_eq!(
            cache.stats().memory_usage,
            cached_term_bytes("a", &TermInfo::new(1, 1, 7, 1))
        );
    }

    /// The bytes that `info` cached for `key` is accounted at.
    fn cached_term_bytes(key: &str, info: &TermInfo) -> usize {
        ByteLru::<Box<str>, Arc<TermInfo>>::OVERHEAD + term_heap_bytes(key, info)
    }

    /// An entry counts for its key and its block-max data too, so that long
    /// terms and terms of many documents leave room for fewer (Issue #2095).
    #[test]
    fn test_cache_manager_accounts_the_bytes_of_its_entries() {
        let blocks = |n: usize| {
            let mut info = TermInfo::new(1, 1, 1, 1);
            info.block_max = vec![
                BlockMax {
                    last_doc_id: 0,
                    max_factor: 1.0
                };
                n
            ];
            info
        };
        let usage = |key: String, info: TermInfo| {
            let cache = CacheManager::new(1 << 20);
            cache.cache_term_info(key, info);
            cache.stats().memory_usage
        };
        let short = usage("f:a".to_string(), blocks(0));
        assert_eq!(
            usage("f:a".to_string() + &"b".repeat(500), blocks(0)),
            short + 500
        );
        assert_eq!(usage("f:a".to_string(), blocks(1000)), short + 16_000);

        // 1,000 blocks are more than this budget, and are not cached.
        let cache = CacheManager::new(16_000);
        cache.cache_term_info("f:a".to_string(), blocks(0));
        cache.cache_term_info("f:big".to_string(), blocks(1000));
        assert!(cache.get_term_info("f:big").is_none());
        assert!(cache.get_term_info("f:a").is_some(), "the others stay");
    }

    /// Without a budget, nothing is cached.
    #[test]
    fn test_cache_manager_without_a_budget() {
        let cache = CacheManager::new(0);
        cache.cache_term_info("a".to_string(), TermInfo::new(1, 1, 1, 1));
        assert!(cache.get_term_info("a").is_none());
        let stats = cache.stats();
        assert_eq!((stats.memory_usage, stats.hits, stats.misses), (0, 0, 1));
    }

    /// The posting cache keeps a list opened for later searches over it, and
    /// takes no more for what they read of it (Issue #2116). A list of a
    /// segment that is not memory-mapped has its encoded bytes on the heap,
    /// so they count.
    #[test]
    fn a_cached_list_is_accounted_at_what_it_takes() {
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::inverted::{InvertedIndex, InvertedIndexConfig};
        use crate::storage::file::{FileStorage, FileStorageConfig};

        let dir = tempfile::TempDir::new().unwrap();
        let storage = |use_mmap| -> Arc<dyn crate::storage::Storage> {
            let mut config = FileStorageConfig::new(dir.path());
            config.use_mmap = use_mmap;
            Arc::new(FileStorage::new(dir.path(), config).unwrap())
        };
        let index = InvertedIndex::create(storage(true), InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        // Eight blocks of postings.
        for _ in 0..1000 {
            writer
                .add_document(crate::Document::builder().add_text("body", "alpha").build())
                .unwrap();
        }
        writer.commit().unwrap();
        let reader = index.reader().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        let info = inverted.segment_readers()[0]
            .read()
            .unwrap()
            .segment_info()
            .clone();

        let accounted = [true, false].map(|use_mmap| {
            let segment = SegmentReader::open(info.clone(), storage(use_mmap))
                .unwrap()
                .with_posting_cache_bytes(1 << 20);
            let postings = || segment.postings("body", "alpha").unwrap().expect("indexed");
            drop(postings());
            let opened = segment.posting_cache.bytes();
            let mut all = postings();
            for _ in 0..1000 {
                assert!(all.next().unwrap());
                assert_eq!(all.positions().unwrap(), [0]);
            }
            assert!(!all.next().unwrap());
            drop(all);
            assert_eq!(segment.posting_cache.bytes(), opened, "mmap {use_mmap}");
            let stats = segment.posting_cache_stats();
            assert_eq!((stats.hits, stats.misses), (1, 1), "mmap {use_mmap}");
            opened
        });
        // Each posting has a position, which takes a byte.
        assert!(accounted[1] > accounted[0] + 1000, "{accounted:?}");
    }

    /// A repeated `postings(field, term)` within a snapshot is served from the
    /// per-segment posting cache (Issue #612), and a commit (new snapshot) does
    /// not serve a stale, pre-deletion list.
    #[test]
    fn posting_cache_hit_and_snapshot_invalidation() {
        use crate::Document;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        for id in 0..5u64 {
            store
                .upsert_document(
                    id,
                    Document::builder().add_text("body", "shared term").build(),
                )
                .unwrap();
        }
        store.commit().unwrap();

        let drain = |it: Option<Box<dyn crate::lexical::reader::PostingIterator>>| -> Vec<u64> {
            let mut ids = Vec::new();
            if let Some(mut it) = it {
                while it.next().unwrap() {
                    ids.push(it.doc_id());
                }
            }
            ids.sort_unstable();
            ids
        };

        // First snapshot: the second `postings` call is a cache hit.
        {
            let reader = store.reader_for_tests().unwrap();
            let inverted = reader
                .as_any()
                .downcast_ref::<InvertedIndexReader>()
                .unwrap();
            let seg = inverted.segment_readers()[0].read().unwrap();

            let first = drain(seg.postings("body", "shared").unwrap());
            let second = drain(seg.postings("body", "shared").unwrap());
            assert_eq!(first, vec![0, 1, 2, 3, 4]);
            assert_eq!(first, second, "cached postings must match the decoded list");

            let stats = seg.posting_cache_stats();
            assert_eq!(stats.misses, 1, "the first decode is a cache miss");
            assert!(stats.hits >= 1, "the repeat lookup hits the cache");
        }

        // Delete a doc + commit: the fresh snapshot must exclude it (a new
        // segment reader with an empty cache re-decodes against the new
        // deletions — no stale cached list).
        store.delete_document_by_internal_id(2).unwrap();
        store.commit().unwrap();
        let reader2 = store.reader_for_tests().unwrap();
        let after = drain(reader2.postings("body", "shared").unwrap());
        assert_eq!(
            after,
            vec![0, 1, 3, 4],
            "deleted doc 2 must be excluded in the new snapshot"
        );
    }

    #[test]
    fn test_segment_info() {
        let info = SegmentInfo {
            segment_id: "seg_000001".to_string(),
            doc_count: 1000,
            min_doc_id: 0,
            max_doc_id: 999,
            generation: 1,
            has_deletions: false,
            deleted_count: None,
            shard_id: 0,
        };

        assert_eq!(info.segment_id, "seg_000001");
        assert_eq!(info.doc_count, 1000);
        assert_eq!(info.min_doc_id, 0);
        assert_eq!(info.max_doc_id, 999);
        assert!(!info.has_deletions);
    }

    /// Writes `{segment_id}.{suffix}` in the layout v0.13.2 and earlier
    /// wrote before `.norms` (#555): `lens` holds per-document field lengths,
    /// `fstats` per-field statistics, here for document 0 with a `body` of
    /// length 7.
    fn write_pre_norms_part(output: impl crate::storage::StorageOutput, suffix: &str) {
        use crate::storage::structured::StructWriter;

        let mut w = StructWriter::new(output);
        match suffix {
            "lens" => {
                w.write_varint(1).unwrap(); // doc_count
                w.write_u64(0).unwrap(); // doc_id
                w.write_varint(1).unwrap(); // field_count
                w.write_string("body").unwrap();
                w.write_u32(7).unwrap(); // length
            }
            "fstats" => {
                w.write_varint(1).unwrap(); // field_count
                w.write_string("body").unwrap();
                w.write_u64(1).unwrap(); // doc_count
                w.write_f64(7.0).unwrap(); // avg_length
                w.write_u64(7).unwrap(); // min_length
                w.write_u64(7).unwrap(); // max_length
            }
            other => panic!("not a pre-.norms part: {other}"),
        }
        w.close().unwrap();
    }

    /// Metadata for a one-document segment holding doc id 0.
    fn one_doc_segment_info(segment_id: &str) -> SegmentInfo {
        SegmentInfo {
            segment_id: segment_id.to_string(),
            doc_count: 1,
            min_doc_id: 0,
            max_doc_id: 0,
            generation: 0,
            has_deletions: false,
            deleted_count: None,
            shard_id: 0,
        }
    }

    /// #1121: a segment from v0.13.2 or earlier -- `.lens` and/or `.fstats`,
    /// no `.norms` -- is refused with the rebuild error by every read of its
    /// lengths, loose or compound, instead of being read as recording none.
    #[test]
    fn pre_norms_segment_is_refused_with_a_rebuild_error() {
        use crate::lexical::index::inverted::compound::CompoundSegmentWriter;
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let segment_id = "pre_norms_seg";
        for parts in [&["lens"][..], &["fstats"], &["lens", "fstats"]] {
            for use_compound in [false, true] {
                let storage: Arc<dyn crate::storage::Storage> =
                    Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
                if use_compound {
                    let mut writer =
                        CompoundSegmentWriter::create(storage.as_ref(), segment_id).unwrap();
                    for suffix in parts {
                        write_pre_norms_part(writer.begin_part(suffix).unwrap(), suffix);
                        writer.end_part().unwrap();
                    }
                    writer.finish().unwrap();
                } else {
                    for suffix in parts {
                        let output = storage
                            .create_output(&format!("{segment_id}.{suffix}"))
                            .unwrap();
                        write_pre_norms_part(output, suffix);
                    }
                }

                let reader =
                    SegmentReader::open(one_doc_segment_info(segment_id), storage).unwrap();
                let errors = [
                    reader.field_stats("body").map(drop),
                    reader.field_length(0, "body").map(drop),
                    reader.norms_field_names().map(drop),
                ];
                for result in errors {
                    let context = format!("parts {parts:?}, compound {use_compound}");
                    let Err(error) = result else {
                        panic!("{context}: the read succeeded");
                    };
                    let message = error.to_string();
                    assert!(
                        message.contains("rebuild the index"),
                        "{context}: {message}"
                    );
                }
            }
        }
    }

    /// A segment with no `.norms` and no `.lens`/`.fstats` opens with empty
    /// norms, as a segment missing any other part still opens.
    #[test]
    fn segment_without_any_length_part_records_no_lengths() {
        use crate::lexical::reader::FieldLengths;
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let reader = SegmentReader::open(one_doc_segment_info("bare_seg"), storage).unwrap();

        assert!(reader.field_stats("body").unwrap().is_none());
        assert_eq!(reader.field_length(0, "body").unwrap(), None);
        assert!(reader.norms_field_names().unwrap().is_empty());
        let segment = Arc::new(RwLock::new(reader));
        assert_eq!(
            SegmentFieldLengths::new("body", [(0, 0, &segment)])
                .unwrap()
                .get(0),
            None
        );
    }

    /// #1121, through the index: over an index holding a segment from v0.13.2
    /// or earlier, term and phrase queries fail with the rebuild error rather
    /// than scoring with a default length, and so does merging it. The same
    /// segment without any length part still answers the queries and merges.
    #[test]
    fn search_and_merge_over_a_pre_norms_segment_fail_with_a_rebuild_error() {
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::inverted::{InvertedIndex, InvertedIndexConfig};
        use crate::lexical::query::graph_phrase::{GraphPhraseQuery, PhraseArc};
        use crate::lexical::query::phrase::PhraseQuery;
        use crate::lexical::query::term::TermQuery;
        use crate::lexical::search::searcher::LexicalSearchRequest;
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        for pre_norms in [false, true] {
            let storage: Arc<dyn crate::storage::Storage> =
                Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
            let config = InvertedIndexConfig {
                use_compound: false,
                ..Default::default()
            };
            let segment_ids: Vec<String> = {
                let index = InvertedIndex::create(storage.clone(), config.clone()).unwrap();
                for body in ["alpha", "alpha beta"] {
                    let mut writer = index.writer().unwrap();
                    writer
                        .add_document(crate::Document::builder().add_text("body", body).build())
                        .unwrap();
                    writer.commit().unwrap();
                }
                let reader = index.reader().unwrap();
                let inverted = reader
                    .as_any()
                    .downcast_ref::<InvertedIndexReader>()
                    .unwrap();
                let ids: Vec<String> = inverted
                    .segment_readers()
                    .iter()
                    .map(|segment| segment.read().unwrap().info.segment_id.clone())
                    .collect();
                assert_eq!(ids.len(), 2, "the fixture must hold two segments");
                ids
            };

            // Turn one segment into what v0.13.2 left on disk.
            let segment_id = &segment_ids[0];
            storage.delete_file(&format!("{segment_id}.norms")).unwrap();
            if pre_norms {
                for suffix in ["lens", "fstats"] {
                    let output = storage
                        .create_output(&format!("{segment_id}.{suffix}"))
                        .unwrap();
                    write_pre_norms_part(output, suffix);
                }
            }

            let index = InvertedIndex::open(storage, config).unwrap();
            let search = |query: Box<dyn Query>| {
                let request = LexicalSearchRequest::new(query).load_documents(false);
                index.searcher().unwrap().search(request)
            };
            // Each query scores through its own path: BM25 over per-document
            // lengths, for a term and, since Issue #579, for a phrase too.
            let term = || Box::new(TermQuery::new("body", "alpha")) as Box<dyn Query>;
            let phrase = || {
                Box::new(PhraseQuery::new(
                    "body",
                    vec!["alpha".to_string(), "beta".to_string()],
                )) as Box<dyn Query>
            };
            let graph_phrase = || {
                let arcs = vec![
                    PhraseArc::new(0, 1, vec!["alpha".to_string()]),
                    PhraseArc::new(1, 2, vec!["beta".to_string(), "delta".to_string()]),
                ];
                Box::new(GraphPhraseQuery::from_arcs("body", arcs)) as Box<dyn Query>
            };
            if pre_norms {
                let results = [
                    ("term search", search(term()).map(drop)),
                    ("phrase search", search(phrase()).map(drop)),
                    ("graph phrase search", search(graph_phrase()).map(drop)),
                    ("optimize", index.optimize()),
                ];
                for (operation, result) in results {
                    let Err(error) = result else {
                        panic!("{operation} succeeded");
                    };
                    let message = error.to_string();
                    assert!(
                        message.contains("rebuild the index"),
                        "{operation}: {message}"
                    );
                }
            } else {
                let hits = |query| search(query).unwrap().hits.len();
                assert_eq!(
                    (hits(term()), hits(phrase()), hits(graph_phrase())),
                    (2, 1, 1)
                );
                index.optimize().unwrap();
                assert_eq!(
                    (hits(term()), hits(phrase()), hits(graph_phrase())),
                    (2, 1, 1)
                );
            }
        }
    }

    /// Issue #588: `fill_lengths` gives each of `ids` what `get` gives it, or
    /// the average where `get` gives `None`, over `ids` in batches of 1 to 9.
    fn assert_fill_lengths_follow_get(
        lengths: &dyn crate::lexical::reader::FieldLengths,
        ids: &[u64],
        what: &str,
    ) {
        const AVG: f32 = 12.5;
        for size in 1..10 {
            for batch in ids.chunks(size) {
                let mut out = vec![f32::NAN; batch.len()];
                lengths.fill_lengths(batch, AVG, &mut out);
                let got: Vec<u32> = out.iter().map(|length| length.to_bits()).collect();
                let want: Vec<u32> = batch
                    .iter()
                    .map(|&id| lengths.get(id).map_or(AVG, |len| len as f32).to_bits())
                    .collect();
                assert_eq!(got, want, "{what}: fill_lengths over {batch:?}");
            }
        }
    }

    /// #1298: `SegmentFieldLengths` resolves each segment once, then answers
    /// every lookup as the per-document path does -- across segments, for a
    /// re-added id whose deleted old copy sits in an earlier segment, and for
    /// a field only some documents have. Its `fill_lengths` answers as `get`
    /// does (Issue #588).
    #[test]
    fn field_lengths_match_each_segments_own_lengths() {
        use crate::Document;
        use crate::lexical::reader::{FieldLengths, LexicalIndexReader};
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        let words = |n: u64| vec!["word"; n as usize].join(" ");
        // Lengths stay below 40, which `.norms` stores exactly.
        for id in 0..30u64 {
            let mut doc = Document::builder().add_text("body", words(1 + id % 25));
            if id % 3 == 0 {
                doc = doc.add_text("title", words(2 + id % 5));
            }
            store.upsert_document(id, doc.build()).unwrap();
            if id % 10 == 9 {
                store.commit().unwrap();
            }
        }
        store
            .upsert_document(5, Document::builder().add_text("body", words(33)).build())
            .unwrap();
        store.commit().unwrap();

        let reader = store.reader_for_tests().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        let segments = inverted.segment_readers();
        assert!(segments.len() >= 2);
        assert!(
            segments
                .iter()
                .any(|segment| segment.read().unwrap().is_deleted(5).unwrap()),
            "the fixture must keep a deleted copy of id 5"
        );

        let ids: Vec<u64> = (0..32).collect();
        for field in ["body", "title", "missing"] {
            let lengths = inverted.field_lengths(field).unwrap().unwrap();
            for id in 0..32u64 {
                assert_eq!(
                    lengths.get(id),
                    inverted.field_length(id, field).unwrap(),
                    "{field}: doc {id}"
                );
            }
            assert_fill_lengths_follow_get(lengths.as_ref(), &ids, field);
            // One segment on its own, as `PerSegmentReaderView` builds it.
            for segment in segments {
                let lengths = SegmentFieldLengths::new(field, [(0, u64::MAX, segment)]).unwrap();
                assert_fill_lengths_follow_get(&lengths, &ids, field);
                let segment = segment.read().unwrap();
                for id in 0..32u64 {
                    assert_eq!(
                        lengths.get(id),
                        segment.field_length(id, field).unwrap(),
                        "{field}: doc {id} in one segment"
                    );
                }
            }
        }

        let body = inverted.field_lengths("body").unwrap().unwrap();
        assert_eq!(body.get(5), Some(33), "the live copy of a re-added id");
        assert_eq!(body.get(6), Some(7));
        let title = inverted.field_lengths("title").unwrap().unwrap();
        assert_eq!(title.get(3), Some(5));
        assert_eq!(title.get(4), None);
    }

    /// #1301: a segment whose id range is too wide for a deletion bitset
    /// answers deletion checks, the live count and field lengths like a
    /// segment with one.
    #[test]
    fn a_segment_without_a_deletion_bitset_answers_like_one_with_it() {
        use crate::Document;
        use crate::lexical::reader::LexicalIndexReader;
        use crate::lexical::store::LexicalStore;
        use crate::lexical::store::config::LexicalIndexConfig;
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        let words = |n: u64| vec!["word"; n as usize].join(" ");
        let upsert = |id: u64| {
            store
                .upsert_document(
                    id,
                    Document::builder()
                        .add_text("body", words(1 + id % 7))
                        .build(),
                )
                .unwrap()
        };
        // A segment without gaps: [200, 209].
        (200..210).for_each(upsert);
        store.commit().unwrap();
        // Two documents in [5, 100]: 96 ids is wider than their 16 bits.
        [5, 100].into_iter().for_each(upsert);
        store.commit().unwrap();
        store.delete_document_by_internal_id(100).unwrap();
        store.delete_document_by_internal_id(203).unwrap();
        store.commit().unwrap();

        let reader = store.reader_for_tests().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        let bitsets: Vec<(u64, bool)> = inverted
            .segment_readers()
            .iter()
            .map(|segment| {
                let segment = segment.read().unwrap();
                let deleted = segment.deletions().expect("both segments carry a deletion");
                (segment.segment_info().min_doc_id, deleted.has_bits())
            })
            .collect();
        assert_eq!(bitsets, vec![(200, true), (5, false)]);

        let lengths = inverted.field_lengths("body").unwrap().unwrap();
        for id in 0..=210u64 {
            let held = id == 5 || (200..210).contains(&id);
            let deleted = id == 100 || id == 203;
            assert_eq!(
                LexicalIndexReader::is_deleted(inverted, id),
                deleted,
                "doc {id}"
            );
            let expected = (held && !deleted).then(|| (1 + id % 7) as u32);
            assert_eq!(lengths.get(id), expected, "length of doc {id}");
        }
        let ids: Vec<u64> = (0..=210).collect();
        assert_fill_lengths_follow_get(lengths.as_ref(), &ids, "body");
        assert_eq!(LexicalIndexReader::doc_count(inverted), 10);
    }

    /// `.norms` must win even when stale `.lens`/`.fstats` are also
    /// present (e.g. leftover from a partially-completed migration) --
    /// [`SegmentCore::load_norms`] must not refuse the segment as
    /// pre-`.norms` just because those files happen to exist.
    #[test]
    fn norms_file_takes_precedence_over_stale_legacy_files() {
        use crate::lexical::core::analyzed::BufferedDocument;
        use crate::lexical::index::structures::norms::NormsBuilder;
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
        use crate::storage::structured::StructWriter;

        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let segment_id = "mixed_seg";

        // Stale legacy files claiming length 7.
        for suffix in ["lens", "fstats"] {
            let output = storage
                .create_output(&format!("{segment_id}.{suffix}"))
                .unwrap();
            write_pre_norms_part(output, suffix);
        }

        // The current .norms file claiming length 25 -- this must win.
        {
            let mut doc = BufferedDocument::default();
            doc.field_lengths.insert("body".to_string(), 25); // within the exact window (< 40)
            let norms = NormsBuilder::from_buffered(&[(0u64, doc)]);
            let output = storage
                .create_output(&format!("{segment_id}.norms"))
                .unwrap();
            let mut w = StructWriter::new(output);
            norms.write_to(&mut w).unwrap();
            w.close().unwrap();
        }

        let reader = SegmentReader::open(one_doc_segment_info(segment_id), storage).unwrap();

        assert_eq!(reader.field_length(0, "body").unwrap(), Some(25));
        assert_eq!(reader.field_stats("body").unwrap().unwrap().max_length, 25);
    }

    /// #555 Phase 3/4 end-to-end: the BM25 score-bound precomputed at
    /// flush time (`TermInfo::max_score_factor`/`block_max`) must remain a
    /// true upper bound once the reader substitutes back the *quantised*
    /// length via `.norms`. This is the invariant block-max pruning's
    /// correctness depends on; if it is violated a real match can be
    /// silently skipped.
    ///
    /// Each fixture document gets its own unique term (not shared with any
    /// other document), so each term's `max_score_factor`/`block_max` is
    /// derived **solely from that one document's length** -- a shared term
    /// would let a short, unquantised document's larger factor mask a long
    /// document's quantisation error, defeating the test.
    #[test]
    fn block_max_bound_is_never_violated_after_norms_quantisation() {
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::inverted::{InvertedIndex, InvertedIndexConfig};
        use crate::lexical::query::scorer::{BM25Scorer, Scorer};
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage, InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();

        // (unique term, term frequency, filler-word count). Field length =
        // tf + filler. Spans well below and well above
        // EXACT_LENGTH_BOUND (40) so quantisation actually applies to some.
        let fixtures: Vec<(&str, u32, u32)> = vec![
            ("shortterm", 2, 3),         // length 5, exact
            ("boundaryterm", 1, 38),     // length 39, exact (boundary)
            ("overterm", 5, 50),         // length 55, just above the window
            ("longterm", 1, 999),        // length 1_000
            ("verylongterm", 20, 4_980), // length 5_000
        ];
        for &(term, tf, filler) in &fixtures {
            let mut body = format!("{term} ").repeat(tf as usize);
            body.push_str(&"filler ".repeat(filler as usize));
            writer
                .add_document(crate::Document::builder().add_text("body", body).build())
                .unwrap();
        }
        writer.commit().unwrap();

        let reader = index.reader().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        let segment = inverted.segment_readers()[0].read().unwrap();

        let stats = segment.field_stats("body").unwrap().unwrap();
        let total_docs = segment.segment_info().doc_count;

        for (doc_id, &(term, tf, _filler)) in fixtures.iter().enumerate() {
            let doc_id = doc_id as u64;
            let term_info = segment.term_info("body", term).unwrap().unwrap();
            let scorer = BM25Scorer::with_block_max(
                term_info.doc_frequency,
                term_info.total_frequency,
                stats.doc_count,
                stats.avg_length,
                total_docs,
                1.0,
                term_info.max_score_factor,
                term_info.block_max.into(),
            );

            let field_length = segment.field_length(doc_id, "body").unwrap().unwrap();
            let score = scorer
                .score(doc_id, tf as f32, Some(field_length as f32))
                .unwrap();

            assert!(
                score <= scorer.max_score() + 1e-4,
                "doc {doc_id} ({term}): score {score} exceeds the term-level bound {}",
                scorer.max_score()
            );
            assert!(
                score <= scorer.block_max_score_at(doc_id) + 1e-4,
                "doc {doc_id} ({term}): score {score} exceeds the block-max bound {}",
                scorer.block_max_score_at(doc_id)
            );
        }
    }

    // ---- A part that exists but fails to open, Issue #1905 --------------

    /// An index whose compound container fails to open once armed; see
    /// [`index_failing_on_its_container`].
    struct FailingIndex {
        failing: Arc<crate::storage::manifest::test_support::FailOn>,
        storage: Arc<dyn crate::storage::Storage>,
        index: crate::lexical::index::inverted::InvertedIndex,
        info: SegmentInfo,
        /// The first document's id.
        doc_id: u64,
    }

    /// An index on a `FileStorage` behind a `FailOn` that, once armed,
    /// fails every open of a file whose name contains `target`, such as a
    /// compound container (`.cfs`), with an error other than a missing
    /// file. A `FileStorage` reopens the container for every
    /// part it reads, so each part of the segment then fails to open, as it
    /// would when the process runs out of file handles. Two documents, with a
    /// text field `body` and an integer field `n`, are committed into one
    /// compound segment. `dir` must outlive the readers.
    fn index_failing_on_its_container(dir: &std::path::Path, target: &'static str) -> FailingIndex {
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::inverted::{InvertedIndex, InvertedIndexConfig};
        use crate::storage::file::{FileStorage, FileStorageConfig};
        use crate::storage::manifest::test_support::FailOn;
        use std::sync::atomic::Ordering;

        let inner: Arc<dyn crate::storage::Storage> =
            Arc::new(FileStorage::new(dir, FileStorageConfig::new(dir)).unwrap());
        let failing = Arc::new(FailOn::open(inner, target));
        failing.armed.store(false, Ordering::SeqCst);
        let storage: Arc<dyn crate::storage::Storage> = failing.clone();
        let index = InvertedIndex::create(storage.clone(), InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        let mut doc_id = None;
        for (body, n) in [("alpha beta", 1), ("beta gamma", 2)] {
            let id = writer
                .add_document(
                    crate::Document::builder()
                        .add_text("body", body)
                        .add_integer("n", n)
                        .build(),
                )
                .unwrap();
            doc_id.get_or_insert(id);
        }
        writer.commit().unwrap();
        let reader = index.reader().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        assert_eq!(inverted.segment_readers().len(), 1);
        let info = inverted.segment_readers()[0]
            .read()
            .unwrap()
            .segment_info()
            .clone();
        assert!(
            storage.file_exists(&format!("{}.cfs", info.segment_id)),
            "the segment is a compound one"
        );
        FailingIndex {
            failing,
            storage,
            index,
            info,
            doc_id: doc_id.unwrap(),
        }
    }

    /// A part that exists but fails to open is an error for the call that
    /// reads it, not a part the segment lacks, and nothing is cached: once
    /// the failure stops, the same reader reads the part (Issue #1905). Each
    /// part is read through a fresh reader, which loads it on first use.
    #[test]
    fn a_part_that_fails_to_open_is_an_error_and_is_opened_again() {
        use std::sync::atomic::Ordering;

        type Read = fn(&SegmentReader, u64) -> Result<String>;

        let dir = tempfile::TempDir::new().unwrap();
        let fixture = index_failing_on_its_container(dir.path(), ".cfs");
        // Each part, a call that reads it, and what the call answered for a
        // part that failed to open before the fix: the reading of an absent
        // part.
        let reads: [(&str, Read, &str); 4] = [
            (
                ".docs",
                |segment, _| segment.doc_ids().map(|ids| format!("{ids:?}")),
                "[]",
            ),
            (
                ".dict",
                |segment, _| {
                    segment
                        .term_info("body", "beta")
                        .map(|info| info.is_some().to_string())
                },
                "false",
            ),
            (
                ".norms",
                |segment, _| {
                    segment.norms_field_names().map(|mut names| {
                        // In no particular order.
                        names.sort();
                        format!("{names:?}")
                    })
                },
                "[]",
            ),
            (
                ".dv",
                |segment, id| {
                    segment
                        .get_doc_value("n", id)
                        .map(|value| format!("{value:?}"))
                },
                "None",
            ),
        ];
        let open = || SegmentReader::open(fixture.info.clone(), fixture.storage.clone()).unwrap();
        for (part, read, absent) in reads {
            let expected = read(&open(), fixture.doc_id).unwrap();
            assert_ne!(
                expected, absent,
                "{part}: the segment holds the part's data"
            );

            let segment = open();
            let failures = fixture.failing.failures.load(Ordering::SeqCst);
            fixture.failing.armed.store(true, Ordering::SeqCst);
            let result = read(&segment, fixture.doc_id);
            fixture.failing.armed.store(false, Ordering::SeqCst);
            let err = match result {
                Ok(read) => panic!("{part}: a part that fails to open is read as {read}"),
                Err(err) => err,
            };
            assert!(
                err.to_string().contains("injected failure opening"),
                "{part}: {err}"
            );
            assert!(
                fixture.failing.failures.load(Ordering::SeqCst) > failures,
                "{part}: the part was opened"
            );
            assert_eq!(
                read(&segment, fixture.doc_id).unwrap(),
                expected,
                "{part}: opened again once the failure stops"
            );
        }
    }

    /// The index reader returns a segment's error for a document, rather
    /// than skipping the segment and answering that no segment holds the
    /// document (Issue #1905). It asks only the segments whose ids cover
    /// the document, so a segment that cannot be read does not fail the
    /// reads of another segment's documents.
    #[test]
    fn the_index_reader_returns_a_segment_error_for_a_document() {
        use crate::lexical::index::LexicalIndex;
        use std::sync::atomic::Ordering;

        let dir = tempfile::TempDir::new().unwrap();
        let fixture = index_failing_on_its_container(dir.path(), "segment_000000.cfs");
        assert_eq!(fixture.info.segment_id, "segment_000000");
        // A second segment, committed after the first, whose container
        // does not fail.
        let mut writer = fixture.index.writer().unwrap();
        let other = writer
            .add_document(crate::Document::builder().add_text("body", "delta").build())
            .unwrap();
        writer.commit().unwrap();
        drop(writer);
        assert!(other > fixture.info.max_doc_id);
        let reader = fixture.index.reader().unwrap();
        fixture.failing.armed.store(true, Ordering::SeqCst);
        let document = reader.document(fixture.doc_id);
        let fields = reader.document_fields(fixture.doc_id, &["body"]);
        let other_document = reader.document(other);
        let other_fields = reader.document_fields(other, &["body"]);
        fixture.failing.armed.store(false, Ordering::SeqCst);
        assert!(document.is_err(), "document: {document:?}");
        assert!(fields.is_err(), "document_fields: {fields:?}");
        assert!(
            matches!(other_document, Ok(Some(_))),
            "the other segment's document: {other_document:?}"
        );
        assert!(
            matches!(other_fields, Ok(Some(_))),
            "the other segment's fields: {other_fields:?}"
        );
        assert!(reader.document(fixture.doc_id).unwrap().is_some());
        assert!(
            reader
                .document_fields(fixture.doc_id, &["body"])
                .unwrap()
                .is_some()
        );
    }

    /// A part that does not exist keeps its meaning (Issue #1905): a segment
    /// without `.docs` reads the legacy `.json` mirror, one with neither
    /// holds no stored document, and one without `.dv`, `.norms` or `.dict`
    /// has no DocValues, field lengths or term dictionary. None of these is
    /// an error.
    #[test]
    fn a_missing_part_keeps_its_meaning() {
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let info = |segment_id: &str| SegmentInfo {
            segment_id: segment_id.to_string(),
            doc_count: 1,
            min_doc_id: 7,
            max_doc_id: 7,
            generation: 0,
            has_deletions: false,
            deleted_count: None,
            shard_id: 0,
        };
        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        {
            let docs = vec![crate::Document::builder().add_text("body", "alpha").build()];
            let mut output = storage.create_output("legacy.json").unwrap();
            std::io::Write::write_all(
                &mut output,
                serde_json::to_string(&docs).unwrap().as_bytes(),
            )
            .unwrap();
            output.close().unwrap();
        }

        // Only the legacy mirror: its documents take the segment's ids, in
        // order, from the first.
        let legacy = SegmentReader::open(info("legacy"), storage.clone()).unwrap();
        assert_eq!(legacy.doc_ids().unwrap(), vec![7]);
        assert!(legacy.document(7).unwrap().is_some());

        // Neither file.
        let bare = SegmentReader::open(info("bare"), storage).unwrap();
        assert_eq!(bare.doc_ids().unwrap(), Vec::<u64>::new());

        // Only `.docs`.
        let (storage, info) =
            docs_only_segment("docs_only", &[(0, vec![("body", text("alpha"))])], false);
        let segment = SegmentReader::open(info, storage).unwrap();
        assert!(segment.get_doc_value("body", 0).unwrap().is_none());
        assert_eq!(segment.norms_field_names().unwrap(), Vec::<String>::new());
        assert!(segment.term_info("body", "alpha").unwrap().is_none());
        assert!(!segment.has_term_dictionary());
    }

    // ---- A doc-id set that fails to read, Issue #1909 -------------------

    /// An index on a `FileStorage` behind a `FailOn` that, once armed, fails
    /// every open of `segment_000001.cfs` with an error other than a missing
    /// file. `segment_000000` holds ids 1 and 2. `segment_000001` holds id 1
    /// again, re-added, and id 5, so its range `[1, 5]` has gaps and it
    /// answers which ids it holds from its doc-id set. The upsert marks the
    /// old copy of id 1 deleted in `segment_000000`. Built disarmed; `dir`
    /// must outlive the index.
    fn index_with_a_re_added_id(
        dir: &std::path::Path,
    ) -> (
        Arc<crate::storage::manifest::test_support::FailOn>,
        crate::lexical::index::inverted::InvertedIndex,
    ) {
        use crate::lexical::index::LexicalIndex;
        use crate::lexical::index::inverted::{InvertedIndex, InvertedIndexConfig};
        use crate::storage::file::{FileStorage, FileStorageConfig};
        use crate::storage::manifest::test_support::FailOn;
        use std::sync::atomic::Ordering;

        let inner: Arc<dyn crate::storage::Storage> =
            Arc::new(FileStorage::new(dir, FileStorageConfig::new(dir)).unwrap());
        let failing = Arc::new(FailOn::open(inner, "segment_000001.cfs"));
        failing.armed.store(false, Ordering::SeqCst);
        let storage: Arc<dyn crate::storage::Storage> = failing.clone();
        let index = InvertedIndex::create(storage, InvertedIndexConfig::default()).unwrap();
        let doc = |body: &str| crate::Document::builder().add_text("body", body).build();
        let mut writer = index.writer().unwrap();
        writer.upsert_document(1, doc("old")).unwrap();
        writer.upsert_document(2, doc("two")).unwrap();
        writer.commit().unwrap();
        writer.upsert_document(1, doc("new")).unwrap();
        writer.upsert_document(5, doc("five")).unwrap();
        writer.commit().unwrap();
        drop(writer);

        let reader = index.reader().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        let shapes: Vec<(String, u64, u64, u64)> = inverted
            .segment_readers()
            .iter()
            .map(|segment| {
                let info = segment.read().unwrap().segment_info().clone();
                (
                    info.segment_id,
                    info.min_doc_id,
                    info.max_doc_id,
                    info.doc_count,
                )
            })
            .collect();
        assert_eq!(
            shapes,
            [
                ("segment_000000".to_string(), 1, 2, 2),
                ("segment_000001".to_string(), 1, 5, 2),
            ]
        );
        (failing, index)
    }

    /// A doc-id set that fails to open is not taken as unknown for the life
    /// of the segment's core (Issue #1909). The call that meets the failure
    /// answers as for an unknown set, so the deleted old copy decides (Issue
    /// #1211); once the failure stops, the next call reads the set again, on
    /// the same reader and on a new one, which shares the core.
    #[test]
    fn a_doc_id_set_that_fails_to_open_is_read_again() {
        use crate::lexical::index::LexicalIndex;
        use std::sync::atomic::Ordering;

        let dir = tempfile::TempDir::new().unwrap();
        let (failing, index) = index_with_a_re_added_id(dir.path());
        let reader = index.reader().unwrap();
        let failures = failing.failures.load(Ordering::SeqCst);
        failing.armed.store(true, Ordering::SeqCst);
        let while_failing = reader.is_deleted(1);
        failing.armed.store(false, Ordering::SeqCst);
        assert!(
            failing.failures.load(Ordering::SeqCst) > failures,
            "the doc-id set was read"
        );
        assert!(
            while_failing,
            "the call that meets the failure takes the ids as unknown"
        );
        assert!(!reader.is_deleted(1), "the same reader reads the set again");
        assert!(!index.reader().unwrap().is_deleted(1), "a new reader too");
    }

    /// A doc-id set that opens but fails its checks is a set the segment
    /// cannot trust, and stays unknown for the core's life, as before (Issue
    /// #1211): only a failure to open or read the set is retried (Issue
    /// #1909).
    #[test]
    fn a_doc_id_set_that_fails_its_checks_stays_unknown() {
        use crate::lexical::index::inverted::writer::{
            InvertedIndexWriter, InvertedIndexWriterConfig,
        };
        use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let storage: Arc<dyn crate::storage::Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let mut writer = InvertedIndexWriter::new(
            storage.clone(),
            InvertedIndexWriterConfig {
                use_compound: false,
                ..Default::default()
            },
        )
        .unwrap();
        let doc = |body: &str| crate::Document::builder().add_text("body", body).build();
        writer.upsert_document(1, doc("one")).unwrap();
        writer.upsert_document(5, doc("five")).unwrap();
        writer.flush_buffered_to_segment("gappy").unwrap();
        drop(writer);
        let info = SegmentInfo {
            segment_id: "gappy".to_string(),
            doc_count: 2,
            min_doc_id: 1,
            max_doc_id: 5,
            generation: 0,
            has_deletions: false,
            deleted_count: None,
            shard_id: 0,
        };
        let write = |bytes: &[u8]| {
            let mut output = storage.create_output("gappy.ids").unwrap();
            std::io::Write::write_all(&mut output, bytes).unwrap();
            output.close().unwrap();
        };
        let mut valid = Vec::new();
        std::io::Read::read_to_end(&mut storage.open_input("gappy.ids").unwrap(), &mut valid)
            .unwrap();
        let is_set = |segment: &SegmentReader| matches!(segment.membership(), Membership::Set(_));
        assert!(is_set(
            &SegmentReader::open(info.clone(), storage.clone()).unwrap()
        ));

        // A payload byte changed, so the checksum no longer matches; and the
        // set cut short, which reads as an unexpected end of the part.
        let mut changed = valid.clone();
        let middle = changed.len() / 2;
        changed[middle] ^= 0xff;
        let cut = valid[..3].to_vec();
        for (corruption, bytes) in [("a changed byte", changed), ("cut short", cut)] {
            write(&bytes);
            let segment = SegmentReader::open(info.clone(), storage.clone()).unwrap();
            assert!(
                matches!(segment.membership(), Membership::Unknown),
                "{corruption}"
            );

            write(&valid);
            assert!(
                matches!(segment.membership(), Membership::Unknown),
                "{corruption}: kept for the core's life"
            );
            assert!(
                is_set(&SegmentReader::open(info.clone(), storage.clone()).unwrap()),
                "{corruption}: a new core reads the restored set"
            );
        }
    }

    /// A writer does not keep, for its life, the unknown membership that a
    /// failure to open a segment's doc-id set gives (Issue #1909). The
    /// deletion that meets the failure marks the segment, as a writer marks
    /// a segment whose ids are unknown (Issue #1211); once the failure stops,
    /// the next deletion reads the set again, and leaves the segment
    /// unmarked for an id it does not hold.
    #[test]
    fn a_writer_reads_a_doc_id_set_again_after_it_fails_to_open() {
        use crate::lexical::index::LexicalIndex;
        use std::sync::atomic::Ordering;

        let dir = tempfile::TempDir::new().unwrap();
        let (failing, index) = index_with_a_re_added_id(dir.path());
        let mut writer = index.writer().unwrap();
        let failures = failing.failures.load(Ordering::SeqCst);
        failing.armed.store(true, Ordering::SeqCst);
        let deleted = writer.delete_document(3);
        failing.armed.store(false, Ordering::SeqCst);
        deleted.unwrap();
        assert!(
            failing.failures.load(Ordering::SeqCst) > failures,
            "segment_000001's doc-id set was read"
        );
        writer.delete_document(4).unwrap();
        writer.commit().unwrap();
        drop(writer);

        let reader = index.reader().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        let found = inverted
            .segment_readers()
            .iter()
            .find(|segment| segment.read().unwrap().segment_info().segment_id == "segment_000001")
            .unwrap();
        let segment = found.read().unwrap();
        assert!(
            segment.is_deleted(3).unwrap(),
            "the deletion that met the failure marked the segment"
        );
        assert!(
            !segment.is_deleted(4).unwrap(),
            "the next deletion read the set again"
        );
    }

    /// Delete id 5 in the index of [`index_with_a_re_added_id`], held by
    /// `segment_000001`, and commit, while the doc-id set reads.
    fn delete_five(index: &crate::lexical::index::inverted::InvertedIndex) {
        use crate::lexical::index::LexicalIndex;

        let mut writer = index.writer().unwrap();
        writer.delete_document(5).unwrap();
        writer.commit().unwrap();
    }

    /// Run `check` on a reader of `index`'s `segment_000001`.
    fn with_segment_000001<T>(
        index: &crate::lexical::index::inverted::InvertedIndex,
        check: impl FnOnce(&SegmentReader) -> T,
    ) -> T {
        use crate::lexical::index::LexicalIndex;

        let reader = index.reader().unwrap();
        let inverted = reader
            .as_any()
            .downcast_ref::<InvertedIndexReader>()
            .unwrap();
        let found = inverted
            .segment_readers()
            .iter()
            .find(|segment| segment.read().unwrap().segment_info().segment_id == "segment_000001")
            .unwrap();
        check(&found.read().unwrap())
    }

    /// A commit made while a segment's doc-id set cannot be read leaves its
    /// deletion count unrecorded, for the next open to count, rather than
    /// recording the bound an unknown membership gives (Issue #1909).
    #[test]
    fn a_commit_leaves_a_deletion_count_uncounted_while_the_doc_id_set_fails() {
        use crate::lexical::index::LexicalIndex;
        use std::sync::atomic::Ordering;

        let dir = tempfile::TempDir::new().unwrap();
        let (failing, index) = index_with_a_re_added_id(dir.path());
        let mut writer = index.writer().unwrap();
        failing.armed.store(true, Ordering::SeqCst);
        let deleted = writer.delete_document(5);
        let committed = writer.commit();
        failing.armed.store(false, Ordering::SeqCst);
        deleted.unwrap();
        committed.unwrap();
        drop(writer);

        let (has_deletions, deleted_count) = with_segment_000001(&index, |segment| {
            let info = segment.segment_info();
            (info.has_deletions, info.deleted_count)
        });
        assert!(has_deletions);
        assert_eq!(deleted_count, None, "left for the next open to count");
    }

    /// A segment's live count taken while its doc-id set cannot be read is
    /// the bound an unknown membership gives, and is not kept: once the set
    /// reads, the count is exact (Issue #1909).
    #[test]
    fn a_segment_counts_its_live_documents_again_after_its_doc_id_set_fails() {
        use std::sync::atomic::Ordering;

        let dir = tempfile::TempDir::new().unwrap();
        let (failing, index) = index_with_a_re_added_id(dir.path());
        delete_five(&index);
        let (while_failing, after) = with_segment_000001(&index, |segment| {
            failing.armed.store(true, Ordering::SeqCst);
            let while_failing = segment.doc_count();
            failing.armed.store(false, Ordering::SeqCst);
            (while_failing, segment.doc_count())
        });
        // Range [1, 5] with two documents has three gaps, so the one bit is
        // not counted while the ids the segment holds are unknown.
        assert_eq!(while_failing, 2, "the bound");
        assert_eq!(after, 1, "the two documents it holds, minus 5");
    }

    /// The recount of a segment's deletions when the index opens leaves them
    /// uncounted while the doc-id set cannot be read, as it does for a
    /// deletion bitmap that cannot be read, rather than giving the bound of
    /// an unknown membership (Issue #1909).
    #[test]
    fn a_recount_leaves_deletions_uncounted_while_the_doc_id_set_fails() {
        use crate::lexical::index::inverted::InvertedIndex;
        use std::sync::atomic::Ordering;

        let dir = tempfile::TempDir::new().unwrap();
        let (failing, index) = index_with_a_re_added_id(dir.path());
        delete_five(&index);
        let info = with_segment_000001(&index, |segment| segment.segment_info().clone());
        assert!(info.has_deletions);
        failing.armed.store(true, Ordering::SeqCst);
        let while_failing = InvertedIndex::recount_deletions(failing.as_ref(), &info);
        failing.armed.store(false, Ordering::SeqCst);
        assert_eq!(while_failing, None);
        assert_eq!(
            InvertedIndex::recount_deletions(failing.as_ref(), &info),
            Some(1)
        );
    }
}
