//! Index-backed end-to-end tests for `SortField::Field` — Issue #608.
//!
//! `TopFieldCollector` had two stacked bugs: (1) `needs_more()`
//! short-circuited the searcher loop the instant the heap filled to
//! `limit`, so later-iterated documents with a better field value were
//! never seen; (2) `FieldScoredDoc::Ord` was inverted for both sort
//! directions, so once eviction *did* run (bug (1) hid this in
//! production) it discarded the best candidate instead of the worst.
//! These tests build a corpus where the true top-K by field value is
//! NOT the first-K-by-doc_id, so they fail under either bug alone.

use std::sync::Arc;

use laurus::lexical::core::field::FieldOption;
use laurus::lexical::index::config::InvertedIndexConfig;
use laurus::lexical::query::Query;
use laurus::lexical::query::fuzzy::FuzzyQuery;
use laurus::lexical::query::prefix::PrefixQuery;
use laurus::lexical::query::regexp::RegexpQuery;
use laurus::lexical::query::wildcard::WildcardQuery;
use laurus::lexical::{
    BooleanQueryBuilder, LexicalIndexConfig, LexicalSearchRequest, LexicalStore, TermQuery,
};
use laurus::storage::Storage;
use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};
use laurus::{
    BooleanOption, DataValue, DateTimeOption, Document, FloatOption, GeoEcefPoint, GeoPoint,
    IntegerOption, SortOrder, TextOption,
};

fn doc(popularity: i64) -> Document {
    Document::builder()
        .add_text("body", "alpha")
        .add_integer("popularity", popularity)
        .build()
}

/// 12 docs, `popularity` grouped so the true top-3 (either direction)
/// is never the first 3 or last 3 doc_ids encountered in iteration
/// order: doc_id 1..12 -> popularity 50,51,52, 10,11,12, 90,91,92,
/// 30,31,32.
const POPULARITY: [i64; 12] = [50, 51, 52, 10, 11, 12, 90, 91, 92, 30, 31, 32];

/// Build a store with one doc per `popularity` entry, split across
/// `n_segments` commits (one commit per chunk; auto-merge disabled via
/// a high `max_segments` threshold), mirroring
/// `lexical_multi_term_query_test.rs::store_with_segments`.
fn store_with_segments(n_segments: usize) -> (LexicalStore, Arc<dyn Storage>) {
    let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
    let config = LexicalIndexConfig::builder().max_segments(1000).build();
    let store = LexicalStore::new(storage.clone(), config).unwrap();

    let chunk = POPULARITY.len().div_ceil(n_segments);
    for (group_idx, group) in POPULARITY.chunks(chunk).enumerate() {
        for (offset, popularity) in group.iter().enumerate() {
            let doc_id = (group_idx * chunk + offset) as u64 + 1;
            store.upsert_document(doc_id, doc(*popularity)).unwrap();
        }
        store.commit().unwrap();
    }
    (store, storage)
}

/// Run a field-sorted search and return hit doc_ids **in result order**
/// (not re-sorted — result order is exactly what's under test).
fn field_sorted_ids(store: &LexicalStore, request: LexicalSearchRequest) -> Vec<u64> {
    store
        .search(request)
        .unwrap()
        .hits
        .iter()
        .map(|h| h.doc_id)
        .collect()
}

#[test]
fn field_sort_desc_single_segment() {
    let (store, _storage) = store_with_segments(1);
    let query: Box<dyn Query> = Box::new(TermQuery::new("body", "alpha"));
    let results = store
        .search(
            LexicalSearchRequest::new(query)
                .limit(3)
                .sort_by_field_desc("popularity")
                .track_total_hits(laurus::TrackTotalHits::Exact),
        )
        .unwrap();

    // True top-3 by popularity: docs 7,8,9 (90,91,92), descending.
    assert_eq!(
        results.hits.iter().map(|h| h.doc_id).collect::<Vec<_>>(),
        vec![9, 8, 7]
    );
    assert_eq!(
        results.total_hits.unwrap().value,
        12,
        "total_hits must be the true match count"
    );
}

#[test]
fn field_sort_asc_single_segment() {
    let (store, _storage) = store_with_segments(1);
    let query: Box<dyn Query> = Box::new(TermQuery::new("body", "alpha"));
    let ids = field_sorted_ids(
        &store,
        LexicalSearchRequest::new(query)
            .limit(3)
            .sort_by_field_asc("popularity"),
    );

    // True top-3 by popularity: docs 4,5,6 (10,11,12), ascending.
    // (The naive `needs_more`-only fix returns the largest 3 instead —
    // the strongest detector of the inverted-comparator bug.)
    assert_eq!(ids, vec![4, 5, 6]);
}

#[test]
fn field_sort_multi_segment() {
    let (store, _storage) = store_with_segments(4);
    let query: Box<dyn Query> = Box::new(TermQuery::new("body", "alpha"));
    let results = store
        .search(
            LexicalSearchRequest::new(query)
                .limit(3)
                .sort_by_field_desc("popularity")
                .track_total_hits(laurus::TrackTotalHits::Exact),
        )
        .unwrap();

    assert_eq!(
        results.hits.iter().map(|h| h.doc_id).collect::<Vec<_>>(),
        vec![9, 8, 7]
    );
    // #944 Phase A: the per-segment fanout must preserve the documented
    // true-match-count contract by summing per-segment totals.
    assert_eq!(
        results.total_hits.unwrap().value,
        12,
        "total_hits must remain the true match count under the fanout"
    );
}

/// #944 Phase A: `min_score` must be honored on the multi-segment
/// fanout path too (per-segment collectors apply it).
#[test]
fn field_sort_multi_segment_with_min_score() {
    let (store, _storage) = store_with_segments(4);
    let query: Box<dyn Query> = Box::new(TermQuery::new("body", "alpha"));

    let all = store
        .search(
            LexicalSearchRequest::new(query.clone_box())
                .limit(3)
                .sort_by_field_desc("popularity"),
        )
        .unwrap();
    let uniform_score = all.hits[0].score;

    let excluded = field_sorted_ids(
        &store,
        LexicalSearchRequest::new(query.clone_box())
            .limit(3)
            .min_score(uniform_score + 1.0)
            .sort_by_field_desc("popularity"),
    );
    assert!(excluded.is_empty());

    let included = field_sorted_ids(
        &store,
        LexicalSearchRequest::new(query)
            .limit(3)
            .min_score(0.0)
            .sort_by_field_desc("popularity"),
    );
    assert_eq!(included, vec![9, 8, 7]);
}

/// Issue #1314 reproduction corpus, verbatim from the issue's table:
/// docs 0-2 in one commit, docs 3-5 in the next, so a
/// `max_segments(1000)` store keeps them in separate segments. Half the
/// docs contain a word starting with "ap" (`apple`); `popularity`
/// disambiguates the field-sorted order.
const REPRO_CORPUS: [(u64, &str, i64); 6] = [
    (0, "apple red fresh", 10),
    (1, "apple green", 20),
    (2, "banana fresh", 30),
    (3, "apple fresh", 40),
    (4, "apple ripe", 50),
    (5, "cherry", 60),
];

/// Build a store holding `REPRO_CORPUS`, split across `n_segments`
/// commits.
fn store_with_repro_corpus(n_segments: usize) -> (LexicalStore, Arc<dyn Storage>) {
    let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
    let config = LexicalIndexConfig::builder().max_segments(1000).build();
    let store = LexicalStore::new(storage.clone(), config).unwrap();

    let chunk = REPRO_CORPUS.len().div_ceil(n_segments);
    for group in REPRO_CORPUS.chunks(chunk) {
        for &(id, body, popularity) in group {
            let d = Document::builder()
                .add_text("body", body)
                .add_integer("popularity", popularity)
                .build();
            store.upsert_document(id, d).unwrap();
        }
        store.commit().unwrap();
    }
    (store, storage)
}

/// Issue #1314: `search_field_sorted_fanout` handed each segment the
/// un-rewritten query, so multi-term queries -- which need the
/// top-level rewrite to enumerate terms (`tests/lexical_multi_term_query_test.rs`)
/// -- silently returned zero hits on a multi-segment index once the
/// search was sorted by field instead of score.
#[test]
fn field_sort_multi_term_queries_match_single_segment() {
    // popularity desc among docs containing "apple": 50, 40, 20, 10.
    let expected = vec![4, 3, 1, 0];

    let (single, _s1) = store_with_repro_corpus(1);
    let (multi, _s2) = store_with_repro_corpus(2);

    let queries: Vec<(&str, Box<dyn Query>)> = vec![
        ("PrefixQuery", Box::new(PrefixQuery::new("body", "ap"))),
        (
            "WildcardQuery",
            Box::new(WildcardQuery::new("body", "ap*").unwrap()),
        ),
        (
            "FuzzyQuery",
            Box::new(FuzzyQuery::new("body", "apple").max_edits(1)),
        ),
        (
            "RegexpQuery",
            Box::new(RegexpQuery::new("body", "ap.*").unwrap()),
        ),
    ];

    for (label, query) in queries {
        let single_ids = field_sorted_ids(
            &single,
            LexicalSearchRequest::new(query.clone_box())
                .limit(10)
                .sort_by_field_desc("popularity"),
        );
        assert_eq!(single_ids, expected, "{label}: single segment");

        let multi_ids = field_sorted_ids(
            &multi,
            LexicalSearchRequest::new(query)
                .limit(10)
                .sort_by_field_desc("popularity"),
        );
        assert_eq!(
            multi_ids, expected,
            "{label}: multi-segment must match single-segment, not return zero hits"
        );
    }
}

/// Issue #1314: the pruning branch (a segment whose range cannot beat
/// the running floor is only counted via `count_matches_only`, never
/// fully collected) must also search against the rewritten query --
/// before the fix it counted zero matches for a multi-term query,
/// undercounting `total_hits`. Same disjoint-range shape as
/// `field_sort_disjoint_segment_ranges_matches_unpruned` above, with a
/// `PrefixQuery` standing in for the `TermQuery`.
#[test]
fn field_sort_prefix_query_total_hits_with_pruning() {
    let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
    let config = LexicalIndexConfig::builder().max_segments(1000).build();
    let store = LexicalStore::new(storage, config).unwrap();

    // Six commits, values strictly increasing per commit, so segment
    // ranges never overlap and only the newest segment is unpruned.
    for group in 0..6u64 {
        for offset in 0..4u64 {
            let id = group * 4 + offset + 1;
            let d = Document::builder()
                .add_text("body", "apple")
                .add_integer("popularity", id as i64)
                .build();
            store.upsert_document(id, d).unwrap();
        }
        store.commit().unwrap();
    }

    let query: Box<dyn Query> = Box::new(PrefixQuery::new("body", "ap"));
    let results = store
        .search(
            LexicalSearchRequest::new(query)
                .limit(3)
                .sort_by_field_desc("popularity")
                .track_total_hits(laurus::TrackTotalHits::Exact),
        )
        .unwrap();
    assert_eq!(
        results.hits.iter().map(|h| h.doc_id).collect::<Vec<_>>(),
        vec![24, 23, 22],
        "the newest segment holds the whole answer"
    );
    assert_eq!(
        results.total_hits.unwrap().value,
        24,
        "pruned segments must still contribute their exact match count \
         once the fanout rewrites the query before counting"
    );
}

#[test]
fn field_sort_parallel_boolean() {
    // Two Should clauses (both match every doc) so the search routes
    // through `search_boolean_query_parallel`'s survivor loop rather
    // than the default single-clause loop.
    let (store, _storage) = store_with_segments(1);
    let query: Box<dyn Query> = Box::new(
        BooleanQueryBuilder::new()
            .should(Box::new(TermQuery::new("body", "alpha")))
            .should(Box::new(TermQuery::new("body", "alpha")))
            .build(),
    );
    let ids = field_sorted_ids(
        &store,
        LexicalSearchRequest::new(query)
            .limit(3)
            .sort_by_field_desc("popularity")
            .parallel(true),
    );

    assert_eq!(ids, vec![9, 8, 7]);
}

#[test]
fn field_sort_with_min_score() {
    let (store, _storage) = store_with_segments(1);
    let query: Box<dyn Query> = Box::new(TermQuery::new("body", "alpha"));

    // A term query scores every match identically, so a `min_score`
    // above that score should exclude everything without disturbing
    // the sort logic for whatever remains.
    let all = store
        .search(LexicalSearchRequest::new(query.clone_box()).limit(1))
        .unwrap();
    let uniform_score = all.hits[0].score;

    let excluded = field_sorted_ids(
        &store,
        LexicalSearchRequest::new(query.clone_box())
            .limit(3)
            .min_score(uniform_score + 1.0)
            .sort_by_field_desc("popularity"),
    );
    assert!(excluded.is_empty());

    let included = field_sorted_ids(
        &store,
        LexicalSearchRequest::new(query)
            .limit(3)
            .min_score(0.0)
            .sort_by_field_desc("popularity"),
    );
    assert_eq!(included, vec![9, 8, 7]);
}

/// #943: a doc upserted across a segment boundary must sort by its NEW
/// field value. The tombstoned pre-upsert copy's DocValues entry in the
/// older segment used to shadow it (segments are scanned oldest-first
/// with no `is_deleted` check).
#[test]
fn field_sort_reflects_upserted_value_across_segments() {
    let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
    let config = LexicalIndexConfig::builder().max_segments(1000).build();
    let store = LexicalStore::new(storage, config).unwrap();

    // Segment 1: doc 1 with the soon-to-be-stale value + doc 2.
    store.upsert_document(1, doc(10)).unwrap();
    store.upsert_document(2, doc(50)).unwrap();
    store.commit().unwrap();
    // Segment 2: doc 1 upserted with a new value + doc 3.
    store.upsert_document(1, doc(99)).unwrap();
    store.upsert_document(3, doc(20)).unwrap();
    store.commit().unwrap();

    let query: Box<dyn Query> = Box::new(TermQuery::new("body", "alpha"));
    let ids = field_sorted_ids(
        &store,
        LexicalSearchRequest::new(query)
            .limit(3)
            .sort_by_field_desc("popularity"),
    );

    assert_eq!(
        ids,
        vec![1, 2, 3],
        "doc 1 must sort by its upserted value (99), not the stale 10"
    );
}

/// Storage decorator counting `open_input` calls on `.dv` files, so a
/// test can assert DocValues are loaded once per segment rather than
/// once per `get_doc_value` call (#943; same pattern as #995's
/// stored-documents gate).
#[derive(Debug)]
struct DvOpenCountingStorage {
    inner: Arc<dyn Storage>,
    dv_opens: Arc<std::sync::atomic::AtomicU64>,
}

impl Storage for DvOpenCountingStorage {
    fn open_input(&self, name: &str) -> laurus::Result<Box<dyn laurus::storage::StorageInput>> {
        if name.ends_with(".dv") {
            self.dv_opens
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        self.inner.open_input(name)
    }
    fn create_output(&self, name: &str) -> laurus::Result<Box<dyn laurus::storage::StorageOutput>> {
        self.inner.create_output(name)
    }
    fn create_output_append(
        &self,
        name: &str,
    ) -> laurus::Result<Box<dyn laurus::storage::StorageOutput>> {
        self.inner.create_output_append(name)
    }
    fn delete_file(&self, name: &str) -> laurus::Result<()> {
        self.inner.delete_file(name)
    }
    fn file_exists(&self, name: &str) -> bool {
        self.inner.file_exists(name)
    }
    fn list_files(&self) -> laurus::Result<Vec<String>> {
        self.inner.list_files()
    }
    fn file_size(&self, name: &str) -> laurus::Result<u64> {
        self.inner.file_size(name)
    }
    fn rename_file(&self, from: &str, to: &str) -> laurus::Result<()> {
        self.inner.rename_file(from, to)
    }
    fn metadata(&self, name: &str) -> laurus::Result<laurus::storage::FileMetadata> {
        self.inner.metadata(name)
    }
    fn create_temp_output(
        &self,
        prefix: &str,
    ) -> laurus::Result<(String, Box<dyn laurus::storage::StorageOutput>)> {
        self.inner.create_temp_output(prefix)
    }
    fn sync(&self) -> laurus::Result<()> {
        self.inner.sync()
    }
    fn close(&mut self) -> laurus::Result<()> {
        Ok(())
    }
}

/// #943 / #1047 Phase 2: repeated field-sorted searches must not re-parse
/// a segment's `.dv` file per call.
///
/// Lazy per-field materialization (#1047 Phase 2) changed the *exact*
/// open count from "one open per segment" (the old eager, whole-file
/// load) to "one directory-only open, plus one payload open per field
/// the query actually touches, per segment" -- so this no longer pins a
/// literal `2`. What must still hold is the actual invariant behind the
/// old assertion: once a segment's directory is read and a field's
/// column is materialized, neither is fetched again by a later call.
/// This re-runs the identical search twice and asserts the second run
/// adds zero further `.dv` opens.
#[test]
fn doc_values_load_once_per_segment() {
    let dv_opens = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let storage: Arc<dyn Storage> = Arc::new(DvOpenCountingStorage {
        inner: Arc::new(MemoryStorage::new(MemoryStorageConfig::default())),
        dv_opens: dv_opens.clone(),
    });
    // Loose layout, explicitly: the gate counts raw `.dv` opens, which a
    // compound segment serves from its container (the caching property is
    // layout-independent; this pins it where it is observable).
    let config = LexicalIndexConfig::Inverted(laurus::lexical::InvertedIndexConfig {
        use_compound: false,
        max_segments: 1000,
        ..Default::default()
    });
    let store = LexicalStore::new(storage, config).unwrap();

    store.upsert_document(1, doc(10)).unwrap();
    store.upsert_document(2, doc(50)).unwrap();
    store.commit().unwrap();
    store.upsert_document(3, doc(99)).unwrap();
    store.upsert_document(4, doc(20)).unwrap();
    store.commit().unwrap();

    let run = |store: &LexicalStore| {
        let query: Box<dyn Query> = Box::new(TermQuery::new("body", "alpha"));
        let ids = field_sorted_ids(
            store,
            LexicalSearchRequest::new(query)
                .limit(4)
                .sort_by_field_desc("popularity"),
        );
        assert_eq!(ids, vec![3, 2, 4, 1]);
    };

    run(&store);
    let opens_after_first_search = dv_opens.load(std::sync::atomic::Ordering::Relaxed);
    assert!(
        opens_after_first_search > 0,
        "the .dv file must have been opened at least once to serve the sort"
    );

    run(&store);
    assert_eq!(
        dv_opens.load(std::sync::atomic::Ordering::Relaxed),
        opens_after_first_search,
        "a repeated search must not re-open .dv files whose directory and \
         materialized fields are already cached"
    );
}

/// #944 Phase B: with time-series-shaped data (each commit's values
/// strictly newer than the previous), segment ranges are disjoint and the
/// lead segment alone fills the top-K — every other segment gets pruned
/// to a count-only walk. Results, order and the exact `total_hits`
/// contract must all be unchanged.
#[test]
fn field_sort_disjoint_segment_ranges_matches_unpruned() {
    let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
    let config = LexicalIndexConfig::builder().max_segments(1000).build();
    let store = LexicalStore::new(storage, config).unwrap();

    // Six commits, values strictly increasing per commit: doc N has
    // popularity N, so segment ranges never overlap.
    for group in 0..6u64 {
        for offset in 0..4u64 {
            let id = group * 4 + offset + 1;
            store.upsert_document(id, doc(id as i64)).unwrap();
        }
        store.commit().unwrap();
    }

    let query: Box<dyn Query> = Box::new(TermQuery::new("body", "alpha"));
    let results = store
        .search(
            LexicalSearchRequest::new(query.clone_box())
                .limit(3)
                .sort_by_field_desc("popularity")
                .track_total_hits(laurus::TrackTotalHits::Exact),
        )
        .unwrap();
    assert_eq!(
        results.hits.iter().map(|h| h.doc_id).collect::<Vec<_>>(),
        vec![24, 23, 22],
        "the newest segment holds the whole answer"
    );
    assert_eq!(
        results.total_hits.unwrap().value,
        24,
        "pruned segments must still contribute their exact match count"
    );

    // Ascending takes the opposite end, exercising the other direction.
    let asc = store
        .search(
            LexicalSearchRequest::new(query)
                .limit(3)
                .sort_by_field_asc("popularity")
                .track_total_hits(laurus::TrackTotalHits::Exact),
        )
        .unwrap();
    assert_eq!(
        asc.hits.iter().map(|h| h.doc_id).collect::<Vec<_>>(),
        vec![1, 2, 3]
    );
    assert_eq!(asc.total_hits.unwrap().value, 24);
}

/// Issue #2154: a sort by a field puts the documents without a value last,
/// ascending and descending, in the order of their ids: in one segment and in
/// several, whose ranges overlap or not, with and without DocValues, and for
/// values with points, which rule segments out (#944), and without.
#[test]
fn documents_without_a_value_are_last_in_both_directions() {
    // The values of the documents 1 to 16. The layouts below cut them into
    // segments; the last four have none. In fours, the second segment has a
    // value for every document, and its range spans the second best value of
    // the segment that leads, descending (60) and ascending (50), so a top 2
    // needs it.
    let values: [Option<i64>; 16] = [
        None,
        Some(60),
        Some(91),
        None,
        Some(10),
        Some(12),
        Some(10),
        Some(70),
        Some(50),
        None,
        Some(-7),
        Some(70),
        None,
        None,
        None,
        None,
    ];
    let document = |value: Option<i64>| {
        let mut document = Document::builder().add_text("body", "alpha");
        if let Some(value) = value {
            let at = chrono::DateTime::from_timestamp(value, 0).unwrap();
            document = document
                .add_integer("int", value)
                .add_float("float", value as f64 / 4.0)
                .add_datetime("date", at)
                // In the order of the numbers.
                .add_text("text", format!("{:03}", value + 100))
                .add_boolean("bool", value > 11);
        }
        document.build()
    };
    let fields = ["int", "float", "date", "text", "bool"];

    for doc_values in [true, false] {
        let options = [
            ("body", FieldOption::Text(TextOption::default())),
            (
                "int",
                FieldOption::Integer(IntegerOption::default().doc_values(doc_values)),
            ),
            (
                "float",
                FieldOption::Float(FloatOption::default().doc_values(doc_values)),
            ),
            (
                "date",
                FieldOption::DateTime(DateTimeOption::default().doc_values(doc_values)),
            ),
            (
                "text",
                FieldOption::Text(TextOption::default().doc_values(doc_values)),
            ),
            (
                "bool",
                FieldOption::Boolean(BooleanOption::default().doc_values(doc_values)),
            ),
        ];
        // The ids after which a segment ends.
        for ends in [&[16][..], &[4, 16], &[4, 8, 12, 16], &[1, 3, 8, 9, 16]] {
            let config = LexicalIndexConfig::Inverted(InvertedIndexConfig {
                fields: options
                    .iter()
                    .map(|(name, option)| (name.to_string(), option.clone()))
                    .collect(),
                max_segments: 1000,
                ..Default::default()
            });
            let store = LexicalStore::new(Arc::new(MemoryStorage::new(Default::default())), config);
            let store = store.unwrap();
            // The document 4 has a value first, and loses it below.
            store.upsert_document(4, document(Some(12))).unwrap();
            store.commit().unwrap();
            for (doc_id, value) in (1_u64..).zip(values) {
                store.upsert_document(doc_id, document(value)).unwrap();
                if ends.contains(&doc_id) {
                    store.commit().unwrap();
                }
            }

            for field in fields {
                for ascending in [true, false] {
                    let mut want: Vec<u64> = (1..=16).collect();
                    want.sort_by_key(|&id| {
                        let key = values[id as usize - 1].map(|value| match field {
                            "bool" => i64::from(value > 11),
                            _ => value,
                        });
                        let key = key.map(|key| if ascending { key } else { -key });
                        (key.is_none(), key, id)
                    });
                    for limit in 1..=16 {
                        let query: Box<dyn Query> = Box::new(TermQuery::new("body", "alpha"));
                        let request = LexicalSearchRequest::new(query)
                            .limit(limit)
                            .track_total_hits(laurus::TrackTotalHits::Exact);
                        let request = if ascending {
                            request.sort_by_field_asc(field)
                        } else {
                            request.sort_by_field_desc(field)
                        };
                        let results = store.search(request).unwrap();
                        let label = format!(
                            "{field}, ascending = {ascending}, top {limit}, \
                             doc_values = {doc_values}, segments end at {ends:?}"
                        );
                        let ids: Vec<u64> = results.hits.iter().map(|hit| hit.doc_id).collect();
                        assert_eq!(ids, want[..limit], "{label}");
                        assert_eq!(results.total_hits.unwrap().value, 16, "{label}");
                    }
                }
            }
        }
    }
}

/// Issue #2143: a lexical store sorts by the distance of a field's points
/// from a center, over several segments, whose values' own order, the
/// latitude, would rule out some of them; the document without a point is
/// last either way. A field that no document has leaves the order of the ids.
#[test]
fn a_store_sorts_by_distance_across_segments() {
    let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
    let config = LexicalIndexConfig::builder().max_segments(1000).build();
    let store = LexicalStore::new(storage, config).unwrap();
    // From (0, 0), a longitude is nearer than a larger latitude.
    let places = [(1.0, 50.0), (2.0, 60.0), (30.0, 0.0), (40.0, 0.0)];
    for (doc_id, (lat, lon)) in (1..).zip(places) {
        let place = Document::builder()
            .add_text("body", "alpha")
            .add_geo("loc", lat, lon)
            .add_field("pos", DataValue::GeoEcef(GeoEcefPoint::new(lat, lon, 0.0)))
            .build();
        store.upsert_document(doc_id, place).unwrap();
        if doc_id % 2 == 0 {
            store.commit().unwrap();
        }
    }
    let nowhere = Document::builder().add_text("body", "alpha").build();
    store.upsert_document(5, nowhere).unwrap();
    store.commit().unwrap();

    let sorted = |limit: usize, sort: &dyn Fn(LexicalSearchRequest) -> LexicalSearchRequest| {
        let query: Box<dyn Query> = Box::new(TermQuery::new("body", "alpha"));
        let results = store.search(sort(LexicalSearchRequest::new(query).limit(limit)));
        let ids: Vec<u64> = results.unwrap().hits.iter().map(|hit| hit.doc_id).collect();
        ids
    };
    let origin = GeoPoint::new(0.0, 0.0);
    let center = GeoEcefPoint::new(0.0, 0.0, 0.0);
    for limit in [1, 2, 5] {
        for (order, nearest_first) in [(SortOrder::Asc, true), (SortOrder::Desc, false)] {
            let mut want = [3, 4, 1, 2, 5];
            if !nearest_first {
                want[..4].reverse();
            }
            let want = &want[..limit];
            let got = sorted(limit, &|r| r.sort_by_distance("loc", origin, order));
            assert_eq!(got, want, "loc, {order:?}, {limit}");
            let got = sorted(limit, &|r| r.sort_by_distance("pos", center, order));
            assert_eq!(got, want, "pos, {order:?}, {limit}");
        }
        let got = sorted(limit, &|r| {
            r.sort_by_distance("missing", origin, SortOrder::Desc)
        });
        assert_eq!(got, &[1, 2, 3, 4, 5][..limit], "missing, {limit}");
    }
}
