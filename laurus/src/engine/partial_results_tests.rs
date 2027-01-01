//! Partial results of a search that reaches its time limit (Issue #1980),
//! through [`Engine::search_with`] and [`Engine::search_batch_with`].
//!
//! Each stage is cut through
//! [`test_hooks::expire`](super::interrupt::test_hooks::expire), which makes
//! the search's time limit reached from a chosen check on, as real time
//! would be, without raising its flag. A search that allows partial
//! results must then return what each stage can return correctly, marked
//! partial with the limit and the stage, and an "at least" total where its
//! hits were cut.

use std::sync::Arc;
use std::time::Duration;

use super::Engine;
use super::interrupt::test_hooks;
use super::interrupt::{CancelFlag, Interrupt, Site};
use super::interrupt_tests::{TOKENS, engine, engine_with_many_terms, lexical, payloads, vectors};
use super::search::{
    GroupBy, RescoreOptions, SearchRequestBuilder, SearchResponse, TotalHits, TrackTotalHits,
    VectorSearchQuery,
};
use crate::data::Document;
use crate::error::LaurusError;
use crate::lexical::core::field::TextOption;
use crate::lexical::query::boolean::BooleanQueryBuilder;
use crate::lexical::query::term::TermQuery;
use crate::lexical::query::wildcard::WildcardQuery;
use crate::lexical::search::searcher::LexicalSearchQuery;
use crate::storage::Storage;
use crate::storage::memory::MemoryStorage;
use crate::vector::core::field::FlatOption;
use crate::vector::core::vector::Vector;
use crate::vector::store::request::{QueryVector, VectorScoreMode};

/// The reason of a cut at a stage, under [`limited`]'s limit.
fn reason(stage: &str) -> Option<String> {
    Some(format!("the request ran past the test's limit {stage}"))
}

/// A limit the test's hook reaches, held by `flag`, which is never raised.
fn limited(flag: &CancelFlag) -> Interrupt {
    Interrupt::after(Duration::from_secs(3600), "the test's limit").cancelled_by(flag)
}

/// Search, allowing partial results, with the time limit reached from the
/// `nth` check at `site` on, everywhere or at `site` only; return the
/// response and the sites whose checks stopped the work.
async fn cut(
    engine: &Engine,
    request: SearchRequestBuilder,
    site: Site,
    nth: usize,
    everywhere: bool,
) -> (SearchResponse, Vec<Site>) {
    let flag = CancelFlag::new();
    let armed = if everywhere {
        test_hooks::expire(&flag, site, nth)
    } else {
        test_hooks::expire_only(&flag, site, nth)
    };
    let response = engine
        .search_with(request.allow_partial_results(true).build(), &limited(&flag))
        .await
        .unwrap_or_else(|err| panic!("{site:?}: {err:?}"));
    (response, armed.stops())
}

fn ids(response: &SearchResponse) -> Vec<String> {
    response.results.iter().map(|hit| hit.id.clone()).collect()
}

/// The number in a test document's id, `d<n>`.
fn number(id: &str) -> usize {
    id[1..].parse().unwrap()
}

/// A search that does not allow partial results fails at its limit as
/// before, and a raised flag cancels a search that allows them.
#[tokio::test]
async fn a_cut_without_partial_results_fails_and_a_cancellation_is_never_partial() {
    let engine = engine().await;
    let flag = CancelFlag::new();
    let _armed = test_hooks::expire(&flag, Site::Scan, 1);
    let err = engine
        .search_with(lexical("title", "hello").build(), &limited(&flag))
        .await
        .unwrap_err();
    assert!(
        matches!(&err, LaurusError::DeadlineExceeded(message)
            if message == "the request ran past the test's limit"),
        "{err:?}"
    );

    let flag = CancelFlag::new();
    let _armed = test_hooks::arm(&flag, Some(Site::Scan));
    let err = engine
        .search_with(
            lexical("title", "hello")
                .allow_partial_results(true)
                .build(),
            &limited(&flag),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, LaurusError::OperationCancelled(_)), "{err:?}");
}

/// Cut before any hit is collected (at the start, while embedding): no
/// hits, marked partial, and a total of at least 0 when one is tracked.
#[tokio::test]
async fn a_search_cut_before_any_hit_returns_none_marked_partial() {
    let engine = engine().await;
    let tracked = || lexical("title", "hello").track_total_hits(TrackTotalHits::UpTo(100));
    let (response, _) = cut(&engine, tracked(), Site::Start, 1, true).await;
    assert!(response.results.is_empty());
    assert!(response.partial);
    assert_eq!(response.partial_reason, reason("before the search started"));
    assert_eq!(response.total_hits, Some(TotalHits::at_least(0)));

    let (response, _) = cut(&engine, lexical("title", "hello"), Site::Start, 1, true).await;
    assert_eq!(response.total_hits, None, "no total asked for");

    let embedded = SearchRequestBuilder::new()
        .vector_query(payloads("flat"))
        .limit(5);
    let (response, _) = cut(&engine, embedded, Site::Embedded, 1, true).await;
    assert!(response.results.is_empty());
    assert_eq!(response.partial_reason, reason("while embedding the query"));

    // An invalid total is refused before the start could cut the search.
    let flag = CancelFlag::new();
    let _armed = test_hooks::expire(&flag, Site::Start, 1);
    let err = engine
        .search_with(
            lexical("title", "hello")
                .track_total_hits(TrackTotalHits::UpTo(0))
                .allow_partial_results(true)
                .build(),
            &limited(&flag),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, LaurusError::InvalidArgument(_)), "{err:?}");
}

/// A filter cut while its documents are read gives no hits and a total of
/// at least 0, never "exactly 0", and the half-read set is not cached.
#[tokio::test]
async fn a_filter_cut_gives_no_hits_and_is_not_cached() {
    let engine = engine().await;
    let filtered = || {
        lexical("title", "hello")
            .filter_query(Box::new(TermQuery::new("title", "w1")))
            .track_total_hits(TrackTotalHits::UpTo(100))
    };
    let (response, stops) = cut(&engine, filtered(), Site::Filter, 1, true).await;
    assert!(response.results.is_empty());
    assert_eq!(response.total_hits, Some(TotalHits::at_least(0)));
    assert_eq!(
        response.partial_reason,
        reason("while reading the filter's documents")
    );
    assert_eq!(stops.first(), Some(&Site::Filter));

    let complete = engine
        .search_with(
            filtered().allow_partial_results(true).build(),
            &Interrupt::never(),
        )
        .await
        .unwrap();
    assert_eq!(ids(&complete), ["d1"]);
    assert!(!complete.partial);
    assert_eq!(complete.partial_reason, None);
    assert_eq!(complete.total_hits, Some(TotalHits::exact(1)));
}

/// A term expansion cut gives no hits from the lexical side; a hybrid
/// search keeps the vector side's.
#[tokio::test]
async fn an_expansion_cut_gives_no_lexical_hits_and_keeps_the_vector_side() {
    let engine = engine_with_many_terms().await;
    let request = SearchRequestBuilder::new()
        .lexical_query(LexicalSearchQuery::Obj(Box::new(
            WildcardQuery::new("title", "*zz").unwrap(),
        )))
        .limit(5);
    let (response, _) = cut(&engine, request, Site::TermBlocks, 1, true).await;
    assert!(response.results.is_empty());
    assert_eq!(
        response.partial_reason,
        reason("while expanding the query's terms")
    );

    let engine = super::interrupt_tests::engine().await;
    let vector_only = engine
        .search_with(vectors("flat").build(), &Interrupt::never())
        .await
        .unwrap();
    let hybrid = vectors("flat").lexical_query(LexicalSearchQuery::Obj(Box::new(
        WildcardQuery::new("title", "wor*").unwrap(),
    )));
    let (response, _) = cut(&engine, hybrid, Site::Terms, 1, false).await;
    assert!(response.partial);
    assert!(!response.results.is_empty(), "the vector side's hits");
    let vector_ids = ids(&vector_only);
    for id in ids(&response) {
        assert!(vector_ids.contains(&id), "{id} is a vector hit");
    }
}

/// The scan keeps the top hits of what it read: cut at its second check,
/// after 2,048 documents, a search over 3,000 returns none of the 500 that
/// come last and score best, and an "at least" total.
#[tokio::test]
async fn a_scan_cut_keeps_the_top_hits_of_what_it_read() {
    let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
    let schema = crate::engine::schema::Schema::builder()
        .add_text_field("title", TextOption::default())
        .build();
    let engine = Engine::new(storage, schema).await.unwrap();
    for n in 0..3_000 {
        let title = if n < 2_500 {
            "x filler filler filler filler filler"
        } else {
            "x"
        };
        let document = Document::builder().add_text("title", title).build();
        engine
            .put_document(&format!("d{n}"), document)
            .await
            .unwrap();
    }
    engine.commit().await.unwrap();
    let request = || lexical("title", "x").track_total_hits(TrackTotalHits::Exact);

    let complete = engine
        .search_with(request().build(), &Interrupt::never())
        .await
        .unwrap();
    assert!(ids(&complete).iter().all(|id| number(id) >= 2_500));

    let (response, _) = cut(&engine, request(), Site::Scan, 2, true).await;
    assert_eq!(response.results.len(), 5);
    assert!(
        ids(&response).iter().all(|id| number(id) < 2_048),
        "{:?}",
        ids(&response)
    );
    assert_eq!(response.partial_reason, reason("while scanning postings"));
    let total = response.total_hits.unwrap();
    assert_eq!(total, TotalHits::at_least(total.value));
    assert!(total.value < 3_000, "{total:?}");
    assert!(
        response.results.iter().all(|hit| hit.document.is_some()),
        "the page is read past the cut"
    );
}

/// Over three segments, the one whose scan ran first is complete and the
/// others are cut at their first check: the hits all come from one
/// segment, merged, rather than none.
#[tokio::test]
async fn a_segment_cut_keeps_the_hits_of_the_segments_that_finished() {
    let engine = engine().await;
    let (response, stops) = cut(&engine, lexical("title", "hello"), Site::Scan, 2, true).await;
    assert_eq!(response.partial_reason, reason("while scanning postings"));
    assert!(!response.results.is_empty());
    let segments: Vec<usize> = ids(&response).iter().map(|id| number(id) / 20).collect();
    assert!(
        segments.iter().all(|segment| *segment == segments[0]),
        "{segments:?}"
    );
    assert!(!stops.contains(&Site::Resolve), "{stops:?}");
}

/// A parallel Boolean query cut while a clause runs gives no hits: a
/// clause cut short would give a document a wrong score, or a `MUST_NOT`
/// clause let the document it excludes through. On one rayon thread the
/// clauses run in order: the `MUST_NOT` clause's one check, then the `MUST`
/// clause's at its first document and after 2,048, where it is cut with
/// 2,048 documents collected, one of them the excluded `d1`.
#[test]
fn a_parallel_boolean_cut_gives_no_hits() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let engine = runtime.block_on(engine_with_many_terms());
        let request = || {
            let query = BooleanQueryBuilder::new()
                .must_not(Box::new(TermQuery::new("title", "t00001")))
                .must(Box::new(TermQuery::new("title", "pa")))
                .build();
            SearchRequestBuilder::new()
                .lexical_query(LexicalSearchQuery::Obj(Box::new(query)))
                .lexical_parallel(true)
                .limit(5)
        };
        let complete = runtime
            .block_on(engine.search_with(request().build(), &Interrupt::never()))
            .unwrap();
        assert_eq!(complete.results.len(), 5);

        let flag = CancelFlag::new();
        let _armed = test_hooks::expire(&flag, Site::Scan, 3);
        let response = runtime
            .block_on(engine.search_with(
                request().allow_partial_results(true).build(),
                &limited(&flag),
            ))
            .unwrap();
        assert!(response.partial);
        assert!(response.results.is_empty(), "{:?}", ids(&response));
    });
}

/// A scan whose collector has a floor, served by the default loop, keeps
/// the top hits of what it read. Every 64th of 3,000 documents is short,
/// and shorter every 128, so each block of postings holds a document that
/// beats every one before it: the loop skips no block and reads every
/// document. Cut after 2,048, it returns hits from those, and the complete
/// search later ones.
#[tokio::test]
async fn a_scan_with_a_floor_cut_keeps_the_top_hits_of_what_it_read() {
    let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
    let schema = crate::engine::schema::Schema::builder()
        .add_text_field("title", TextOption::default())
        .build();
    let engine = Engine::new(storage, schema).await.unwrap();
    for n in 0..3_000 {
        let fillers = if n % 64 == 0 { 24 - n / 128 } else { 40 };
        let document = Document::builder()
            .add_text("title", format!("x{}", " f".repeat(fillers)))
            .build();
        engine
            .put_document(&format!("d{n}"), document)
            .await
            .unwrap();
    }
    engine.commit().await.unwrap();

    let complete = engine
        .search_with(lexical("title", "x").build(), &Interrupt::never())
        .await
        .unwrap();
    assert!(
        ids(&complete).iter().all(|id| number(id) >= 2_048),
        "{:?}",
        ids(&complete)
    );

    let (response, _) = cut(&engine, lexical("title", "x"), Site::Scan, 2, true).await;
    assert_eq!(response.results.len(), 5);
    assert!(
        ids(&response).iter().all(|id| number(id) < 2_048),
        "{:?}",
        ids(&response)
    );
    assert_eq!(response.partial_reason, reason("while scanning postings"));
}

/// Vector scans and walks keep what they found; several query vectors
/// whose scores are summed give no vector hits, while their maximum keeps
/// its candidates.
#[tokio::test]
async fn vector_cuts_keep_what_was_found_unless_scores_are_summed() {
    let engine = engine().await;
    let (response, _) = cut(&engine, vectors("flat"), Site::VectorScan, 2, false).await;
    assert!(!response.results.is_empty());
    let segments: Vec<usize> = ids(&response).iter().map(|id| number(id) / 20).collect();
    assert!(segments.iter().all(|segment| *segment == segments[0]));
    assert_eq!(response.partial_reason, reason("while scanning vectors"));

    // Cut at its first node, each walk keeps the entry point it started
    // from.
    let (response, _) = cut(&engine, vectors("hnsw"), Site::Hnsw, 1, false).await;
    assert!(!response.results.is_empty());
    assert_eq!(
        response.partial_reason,
        reason("while walking the HNSW graph")
    );

    // Only the segments' head checks reach the limit: the segment that
    // started first is searched whole, the others not at all.
    let (response, _) = cut(&engine, vectors("flat"), Site::VectorSegment, 2, false).await;
    assert!(!response.results.is_empty());
    let segments: Vec<usize> = ids(&response).iter().map(|id| number(id) / 20).collect();
    assert!(segments.iter().all(|segment| *segment == segments[0]));
    assert_eq!(
        response.partial_reason,
        reason("while searching vector segments")
    );

    let two_vectors = |mode: VectorScoreMode| {
        let query = |x: f32| QueryVector {
            vector: Vector::new(vec![1.0, x, 0.0, 0.0]),
            weight: 1.0,
            fields: Some(vec!["flat".to_string()]),
        };
        SearchRequestBuilder::new()
            .vector_query(VectorSearchQuery::Vectors(vec![query(0.0), query(0.5)]))
            .vector_score_mode(mode)
            .limit(5)
    };
    let (response, _) = cut(
        &engine,
        two_vectors(VectorScoreMode::WeightedSum),
        Site::VectorScan,
        2,
        true,
    )
    .await;
    assert!(response.partial);
    assert!(response.results.is_empty(), "{:?}", ids(&response));
    let (response, _) = cut(
        &engine,
        two_vectors(VectorScoreMode::MaxSim),
        Site::VectorScan,
        2,
        true,
    )
    .await;
    assert!(!response.results.is_empty());

    // A hybrid search keeps its lexical hits when its summed vector side is
    // cut, its vector scans only reaching the limit.
    let hybrid = two_vectors(VectorScoreMode::WeightedSum).lexical_query(LexicalSearchQuery::Obj(
        Box::new(TermQuery::new("title", "w1")),
    ));
    let (response, _) = cut(&engine, hybrid, Site::VectorScan, 2, false).await;
    assert_eq!(ids(&response), ["d1"]);
    assert_eq!(response.partial_reason, reason("while scanning vectors"));

    // Once a document is deleted, segments of so few are not walked (Issue
    // #2138): the one that started first is scanned, the others not at all.
    // The tests of the HNSW index cut the walk of a larger one.
    engine.delete_documents("d5").await.unwrap();
    engine.commit().await.unwrap();
    let (response, _) = cut(&engine, vectors("hnsw"), Site::VectorScan, 2, false).await;
    assert!(!response.results.is_empty());
    let segments: Vec<usize> = ids(&response).iter().map(|id| number(id) / 20).collect();
    assert!(segments.iter().all(|segment| *segment == segments[0]));
    assert_eq!(response.partial_reason, reason("while scanning vectors"));
}

/// A rescore cut returns the first stage's order and scores.
#[tokio::test]
async fn a_rescore_cut_returns_the_first_stage() {
    let engine = engine().await;
    let first_stage = engine
        .search_with(vectors("flat").build(), &Interrupt::never())
        .await
        .unwrap();
    let rescored = vectors("flat").rescore(
        RescoreOptions::late_interaction(TOKENS, vec![Vector::new(vec![0.0, 1.0, 0.0, 0.0])])
            .window_size(10),
    );
    let (response, _) = cut(&engine, rescored, Site::Rescore, 1, true).await;
    assert_eq!(ids(&response), ids(&first_stage));
    let scores = |response: &SearchResponse| -> Vec<f32> {
        response.results.iter().map(|hit| hit.score).collect()
    };
    assert_eq!(scores(&response), scores(&first_stage));
    assert_eq!(response.partial_reason, reason("while rescoring"));
}

/// An engine over `title` (Text), `g` (Text with DocValues) and `flat`
/// (Flat, 4 dimensions), one segment of 20 documents that all hold `hello`,
/// equally: `g` is `a` for `d0` to `d9` and `b` for the rest, and `d<n>`'s
/// vector is nearer `[1, 0, 0, 0]` the smaller `n`. A search for two groups
/// of one hit asks for 4 hits, then 8, and finds the second group in its
/// third round.
async fn grouped_engine() -> Engine {
    let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
    let schema = crate::engine::schema::Schema::builder()
        .add_text_field("title", TextOption::default())
        .add_text_field("g", TextOption::default().doc_values(true))
        .add_flat_field("flat", FlatOption::new(4))
        .build();
    let engine = Engine::new(storage, schema).await.unwrap();
    for n in 0..20 {
        let document = Document::builder()
            .add_text("title", "hello")
            .add_text("g", if n < 10 { "a" } else { "b" })
            .add_vector("flat", vec![1.0, n as f32 / 100.0, 0.0, 0.0])
            .build();
        engine
            .put_document(&format!("d{n}"), document)
            .await
            .unwrap();
    }
    engine.commit().await.unwrap();
    engine
}

/// A grouped search cut in a later round returns the groups of the round
/// before; cut at the head of its first round, none.
#[tokio::test]
async fn a_group_round_cut_returns_the_round_before() {
    let engine = grouped_engine().await;
    let grouped = || {
        lexical("title", "hello")
            .group_by(GroupBy::new("g"))
            .limit(2)
    };
    let complete = engine
        .search_with(grouped().build(), &Interrupt::never())
        .await
        .unwrap();
    assert_eq!(complete.results.len(), 2, "both groups, in round 3");

    let (response, _) = cut(&engine, grouped(), Site::GroupRound, 2, true).await;
    assert_eq!(ids(&response), ["d0"], "round 1's one group");
    assert_eq!(
        response.partial_reason,
        reason("before widening the groups")
    );

    let (response, _) = cut(&engine, grouped(), Site::Scan, 2, true).await;
    assert_eq!(ids(&response), ["d0"], "round 2 cut: round 1's groups");
    assert_eq!(response.partial_reason, reason("while scanning postings"));

    let (response, _) = cut(&engine, grouped(), Site::GroupRound, 1, true).await;
    assert!(response.results.is_empty());
    assert!(response.partial);
}

/// A first round cut by the lexical `timeout_ms` ends the rounds with its
/// groups: a next round's head check, which reads the search's own limit,
/// would pass, and the round run only to be dropped. The vector side keeps
/// the first round from reading as exhausted.
#[tokio::test]
async fn a_first_round_cut_by_the_lexical_timeout_ends_the_rounds() {
    let engine = grouped_engine().await;
    let flag = CancelFlag::new();
    // A second round's head check would stop, and be recorded.
    let armed = test_hooks::expire_only(&flag, Site::GroupRound, 2);
    let hybrid = vectors("flat")
        .lexical_query(LexicalSearchQuery::Obj(Box::new(TermQuery::new(
            "title", "hello",
        ))))
        .group_by(GroupBy::new("g"))
        .lexical_timeout_ms(0)
        .allow_partial_results(true)
        .limit(2);
    let response = engine
        .search_with(hybrid.build(), &limited(&flag))
        .await
        .unwrap();
    assert_eq!(ids(&response), ["d0"], "round 1's one group");
    assert_eq!(
        response.partial_reason.as_deref(),
        Some("the request ran past the lexical timeout_ms of 0 ms while scanning postings")
    );
    assert!(
        !armed.stops().contains(&Site::GroupRound),
        "{:?}",
        armed.stops()
    );
}

/// Highlighting cut at the second hit keeps the hits, the first one
/// highlighted, and the total, which the cut did not touch.
#[tokio::test]
async fn a_highlight_cut_keeps_the_hits_and_the_total() {
    let engine = engine().await;
    let highlighted = || {
        lexical("title", "hello")
            .highlight(vec!["title".to_string()])
            .track_total_hits(TrackTotalHits::Exact)
    };
    let (response, _) = cut(&engine, highlighted(), Site::Highlight, 2, true).await;
    assert_eq!(response.results.len(), 5);
    assert!(!response.results[0].highlights.is_empty());
    assert!(
        response.results[1..]
            .iter()
            .all(|hit| hit.highlights.is_empty())
    );
    assert_eq!(response.total_hits, Some(TotalHits::exact(60)));
    assert_eq!(response.partial_reason, reason("while highlighting"));
}

/// A search that allows partial results and finished is complete, though
/// its limit was reached after its last check; without partial results,
/// the final check fails it as before.
#[tokio::test]
async fn a_finished_search_is_complete_though_its_limit_passed() {
    let engine = engine().await;
    // `hello` keeps the query from being taken as empty before the timeout
    // path, and `absent` has no postings: the conjunction matches nothing,
    // no scan loop runs, and only the final check sees the limit.
    let request = || {
        let query = BooleanQueryBuilder::new()
            .must(Box::new(TermQuery::new("title", "hello")))
            .must(Box::new(TermQuery::new("title", "absent")))
            .build();
        SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::Obj(Box::new(query)))
            .lexical_timeout_ms(0)
    };
    let response = engine
        .search_with(
            request().allow_partial_results(true).build(),
            &Interrupt::never(),
        )
        .await
        .unwrap();
    assert!(response.results.is_empty());
    assert!(!response.partial);
    let err = engine
        .search_with(request().build(), &Interrupt::never())
        .await
        .unwrap_err();
    assert!(matches!(err, LaurusError::DeadlineExceeded(_)), "{err:?}");
}

/// With a real clock, the lexical `timeout_ms` of 0 cuts the scan, and the
/// reason names it as the caller set it.
#[tokio::test]
async fn the_lexical_timeout_ms_names_the_cut() {
    let engine = engine().await;
    let response = engine
        .search_with(
            lexical("title", "hello")
                .lexical_timeout_ms(0)
                .allow_partial_results(true)
                .build(),
            &Interrupt::never(),
        )
        .await
        .unwrap();
    assert!(response.partial);
    assert_eq!(
        response.partial_reason.as_deref(),
        Some("the request ran past the lexical timeout_ms of 0 ms while scanning postings")
    );
}

/// In a batch, each search reads its own `allow_partial_results` and has
/// its own mark: one that finished, one cut, one cut before it started; a
/// search that does not allow partial results and is cut fails the batch.
#[tokio::test]
async fn a_batch_marks_each_search() {
    let engine = engine().await;
    let flag = CancelFlag::new();
    // The first search checks twice at its scan: in the one segment that
    // holds `w1`, and once it finished; the second is cut at its first.
    let _armed = test_hooks::expire(&flag, Site::Scan, 3);
    let responses = engine
        .search_batch_with(
            vec![
                lexical("title", "w1").build(),
                lexical("title", "hello")
                    .allow_partial_results(true)
                    .build(),
                lexical("title", "hello")
                    .allow_partial_results(true)
                    .build(),
            ],
            &limited(&flag),
        )
        .await
        .unwrap();
    assert_eq!(ids(&responses[0]), ["d1"]);
    assert!(!responses[0].partial);
    assert!(responses[1].partial);
    assert_eq!(
        responses[1].partial_reason,
        reason("while scanning postings")
    );
    assert!(responses[2].results.is_empty());
    assert_eq!(
        responses[2].partial_reason,
        reason("before the search started")
    );

    let flag = CancelFlag::new();
    let _armed = test_hooks::expire(&flag, Site::Scan, 1);
    let err = engine
        .search_batch_with(
            vec![
                lexical("title", "hello")
                    .allow_partial_results(true)
                    .build(),
                lexical("title", "hello").build(),
            ],
            &limited(&flag),
        )
        .await
        .unwrap_err();
    assert!(
        matches!(&err, LaurusError::BatchSearch { failed_index: 1, source }
            if matches!(**source, LaurusError::DeadlineExceeded(_))),
        "{err:?}"
    );
}

/// A vector segment's refill round, cut, keeps the live hits of the round
/// before. The older segment holds 8 documents nearest the query, all
/// upserted far away in the newer one, then 2 live ones and 5 further
/// away: its first round finds 2 live hits of the 5 asked for and widens.
/// On one rayon thread the segments are probed in order, the newer first,
/// so the third vector scan is that refill round.
#[cfg(feature = "native")]
#[test]
fn a_cut_refill_round_keeps_the_round_before() {
    use crate::vector::DistanceMetric;
    use crate::vector::index::VectorIndex;
    use crate::vector::index::config::FlatIndexConfig;
    use crate::vector::index::flat::segmented::SegmentedFlatIndex;
    use crate::vector::search::searcher::{VectorIndexQuery, VectorIndexQueryParams};

    let doc_vec = |i: u64| {
        let t = i as f32 * 0.001;
        let mut v = vec![0.0f32; 16];
        v[0] = t.cos();
        v[1] = t.sin();
        v[2] = (t * 2.0).cos();
        v[3] = (t * 3.0).sin();
        Vector::new(v)
    };
    let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
    let index = SegmentedFlatIndex::open_or_create(
        storage,
        "vector_index",
        FlatIndexConfig {
            dimension: 16,
            normalize_vectors: false,
            distance_metric: DistanceMetric::Cosine,
            segmented: true,
            ..Default::default()
        },
    )
    .unwrap();
    {
        let mut writer = index.writer().unwrap();
        let mut batch: Vec<_> = (1..=8u64)
            .map(|i| (i, "v".to_string(), doc_vec(i)))
            .collect();
        batch.push((100, "v".to_string(), doc_vec(9)));
        batch.push((101, "v".to_string(), doc_vec(10)));
        for j in 0..5u64 {
            batch.push((102 + j, "v".to_string(), doc_vec(20 + j)));
        }
        writer.add_vectors(batch).unwrap();
        writer.commit().unwrap();
    }
    {
        let mut writer = index.writer().unwrap();
        for id in 1..=8u64 {
            writer.delete_document(id).unwrap();
            writer
                .add_vectors(vec![(id, "v".to_string(), doc_vec(9000 + id))])
                .unwrap();
        }
        writer.commit().unwrap();
    }
    let searcher = index.searcher().unwrap();
    let query = VectorIndexQuery {
        query: doc_vec(0),
        params: VectorIndexQueryParams {
            top_k: 5,
            ..Default::default()
        },
        field_name: Some("v".to_string()),
        filter: None,
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let doc_ids = |results: crate::vector::search::searcher::VectorIndexQueryResults| {
        let mut ids: Vec<u64> = results.results.iter().map(|hit| hit.doc_id).collect();
        ids.sort_unstable();
        ids
    };

    let complete = pool.install(|| searcher.search(&query)).unwrap();
    assert_eq!(doc_ids(complete), [100, 101, 102, 103, 104]);

    let flag = CancelFlag::new();
    let _armed = test_hooks::expire_only(&flag, Site::VectorScan, 3);
    let partial = limited(&flag).for_partial_results();
    let results = pool
        .install(|| {
            let _entered = partial.enter();
            searcher.search(&query)
        })
        .unwrap();
    // The newer segment's far copies fill the rest of the page.
    let ids = doc_ids(results);
    assert!(
        ids.contains(&100) && ids.contains(&101),
        "the first round's live hits: {ids:?}"
    );
    assert!(!ids.iter().any(|id| (102..=106).contains(id)), "{ids:?}");
    assert_eq!(
        partial.cut().and_then(|cut| cut.site),
        Some(Site::VectorScan)
    );
}

/// The query strings of a spell correction's collations, best first.
fn collations(result: &super::spell_correction::SpellCorrectionResult) -> Vec<&str> {
    result
        .collations
        .iter()
        .map(|collation| collation.query.as_str())
        .collect()
}

/// A search with a spell correction that allows partial results keeps
/// what it found, marked partial: uncorrected when the search or its
/// suggestions are cut, and without the collation when the collation's
/// search is cut before it finds a document, as any collation that finds
/// none; a collation whose cut search found documents stands.
#[tokio::test]
async fn a_spell_correction_cut_keeps_the_search_uncorrected() {
    use super::spell_correction::SpellCorrection;

    let engine = engine().await;
    let request = || {
        SearchRequestBuilder::new()
            .query_dsl("title:helo")
            .spell_correction(SpellCorrection::new())
            .limit(5)
    };
    let complete = engine
        .search_with(
            request().allow_partial_results(true).build(),
            &Interrupt::never(),
        )
        .await
        .unwrap();
    let corrected = complete.spell_correction.unwrap();
    assert!(!corrected.suggestions.is_empty());
    assert_eq!(collations(&corrected), ["title:hello"]);
    assert!(!complete.partial);

    let (response, _) = cut(&engine, request(), Site::SuggestToken, 1, true).await;
    let uncorrected = response.spell_correction.unwrap();
    assert!(uncorrected.suggestions.is_empty());
    assert!(uncorrected.collations.is_empty());
    assert_eq!(response.partial_reason, reason("while suggesting"));

    // The lexical `timeout_ms` cuts the search but not the suggestions: the
    // search's count is a lower bound, which decides no correction.
    let response = engine
        .search_with(
            SearchRequestBuilder::new()
                .query_dsl("title:helo title:w1")
                .spell_correction(SpellCorrection::new())
                .lexical_timeout_ms(0)
                .allow_partial_results(true)
                .limit(5)
                .build(),
            &Interrupt::never(),
        )
        .await
        .unwrap();
    let uncorrected = response.spell_correction.unwrap();
    assert!(uncorrected.suggestions.is_empty(), "{uncorrected:?}");
    assert!(uncorrected.collations.is_empty());
    assert_eq!(
        response.partial_reason.as_deref(),
        Some("the request ran past the lexical timeout_ms of 0 ms while scanning postings")
    );

    // `helo` has no postings, so the scans checked are the collation's.
    let (response, _) = cut(&engine, request(), Site::Scan, 1, false).await;
    let without_collation = response.spell_correction.unwrap();
    assert!(!without_collation.suggestions.is_empty());
    assert!(without_collation.collations.is_empty());
    assert_eq!(response.partial_reason, reason("while scanning postings"));

    // Cut at its second scan, the collation's search has searched one of
    // the three segments whole and found its documents: the collation
    // stands, with the count of a search cut short, and the response is
    // partial. Replacing the results, it takes the cut search's.
    let tracked = || request().track_total_hits(TrackTotalHits::UpTo(100));
    let (response, _) = cut(&engine, tracked(), Site::Scan, 2, false).await;
    let found = response.spell_correction.unwrap();
    assert_eq!(collations(&found), ["title:hello"]);
    let total = found.collations[0].total_hits.unwrap();
    assert_eq!(total, TotalHits::at_least(total.value));
    assert!(response.partial);

    let replacing = || {
        SearchRequestBuilder::new()
            .query_dsl("title:helo")
            .spell_correction(SpellCorrection::new().replace_below(1))
            .track_total_hits(TrackTotalHits::UpTo(100))
            .limit(5)
    };
    let (response, _) = cut(&engine, replacing(), Site::Scan, 2, false).await;
    assert!(response.spell_correction.unwrap().replaced);
    assert!(!response.results.is_empty());
    let total = response.total_hits.unwrap();
    assert_eq!(total, TotalHits::at_least(total.value));
    assert!(response.partial);
}

/// Issue #1991: a union hybrid collation found by its words replaces the
/// results with its hybrid query's only if that search finds documents,
/// which it does not when it is cut: then the results stay the search's
/// own, the collation is reported, and the response is partial.
#[tokio::test]
async fn a_cut_hybrid_replacement_keeps_the_results() {
    use super::spell_correction::SpellCorrection;

    let engine = engine().await;
    // The vector finds documents whatever the words, so the thresholds are
    // above what it finds.
    let request = || {
        vectors("flat").query_dsl("title:helo").spell_correction(
            SpellCorrection::new()
                .suggest_below(1000)
                .replace_below(1000),
        )
    };
    let complete = engine
        .search_with(
            request().allow_partial_results(true).build(),
            &Interrupt::never(),
        )
        .await
        .unwrap();
    let corrected = complete.spell_correction.unwrap();
    assert_eq!(collations(&corrected), ["title:hello"]);
    assert!(corrected.replaced, "the control replaces the results");

    // The checks at the start of a search: the request's, the search as
    // written, the collation's words, and its hybrid query, which is cut.
    let (response, stops) = cut(&engine, request(), Site::Start, 4, false).await;
    let found = response.spell_correction.unwrap();
    assert_eq!(collations(&found), ["title:hello"]);
    assert!(!found.replaced);
    assert!(!response.results.is_empty(), "the search's own results");
    assert!(response.partial);
    assert_eq!(stops, [Site::Start]);
}

/// Issue #1991: once a collation's try is cut, no further try starts, even
/// one that the collations to try still hold; the collations found before
/// the cut stand.
#[tokio::test]
async fn a_cut_try_ends_the_tries() {
    use super::spell_correction::SpellCorrection;

    let engine = engine().await;
    // `wurd5` has no postings, so the scans checked are the tries'. Its two
    // suggestions make two collations to try.
    let request = || {
        SearchRequestBuilder::new()
            .query_dsl("title:wurd5")
            .spell_correction(
                SpellCorrection::new()
                    .num_sug(2)
                    .max_collation_tries(2)
                    .max_collations(2),
            )
            .limit(5)
    };
    let complete = engine
        .search_with(
            request().allow_partial_results(true).build(),
            &Interrupt::never(),
        )
        .await
        .unwrap();
    assert_eq!(
        complete.spell_correction.unwrap().collations.len(),
        2,
        "the request must have two collations to try"
    );

    // The limit is reached at the first try's first scan, and stays so: a
    // second try would be stopped at its start.
    let (response, stops) = cut(&engine, request(), Site::Scan, 1, true).await;
    assert!(response.spell_correction.unwrap().collations.is_empty());
    assert!(response.partial);
    assert!(stops.contains(&Site::Scan), "{stops:?}");
    assert!(!stops.contains(&Site::Start), "a try started: {stops:?}");
}

/// Issue #2004: a cut while a language model orders the collations keeps
/// the words' suggestions, starts no try, and marks the response partial.
/// Every word and suggestion is unseen in the model's field, and the kept
/// words score as the suggestions do, so every combination ties and none
/// is cut by the bound: the 13 words' 16,382 steps reach the check at the
/// 4,096th.
#[tokio::test]
async fn a_cut_while_the_collations_are_ordered_keeps_the_suggestions() {
    use super::spell_correction::{CollationLanguageModel, SpellCorrection};

    let schema = crate::Schema::from_toml(
        r#"
default_fields = ["body"]

[analyzers.shingles]
tokenizer = { type = "regex" }
token_filters = [{ type = "lowercase" }, { type = "shingle", max_shingle_size = 3 }]

[fields.body.Text]

[fields.body_lm.Text]
analyzer = "shingles"
"#,
    )
    .unwrap();
    let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
    let engine = Engine::new(storage, schema).await.unwrap();
    let words = [
        "apple", "bread", "chair", "dance", "eagle", "flame", "grape", "house", "igloo", "jelly",
        "knife", "lemon", "mango",
    ];
    let doc = Document::builder()
        .add_text("body", words.join(" "))
        .add_text("body_lm", "zzzz yyyy")
        .build();
    engine.put_document("1", doc).await.unwrap();
    engine.commit().await.unwrap();

    // Each word with its last letter replaced: one suggestion each, of one
    // score.
    let query: Vec<String> = words
        .iter()
        .map(|word| format!("{}x", &word[..4]))
        .collect();
    let request = || {
        SearchRequestBuilder::new()
            .query_dsl(query.join(" "))
            .spell_correction(
                SpellCorrection::new()
                    .max_collation_tries(100)
                    .language_model(
                        CollationLanguageModel::new("body_lm").real_word_error_likelihood(0.8),
                    ),
            )
            .limit(5)
    };
    let complete = engine
        .search_with(
            request().allow_partial_results(true).build(),
            &Interrupt::never(),
        )
        .await
        .unwrap();
    let corrected = complete.spell_correction.unwrap();
    assert!(
        corrected
            .suggestions
            .iter()
            .all(|suggestion| suggestion.words.len() == 1
                && suggestion.words[0].score == corrected.suggestions[0].words[0].score),
        "{corrected:?}"
    );
    assert!(!corrected.collations.is_empty());

    // The 13 words' checks, then the ordering's first.
    let (response, stops) = cut(&engine, request(), Site::SuggestToken, 14, true).await;
    let ordered = response.spell_correction.unwrap();
    assert_eq!(ordered.suggestions.len(), 13);
    assert!(ordered.collations.is_empty());
    assert_eq!(response.partial_reason, reason("while suggesting"));
    assert!(!stops.contains(&Site::Start), "a try started: {stops:?}");
}
