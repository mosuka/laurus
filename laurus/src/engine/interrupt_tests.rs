//! The time limit and the cancellation of one search or suggest (Issue
//! #1965), through [`Engine::search_with`], [`Engine::search_batch_with`]
//! and [`Engine::suggest_with`].
//!
//! Each stage the work checks is tripped through
//! [`test_hooks::arm`](super::interrupt::test_hooks::arm), which raises the
//! search's flag at that stage's first check, and the search must stop
//! there with [`LaurusError::OperationCancelled`].

use std::any::Any;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;

use super::Engine;
use super::interrupt::test_hooks;
use super::interrupt::{CancelFlag, Interrupt, Site};
use super::schema::{FieldOption, Schema};
use super::search::{
    GroupBy, RescoreOptions, SearchRequest, SearchRequestBuilder, TrackTotalHits, VectorSearchQuery,
};
use super::suggest::SuggestRequest;
use crate::data::{DataValue, Document};
use crate::embedding::embedder::{EmbedInput, EmbedInputType, Embedder};
use crate::error::LaurusError;
use crate::lexical::core::field::TextOption;
use crate::lexical::query::term::TermQuery;
use crate::lexical::query::wildcard::WildcardQuery;
use crate::lexical::search::searcher::LexicalSearchQuery;
use crate::storage::Storage;
use crate::storage::memory::MemoryStorage;
use crate::vector::core::field::{FlatOption, HnswOption, MultiVectorOption};
use crate::vector::core::vector::Vector;
use crate::vector::search::searcher::{VectorSearchParams, VectorSearchRequest};
use crate::vector::store::request::{QueryPayload, QueryVector};

/// The multi-vector field a rescore reads.
pub(super) const TOKENS: &str = "tokens";

/// An embedder that maps every text to the same 4-dimension unit vector,
/// counts its calls, and raises `flag` at the call numbered `raise_at`.
#[derive(Debug)]
struct RaisingEmbedder {
    calls: Arc<AtomicUsize>,
    flag: CancelFlag,
    raise_at: usize,
}

#[async_trait]
impl Embedder for RaisingEmbedder {
    async fn embed(&self, _input: &EmbedInput<'_>) -> crate::error::Result<Vector> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        if call == self.raise_at {
            self.flag.raise();
        }
        Ok(Vector::new(vec![1.0, 0.0, 0.0, 0.0]))
    }

    fn supported_input_types(&self) -> Vec<EmbedInputType> {
        vec![EmbedInputType::Text]
    }

    fn name(&self) -> &str {
        "raising"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// An engine over `title` (Text), `flat` (Flat), `hnsw` (Hnsw) and
/// `tokens` (MultiVector), the vectors of 4 dimensions, with 3 segments of
/// 20 documents each, embedding through `embedder`.
async fn engine_with(embedder: RaisingEmbedder) -> Engine {
    let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
    let schema = Schema::builder()
        .add_text_field("title", TextOption::default())
        .add_flat_field("flat", FlatOption::new(4))
        .add_hnsw_field("hnsw", HnswOption::new(4))
        .add_field(TOKENS, FieldOption::MultiVector(MultiVectorOption::new(4)))
        .build();
    let engine = Engine::builder(storage, schema)
        .embedder(Arc::new(embedder))
        .build()
        .await
        .unwrap();
    for segment in 0..3 {
        for i in 0..20 {
            let n = segment * 20 + i;
            let vector = vec![1.0, n as f32 / 100.0, 0.0, 0.0];
            let document = Document::builder()
                .add_text("title", format!("hello word{n} w{n}"))
                .add_vector("flat", vector.clone())
                .add_vector("hnsw", vector)
                .add_vector_array(
                    TOKENS,
                    vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]],
                )
                .build();
            engine
                .put_document(&format!("d{n}"), document)
                .await
                .unwrap();
        }
        engine.commit().await.unwrap();
    }
    engine
}

/// An engine over `title` (Text), with one segment of 2,501 documents: 2,500
/// hold `pa` and a term of their own, `t00000` to `t02499`, and one holds
/// `pb`. A walk over `title`'s terms moves into more dictionary blocks than
/// hold 2,048 keys, and `pa`'s list holds more than 2,048 documents.
pub(super) async fn engine_with_many_terms() -> Engine {
    let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
    let schema = Schema::builder()
        .add_text_field("title", TextOption::default())
        .build();
    let engine = Engine::new(storage, schema).await.unwrap();
    for n in 0..2_500 {
        let document = Document::builder()
            .add_text("title", format!("pa t{n:05}"))
            .build();
        engine
            .put_document(&format!("d{n}"), document)
            .await
            .unwrap();
    }
    let document = Document::builder().add_text("title", "pb").build();
    engine.put_document("pb", document).await.unwrap();
    engine.commit().await.unwrap();
    engine
}

/// [`engine_with`] with an embedder that never raises a flag.
pub(super) async fn engine() -> Engine {
    engine_with(RaisingEmbedder {
        calls: Arc::new(AtomicUsize::new(0)),
        flag: CancelFlag::new(),
        raise_at: usize::MAX,
    })
    .await
}

pub(super) fn lexical(field: &str, term: &str) -> SearchRequestBuilder {
    SearchRequestBuilder::new()
        .lexical_query(LexicalSearchQuery::Obj(Box::new(TermQuery::new(
            field, term,
        ))))
        .limit(5)
}

pub(super) fn vectors(field: &str) -> SearchRequestBuilder {
    SearchRequestBuilder::new()
        .vector_query(VectorSearchQuery::Vectors(vec![QueryVector {
            vector: Vector::new(vec![1.0, 0.0, 0.0, 0.0]),
            weight: 1.0,
            fields: Some(vec![field.to_string()]),
        }]))
        .limit(5)
}

pub(super) fn payloads(field: &str) -> VectorSearchQuery {
    VectorSearchQuery::Payloads(vec![QueryPayload::new(
        field,
        DataValue::Text("a text".to_string()),
    )])
}

/// Search with a flag raised at `site`'s first check, assert the search was
/// cancelled, and return the sites whose checks stopped it.
async fn stops(engine: &Engine, request: SearchRequest, site: Site) -> Vec<Site> {
    let flag = CancelFlag::new();
    let armed = test_hooks::arm(&flag, Some(site));
    let result = engine
        .search_with(request, &Interrupt::never().cancelled_by(&flag))
        .await;
    let stops = armed.stops();
    match result {
        Err(LaurusError::OperationCancelled(_)) => stops,
        other => panic!("{site:?}: expected a cancellation, got {other:?}"),
    }
}

/// Assert that a search tripped at `site` stops at it.
async fn assert_stops_at(engine: &Engine, request: SearchRequest, site: Site) {
    let stops = stops(engine, request, site).await;
    assert!(stops.contains(&site), "{site:?}: stopped at {stops:?}");
}

#[tokio::test]
async fn a_raised_flag_or_a_spent_limit_stops_a_search_at_its_start() {
    let engine = engine().await;
    engine
        .search_with(lexical("title", "hello").build(), &Interrupt::never())
        .await
        .unwrap();

    let flag = CancelFlag::new();
    flag.raise();
    let armed = test_hooks::arm(&flag, None);
    let err = engine
        .search_with(
            lexical("title", "hello").build(),
            &Interrupt::never().cancelled_by(&flag),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, LaurusError::OperationCancelled(_)), "{err:?}");
    assert_eq!(armed.stops(), [Site::Start]);

    let err = engine
        .search_with(
            lexical("title", "hello").build(),
            &Interrupt::after(Duration::ZERO, "the test's limit of 0 ms"),
        )
        .await
        .unwrap_err();
    assert_eq!(
        err.to_string(),
        "Deadline exceeded: the request ran past the test's limit of 0 ms"
    );
}

/// A search checks its interrupt right after each embedding it awaits: the
/// rescore query's, the DSL's, a `DslWithVectors` payload's and a vector
/// payload's.
#[tokio::test]
async fn a_search_stops_after_the_embeddings_it_awaits() {
    let engine = engine().await;
    // A rescore with query vectors, of a query that is not a DSL: its
    // preparation is the only await.
    let rescored = lexical("title", "hello")
        .rescore(
            RescoreOptions::late_interaction(TOKENS, vec![Vector::new(vec![1.0, 0.0, 0.0, 0.0])])
                .window_size(10),
        )
        .build();
    assert_stops_at(&engine, rescored, Site::Embedded).await;
    // A DSL without a vector clause: its parse is the only await.
    let dsl = SearchRequestBuilder::new()
        .query_dsl("title:hello")
        .limit(5)
        .build();
    assert_stops_at(&engine, dsl, Site::Embedded).await;
    // A vector payload: its embedding is the only await.
    let payload = SearchRequestBuilder::new()
        .vector_query(payloads("flat"))
        .limit(5)
        .build();
    assert_stops_at(&engine, payload, Site::Embedded).await;
}

/// A search that the embedder cancels does not embed again: the check after
/// the DSL's embedding stops it before the payload's, and the check after
/// the payload's before the search.
#[tokio::test]
async fn an_embedding_that_raises_the_flag_is_the_last() {
    for (dsl, raise_at) in [
        // The DSL's vector clause is embedded first, then the payload.
        ("title:hello flat:\"a vector clause\"", 1),
        // No vector clause: the payload is the only embedding.
        ("title:hello", 1),
    ] {
        let calls = Arc::new(AtomicUsize::new(0));
        let flag = CancelFlag::new();
        let engine = engine_with(RaisingEmbedder {
            calls: Arc::clone(&calls),
            flag: flag.clone(),
            raise_at,
        })
        .await;
        let armed = test_hooks::arm(&flag, None);
        let request = SearchRequestBuilder::new()
            .query_dsl(dsl)
            .vector_query(payloads("flat"))
            .limit(5)
            .build();
        let err = engine
            .search_with(request, &Interrupt::never().cancelled_by(&flag))
            .await
            .unwrap_err();
        assert!(
            matches!(err, LaurusError::OperationCancelled(_)),
            "{dsl}: {err:?}"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1, "{dsl}: embeddings");
        assert_eq!(
            armed.stops().first(),
            Some(&Site::Embedded),
            "{dsl}: stopped at {:?}",
            armed.stops()
        );
    }
}

#[tokio::test]
async fn a_search_stops_while_it_reads_a_filter() {
    let engine = engine().await;
    let request = lexical("title", "hello")
        .filter_query(Box::new(TermQuery::new("title", "w1")))
        .build();
    assert_stops_at(&engine, request, Site::Filter).await;
}

#[tokio::test]
async fn a_search_stops_while_it_walks_the_terms_of_a_wildcard() {
    let engine = engine().await;
    let request = SearchRequestBuilder::new()
        .query_dsl("title:wor*")
        .limit(5)
        .build();
    assert_stops_at(&engine, request, Site::Terms).await;
}

/// The walk over a large dictionary checks as it moves into its blocks: a
/// wildcard that starts with `*` walks all of `title`'s terms and matches
/// none.
#[tokio::test]
async fn a_search_stops_while_it_walks_the_blocks_of_a_large_dictionary() {
    let engine = engine_with_many_terms().await;
    let request = SearchRequestBuilder::new()
        .lexical_query(LexicalSearchQuery::Obj(Box::new(
            WildcardQuery::new("title", "*zz").unwrap(),
        )))
        .limit(5)
        .build();
    assert_stops_at(&engine, request, Site::TermBlocks).await;
}

/// A constant-scored wildcard reads each matching term's posting list
/// whole; the search checks before a list once those read since the last
/// check hold 2,048 documents: before `pb`'s, after `pa`'s 2,500. The search
/// counts an exact total, so it reads `pa`'s list, which a top-k search
/// without one keeps unread (Issue #2045).
#[tokio::test]
async fn a_search_stops_before_it_reads_a_terms_postings() {
    let engine = engine_with_many_terms().await;
    let request = SearchRequestBuilder::new()
        .query_dsl("title:p*")
        .limit(5)
        .track_total_hits(TrackTotalHits::Exact)
        .build();
    assert_stops_at(&engine, request, Site::Postings).await;
}

/// A top-k search without a total reads the lists of the terms with at
/// most 512 documents, which it does not keep unread (Issue #2045), and
/// checks before a list as a search of every match does: before `pf`'s,
/// after the 2,500 of `pa` to `pe`.
#[tokio::test]
async fn a_top_k_search_stops_before_it_reads_a_terms_postings() {
    let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
    let schema = Schema::builder()
        .add_text_field("title", TextOption::default())
        .build();
    let engine = Engine::new(storage, schema).await.unwrap();
    for n in 0..2_500 {
        let term = ["pa", "pb", "pc", "pd", "pe"][n / 500];
        let document = Document::builder()
            .add_text("title", format!("{term} t{n:05}"))
            .build();
        engine
            .put_document(&format!("d{n}"), document)
            .await
            .unwrap();
    }
    let document = Document::builder().add_text("title", "pf").build();
    engine.put_document("pf", document).await.unwrap();
    engine.commit().await.unwrap();
    let request = SearchRequestBuilder::new()
        .query_dsl("title:p*")
        .limit(5)
        .build();
    assert_stops_at(&engine, request, Site::Postings).await;
}

/// The lexical `timeout_ms` bounds an engine's search, plain or grouped,
/// and the error names it as the caller set it.
#[tokio::test]
async fn the_lexical_timeout_ms_bounds_a_search() {
    let engine = engine().await;
    for grouped in [false, true] {
        let mut request = lexical("title", "hello").lexical_timeout_ms(0);
        if grouped {
            request = request.group_by(GroupBy::new("_id"));
        }
        let err = engine
            .search_with(request.build(), &Interrupt::never())
            .await
            .unwrap_err();
        assert_eq!(
            err.to_string(),
            "Deadline exceeded: the request ran past the lexical timeout_ms of 0 ms",
            "grouped: {grouped}"
        );
    }
}

#[tokio::test]
async fn a_search_stops_while_it_scans_postings() {
    let engine = engine().await;
    assert_stops_at(&engine, lexical("title", "hello").build(), Site::Scan).await;
}

#[tokio::test]
async fn a_vector_search_stops_at_a_segment_a_scan_and_a_graph_walk() {
    let engine = engine().await;
    assert_stops_at(&engine, vectors("flat").build(), Site::VectorSegment).await;
    assert_stops_at(&engine, vectors("flat").build(), Site::VectorScan).await;
    assert_stops_at(&engine, vectors("hnsw").build(), Site::Hnsw).await;
    // Once a document is deleted, segments of so few are not walked (Issue
    // #2138). The tests of the HNSW index stop the walk of a larger one.
    engine.delete_documents("d5").await.unwrap();
    engine.commit().await.unwrap();
    assert_stops_at(&engine, vectors("hnsw").build(), Site::VectorScan).await;
}

#[tokio::test]
async fn a_search_stops_at_a_rescored_candidate_a_group_round_and_a_hit() {
    let engine = engine().await;
    let rescored = vectors("flat")
        .rescore(
            RescoreOptions::late_interaction(TOKENS, vec![Vector::new(vec![1.0, 0.0, 0.0, 0.0])])
                .window_size(10),
        )
        .build();
    assert_stops_at(&engine, rescored, Site::Rescore).await;
    let grouped = lexical("title", "hello")
        .group_by(GroupBy::new("_id"))
        .build();
    assert_stops_at(&engine, grouped, Site::GroupRound).await;
    assert_stops_at(&engine, lexical("title", "hello").build(), Site::Resolve).await;
    let highlighted = lexical("title", "hello")
        .highlight(vec!["title".to_string()])
        .build();
    assert_stops_at(&engine, highlighted, Site::Highlight).await;
}

#[tokio::test]
async fn a_batch_names_the_query_that_stopped() {
    let engine = engine().await;
    let requests = || {
        vec![
            lexical("title", "hello").build(),
            lexical("title", "w1").build(),
        ]
    };
    assert_eq!(
        engine
            .search_batch_with(requests(), &Interrupt::never())
            .await
            .unwrap()
            .len(),
        2
    );

    let flag = CancelFlag::new();
    flag.raise();
    let err = engine
        .search_batch_with(requests(), &Interrupt::never().cancelled_by(&flag))
        .await
        .unwrap_err();
    assert!(
        matches!(&err, LaurusError::BatchSearch { failed_index: 0, source }
            if matches!(**source, LaurusError::OperationCancelled(_))),
        "{err:?}"
    );
    let err = engine
        .search_batch_with(
            requests(),
            &Interrupt::after(Duration::ZERO, "the test's limit"),
        )
        .await
        .unwrap_err();
    assert!(
        matches!(&err, LaurusError::BatchSearch { source, .. }
            if matches!(**source, LaurusError::DeadlineExceeded(_))),
        "{err:?}"
    );
}

#[test]
fn a_suggest_stops_at_its_start_a_token_and_the_walk_over_the_terms() {
    let engine = tokio::runtime::Runtime::new().unwrap().block_on(engine());
    let request = || SuggestRequest::new("title", "wrd hellp");
    engine.suggest_with(request(), &Interrupt::never()).unwrap();

    for site in [Site::Start, Site::SuggestToken, Site::Terms] {
        let flag = CancelFlag::new();
        let armed = test_hooks::arm(&flag, Some(site));
        let err = engine
            .suggest_with(request(), &Interrupt::never().cancelled_by(&flag))
            .unwrap_err();
        assert!(
            matches!(err, LaurusError::OperationCancelled(_)),
            "{site:?}: {err:?}"
        );
        assert!(
            armed.stops().contains(&site),
            "{site:?}: stopped at {:?}",
            armed.stops()
        );
    }
    let err = engine
        .suggest_with(
            request(),
            &Interrupt::after(Duration::ZERO, "the test's limit"),
        )
        .unwrap_err();
    assert!(matches!(err, LaurusError::DeadlineExceeded(_)), "{err:?}");
}

/// Issue #2004: a phrase suggestion stops at its start, at each word, and
/// in the checker's walk over the terms. The search's own check, every
/// 4096 steps, is tested by `the_search_can_be_stopped` in
/// `spelling::phrase`, since a search this small ends before it.
#[test]
fn a_phrase_suggestion_stops_at_its_start_a_word_and_the_walk_over_the_terms() {
    let engine = tokio::runtime::Runtime::new().unwrap().block_on(engine());
    let request = || super::phrase_suggest::PhraseSuggestRequest::new("title", "wrd hellp");
    engine
        .suggest_phrase_with(request(), &Interrupt::never())
        .unwrap();

    for site in [Site::Start, Site::SuggestToken, Site::Terms] {
        let flag = CancelFlag::new();
        let armed = test_hooks::arm(&flag, Some(site));
        let err = engine
            .suggest_phrase_with(request(), &Interrupt::never().cancelled_by(&flag))
            .unwrap_err();
        assert!(
            matches!(err, LaurusError::OperationCancelled(_)),
            "{site:?}: {err:?}"
        );
        assert!(
            armed.stops().contains(&site),
            "{site:?}: stopped at {:?}",
            armed.stops()
        );
    }
    let err = engine
        .suggest_phrase_with(
            request(),
            &Interrupt::after(Duration::ZERO, "the test's limit"),
        )
        .unwrap_err();
    assert!(matches!(err, LaurusError::DeadlineExceeded(_)), "{err:?}");
}

/// Each job of a vector search reads the search's own interrupt: the jobs
/// that probe the segments, and, with four query vectors, the jobs that
/// search each one. The search runs from a thread that is not one of
/// rayon's, so every job runs on a worker, where no interrupt is set but
/// the one the job sets.
#[tokio::test]
async fn the_jobs_of_a_vector_search_read_its_interrupt() {
    let engine = engine().await;
    for queries in [1, 4] {
        let request = || VectorSearchRequest {
            query: crate::vector::search::searcher::VectorSearchQuery::Vectors(
                (0..queries)
                    .map(|i| QueryVector {
                        vector: Vector::new(vec![1.0, i as f32 / 10.0, 0.0, 0.0]),
                        weight: 1.0,
                        fields: Some(vec!["flat".to_string()]),
                    })
                    .collect(),
            ),
            params: VectorSearchParams {
                limit: 5,
                ..Default::default()
            },
        };
        assert!(!engine.vector.search(request()).unwrap().hits.is_empty());

        let flag = CancelFlag::new();
        flag.raise();
        let armed = test_hooks::arm(&flag, None);
        let err = {
            let _entered = Interrupt::never().cancelled_by(&flag).enter();
            engine.vector.search(request()).unwrap_err()
        };
        assert!(
            matches!(err, LaurusError::OperationCancelled(_)),
            "{queries} queries: {err:?}"
        );
        assert!(
            armed.stops().contains(&Site::VectorSegment),
            "{queries} queries: stopped at {:?}",
            armed.stops()
        );
    }
}
