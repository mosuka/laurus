//! Search gRPC service.
//!
//! Provides unary and server-streaming RPCs for executing lexical, vector,
//! and hybrid search queries against the index. The unified query DSL
//! (including vector clauses like `field:"text"`) is handled by the engine
//! internally — no query-syntax branching is needed in the service layer.
//! `Suggest` suggests spelling corrections for a text from a field's terms
//! (Issue #1945), and `SuggestPhrase` corrections of the whole text from a
//! field of shingles (Issue #2004).
//!
//! Each call runs under a time limit and stops when its client goes away
//! (Issue #1965; see
//! [`ServerConfig::search_timeout_ms`](crate::config::ServerConfig::search_timeout_ms)).

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::RwLock;
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status};

use laurus::{Engine, TrackTotalHits};

use crate::convert::{
    error, phrase_suggest as phrase_suggest_convert, search as search_convert,
    suggest as suggest_convert,
};
use crate::proto::laurus::v1::{
    SearchBatchRequest, SearchBatchResponse, SearchRequest, SearchResponse, SearchResult,
    SuggestPhraseRequest, SuggestPhraseResponse, SuggestRequest, SuggestResponse,
    search_service_server::SearchService as SearchServiceTrait,
};
use crate::service::call_limit::{self, CallLimit, opened};

/// gRPC SearchService implementation.
#[derive(Clone)]
pub struct SearchService {
    /// Shared, mutable reference to the current search engine instance.
    /// `None` when no index has been created yet.
    pub engine: Arc<RwLock<Option<Engine>>>,
    /// Largest `offset + limit` a search may request (Issue #1367; see
    /// [`ServerConfig::max_result_window`](crate::config::ServerConfig::max_result_window)).
    pub max_result_window: NonZeroUsize,
    /// The time limit of one call (Issue #1965; see
    /// [`ServerConfig::search_timeout_ms`](crate::config::ServerConfig::search_timeout_ms)),
    /// `None` for none.
    pub search_timeout: Option<Duration>,
}

impl SearchService {
    /// Convert a proto request and reject it when `offset + limit` exceeds
    /// [`Self::max_result_window`] (Issue #1367). The check runs on the
    /// converted request, so an unset `limit` counts as the engine default.
    #[allow(clippy::result_large_err)]
    fn convert(&self, proto: &SearchRequest) -> Result<laurus::SearchRequest, Status> {
        let request = search_convert::from_proto(proto)?;
        let window = request.offset.saturating_add(request.limit);
        let max = self.max_result_window.get();
        if window > max {
            return Err(Status::invalid_argument(format!(
                "offset + limit ({window}) exceeds the max result window ({max}); page with a \
                 smaller offset, or raise server.max_result_window (--max-result-window)"
            )));
        }
        Ok(request)
    }
}

#[tonic::async_trait]
impl SearchServiceTrait for SearchService {
    /// Executes a search query and returns all results in a single response.
    async fn search(
        &self,
        request: Request<SearchRequest>,
    ) -> Result<Response<SearchResponse>, Status> {
        let limit = CallLimit::from_now(self.search_timeout);
        let req = request.into_inner();
        let search_request = self.convert(&req)?;

        let response = call_limit::run(&self.engine, limit, |guard, interrupt| async move {
            opened(&guard)?
                .search_with(search_request, &interrupt)
                .await
                .map_err(error::to_status)
        })
        .await?;

        Ok(Response::new(search_convert::response_to_proto(&response)))
    }

    type SearchStreamStream = ReceiverStream<Result<SearchResult, Status>>;

    /// Executes a search query and streams results back one at a time.
    ///
    /// The stream carries only results, so a request that asks for a total
    /// hit count (Issue #1472), a spell correction (Issue #1960) or partial
    /// results (Issue #1980) is rejected with `INVALID_ARGUMENT` before the
    /// search runs, instead of computing and dropping them, or of streaming
    /// a partial result without its mark.
    async fn search_stream(
        &self,
        request: Request<SearchRequest>,
    ) -> Result<Response<Self::SearchStreamStream>, Status> {
        let limit = CallLimit::from_now(self.search_timeout);
        let req = request.into_inner();
        let search_request = self.convert(&req)?;
        if !matches!(search_request.track_total_hits, TrackTotalHits::Disabled) {
            return Err(Status::invalid_argument(
                "a streamed search returns no total hit count; send track_total_hits to a \
                 search that is not streamed",
            ));
        }
        // Nor what a spell correction found (Issue #1960).
        if search_request.spell_correction.is_some() {
            return Err(Status::invalid_argument(
                "a streamed search returns no spell correction; send spell_correction to a \
                 search that is not streamed",
            ));
        }
        // Nor the mark of a partial result (Issue #1980).
        if search_request.allow_partial_results {
            return Err(Status::invalid_argument(
                "a streamed search cannot mark a partial result; send allow_partial_results \
                 to a search that is not streamed",
            ));
        }

        let results = call_limit::run(&self.engine, limit, |guard, interrupt| async move {
            opened(&guard)?
                .search_with(search_request, &interrupt)
                .await
                .map_err(error::to_status)
        })
        .await?
        .results;

        let (tx, rx) = tokio::sync::mpsc::channel(64);
        tokio::spawn(async move {
            for result in &results {
                let proto = search_convert::result_to_proto(result);
                if tx.send(Ok(proto)).await.is_err() {
                    break;
                }
            }
        });

        Ok(Response::new(ReceiverStream::new(rx)))
    }

    /// Executes multiple independent search queries in a single round trip.
    ///
    /// The `SearchRequest`s in `queries` run through
    /// [`laurus::Engine::search_batch_with`], under one time limit for the
    /// whole batch (Issue #1965). Returns one
    /// `SearchResponse` per input query, in the same order. Empty input
    /// short-circuits to an empty `results` list without invoking the
    /// engine.
    ///
    /// Issue [#716](https://github.com/mosuka/laurus/issues/716)
    /// Phase 3a of [#648](https://github.com/mosuka/laurus/issues/648).
    async fn search_batch(
        &self,
        request: Request<SearchBatchRequest>,
    ) -> Result<Response<SearchBatchResponse>, Status> {
        let limit = CallLimit::from_now(self.search_timeout);
        let req = request.into_inner();

        if req.queries.is_empty() {
            return Ok(Response::new(SearchBatchResponse {
                results: Vec::new(),
            }));
        }

        let search_requests: Vec<laurus::SearchRequest> = req
            .queries
            .iter()
            .enumerate()
            .map(|(i, query)| {
                self.convert(query).map_err(|status| {
                    Status::new(status.code(), format!("queries[{i}]: {}", status.message()))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;

        // Issue #1553: an engine error names its query as `queries[i]`, as a
        // conversion error above does. One time limit for the whole batch
        // (Issue #1965).
        let batch_results = call_limit::run(&self.engine, limit, |guard, interrupt| async move {
            opened(&guard)?
                .search_batch_with(search_requests, &interrupt)
                .await
                .map_err(error::batch_search_to_status)
        })
        .await?;

        // Each response carries its own request's total (Issue #1472).
        let results: Vec<SearchResponse> = batch_results
            .iter()
            .map(search_convert::response_to_proto)
            .collect();

        Ok(Response::new(SearchBatchResponse { results }))
    }

    /// Suggests spelling corrections for each word of a text from the
    /// terms of an indexed Text field (Issue #1945).
    ///
    /// [`laurus::Engine::suggest_with`] is synchronous, and its work grows
    /// with the number of tokens, since each token walks the field's terms.
    /// It runs on a blocking thread, holding the read lock on the engine as
    /// a search does, so that a long text does not hold up an async worker
    /// and the requests queued on it, and under the call's time limit
    /// (Issue #1965).
    async fn suggest(
        &self,
        request: Request<SuggestRequest>,
    ) -> Result<Response<SuggestResponse>, Status> {
        let limit = CallLimit::from_now(self.search_timeout);
        let suggest_request = suggest_convert::from_proto(&request.into_inner())?;

        let response = call_limit::run_blocking(&self.engine, limit, |guard, interrupt| {
            opened(&guard)?
                .suggest_with(suggest_request, &interrupt)
                .map_err(error::to_status)
        })
        .await?;

        Ok(Response::new(suggest_convert::response_to_proto(&response)))
    }

    /// Suggests corrections of a whole text from a field of shingles, as
    /// Elasticsearch's phrase suggester does (Issue #2004).
    ///
    /// [`laurus::Engine::suggest_phrase_with`] is synchronous, and its work
    /// grows with the number of words and their candidates. It runs on a
    /// blocking thread under the call's time limit, as `suggest` does.
    async fn suggest_phrase(
        &self,
        request: Request<SuggestPhraseRequest>,
    ) -> Result<Response<SuggestPhraseResponse>, Status> {
        let limit = CallLimit::from_now(self.search_timeout);
        let phrase_request = phrase_suggest_convert::from_proto(&request.into_inner())?;

        let response = call_limit::run_blocking(&self.engine, limit, |guard, interrupt| {
            opened(&guard)?
                .suggest_phrase_with(phrase_request, &interrupt)
                .map_err(error::to_status)
        })
        .await?;

        Ok(Response::new(phrase_suggest_convert::response_to_proto(
            &response,
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proto::laurus::v1;
    use laurus::storage::memory::MemoryStorage;
    use laurus::{Schema, Storage, TextOption};

    async fn service_with_title_field() -> SearchService {
        service_with_window(crate::config::DEFAULT_MAX_RESULT_WINDOW.get()).await
    }

    async fn service_with_window(max_result_window: usize) -> SearchService {
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let schema = Schema::builder()
            .add_text_field("title", TextOption::default())
            .build();
        let engine = Engine::builder(storage, schema).build().await.unwrap();
        SearchService {
            engine: Arc::new(RwLock::new(Some(engine))),
            max_result_window: NonZeroUsize::new(max_result_window).unwrap(),
            search_timeout: None,
        }
    }

    fn page(offset: u32, limit: u32) -> SearchRequest {
        SearchRequest {
            query: "title:rust".to_string(),
            offset,
            limit,
            ..Default::default()
        }
    }

    fn assert_over_window(status: &Status) {
        assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
        assert!(
            status.message().contains("max result window"),
            "unexpected message: {}",
            status.message()
        );
    }

    /// Issue #1367: `offset + limit` up to the window is served; one more is
    /// rejected. An unset `limit` counts as the engine default of 10.
    #[tokio::test]
    async fn search_rejects_offset_plus_limit_above_the_window() {
        let service = service_with_window(20).await;

        service.search(Request::new(page(10, 10))).await.unwrap();
        assert_over_window(
            &service
                .search(Request::new(page(11, 10)))
                .await
                .unwrap_err(),
        );

        service.search(Request::new(page(10, 0))).await.unwrap();
        assert_over_window(&service.search(Request::new(page(11, 0))).await.unwrap_err());
    }

    #[tokio::test]
    async fn search_stream_rejects_offset_plus_limit_above_the_window() {
        let service = service_with_window(20).await;

        assert!(
            service
                .search_stream(Request::new(page(10, 10)))
                .await
                .is_ok()
        );
        let Err(status) = service.search_stream(Request::new(page(11, 10))).await else {
            panic!("expected INVALID_ARGUMENT");
        };
        assert_over_window(&status);
    }

    #[tokio::test]
    async fn search_batch_names_the_query_above_the_window() {
        let service = service_with_window(20).await;

        let status = service
            .search_batch(Request::new(SearchBatchRequest {
                queries: vec![page(0, 10), page(11, 10)],
            }))
            .await
            .unwrap_err();
        assert_over_window(&status);
        assert!(
            status.message().starts_with("queries[1]: "),
            "unexpected message: {}",
            status.message()
        );
    }

    /// Issue #1253: a DSL query that names an undeclared field is the
    /// caller's mistake, not a server failure.
    #[tokio::test]
    async fn unknown_field_query_is_invalid_argument() {
        let service = service_with_title_field().await;

        let status = service
            .search(Request::new(SearchRequest {
                query: "nope:rust".to_string(),
                limit: 10,
                ..Default::default()
            }))
            .await
            .unwrap_err();
        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert!(
            status.message().contains("unknown field"),
            "unexpected message: {}",
            status.message()
        );
    }

    /// Issue #1553: an error the engine returns for one query of a batch
    /// names it, as a conversion error does, and keeps its own code.
    #[tokio::test]
    async fn search_batch_names_the_query_of_an_engine_error() {
        let service = service_with_title_field().await;
        let unknown_field = SearchRequest {
            query: "nope:rust".to_string(),
            limit: 10,
            ..Default::default()
        };

        let status = service
            .search_batch(Request::new(SearchBatchRequest {
                queries: vec![page(0, 10), unknown_field],
            }))
            .await
            .unwrap_err();
        assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
        assert!(
            status
                .message()
                .starts_with("queries[1]: Invalid argument: query references unknown field"),
            "unexpected message: {}",
            status.message()
        );
    }

    /// A service over five committed documents whose `title` is "rust".
    async fn service_with_five_matches() -> SearchService {
        let service = service_with_title_field().await;
        {
            let guard = service.engine.read().await;
            let engine = guard.as_ref().unwrap();
            for i in 0..5 {
                engine
                    .put_document(
                        &format!("doc{i}"),
                        laurus::Document::builder()
                            .add_text("title", "rust")
                            .build(),
                    )
                    .await
                    .unwrap();
            }
            engine.commit().await.unwrap();
        }
        service
    }

    /// A page of two of the five matches, counted as `mode` asks.
    fn counted(mode: Option<v1::track_total_hits::Mode>) -> SearchRequest {
        SearchRequest {
            track_total_hits: Some(v1::TrackTotalHits { mode }),
            ..page(0, 2)
        }
    }

    fn total(value: u64, relation: v1::TotalHitsRelation) -> Option<v1::TotalHits> {
        Some(v1::TotalHits {
            value,
            relation: relation as i32,
        })
    }

    /// Issue #1472: `Search` returns the total a request asks for, exact
    /// below the threshold and a lower bound of it from it on, and none
    /// for a request that asks for none. `up_to: 0` is INVALID_ARGUMENT.
    #[tokio::test]
    async fn search_returns_the_total_asked_for() {
        use v1::TotalHitsRelation::{AtLeast, Exact};
        use v1::track_total_hits::Mode;

        let service = service_with_five_matches().await;
        let search = |request: SearchRequest| {
            let service = service.clone();
            async move { service.search(Request::new(request)).await }
        };

        for (request, expected) in [
            (counted(Some(Mode::UpTo(1000))), total(5, Exact)),
            (counted(Some(Mode::UpTo(3))), total(3, AtLeast)),
            (counted(Some(Mode::Exact(true))), total(5, Exact)),
            (counted(Some(Mode::Exact(false))), None),
            (counted(None), None),
            (page(0, 2), None),
        ] {
            let label = format!("{:?}", request.track_total_hits);
            let response = search(request).await.unwrap().into_inner();
            assert_eq!(response.results.len(), 2, "{label}");
            assert_eq!(response.total_hits, expected, "{label}");
        }

        let status = search(counted(Some(Mode::UpTo(0)))).await.unwrap_err();
        assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
        assert!(
            status.message().contains("track_total_hits"),
            "unexpected message: {}",
            status.message()
        );
    }

    /// Issue #1472: each response of a batch carries its own request's
    /// total.
    #[tokio::test]
    async fn search_batch_returns_each_requests_total() {
        use v1::TotalHitsRelation::{AtLeast, Exact};
        use v1::track_total_hits::Mode;

        let service = service_with_five_matches().await;
        let responses = service
            .search_batch(Request::new(SearchBatchRequest {
                queries: vec![
                    counted(Some(Mode::UpTo(1000))),
                    page(0, 2),
                    counted(Some(Mode::UpTo(3))),
                ],
            }))
            .await
            .unwrap()
            .into_inner()
            .results;
        let totals: Vec<_> = responses.into_iter().map(|r| r.total_hits).collect();
        assert_eq!(totals, [total(5, Exact), None, total(3, AtLeast)]);
    }

    /// Issue #1472: the stream has no message for a total, so a request
    /// that asks for one is rejected before the search runs; one that asks
    /// for none is streamed.
    #[tokio::test]
    async fn search_stream_rejects_a_request_for_a_total() {
        use v1::track_total_hits::Mode;

        let service = service_with_five_matches().await;
        for mode in [Mode::UpTo(10), Mode::Exact(true)] {
            let Err(status) = service
                .search_stream(Request::new(counted(Some(mode))))
                .await
            else {
                panic!("{mode:?} was streamed");
            };
            assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
            assert!(
                status.message().contains("no total hit count"),
                "unexpected message: {}",
                status.message()
            );
        }
        for request in [counted(Some(Mode::Exact(false))), counted(None), page(0, 2)] {
            assert!(
                service.search_stream(Request::new(request)).await.is_ok(),
                "a request for no total was rejected"
            );
        }
    }

    /// `query`, asking for a spell correction with the defaults (Issue
    /// #1960).
    fn corrected(query: &str) -> SearchRequest {
        SearchRequest {
            query: query.to_string(),
            limit: 10,
            spell_correction: Some(v1::SpellCorrectionParams::default()),
            ..Default::default()
        }
    }

    /// Issue #1960: the stream has no message for a spell correction
    /// either, so a request that asks for one is rejected before the search
    /// runs.
    #[tokio::test]
    async fn search_stream_rejects_a_request_for_a_spell_correction() {
        let service = service_with_five_matches().await;
        let Err(status) = service
            .search_stream(Request::new(corrected("title:rsut")))
            .await
        else {
            panic!("a spell correction was streamed");
        };
        assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
        assert!(
            status.message().contains("no spell correction"),
            "unexpected message: {}",
            status.message()
        );
    }

    /// Issue #1960: each query of a batch is corrected as it asks, and one
    /// that does not ask gets no correction.
    #[tokio::test]
    async fn search_batch_corrects_each_query_that_asks() {
        let service = service_with_five_matches().await;
        let responses = service
            .search_batch(Request::new(SearchBatchRequest {
                queries: vec![corrected("title:rsut"), page(0, 2), corrected("title:rust")],
            }))
            .await
            .unwrap()
            .into_inner()
            .results;
        let collations: Vec<_> = responses
            .iter()
            .map(|r| {
                r.spell_correction.as_ref().map(|c| {
                    c.collations
                        .iter()
                        .map(|collation| collation.query.clone())
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        assert_eq!(
            collations,
            [Some(vec!["title:rust".to_string()]), None, Some(Vec::new())]
        );
    }
}
