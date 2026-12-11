//! Partial results of a search cut at its time limit (Issue #1980), through
//! the server: a request that sets `allow_partial_results` gets what the
//! search collected, marked `partial` with the reason, over gRPC and over
//! the HTTP gateway, in `Search` and in each search of `SearchBatch`, as a
//! search that allows partial results stops at 90% of the server's time
//! limit; and a streamed search refuses it.
//!
//! The gateway forwards each call to the gRPC service, so the HTTP requests
//! go through both, over a gRPC connection on an ephemeral port. The test of
//! the limit runs on the real clock, once for all its calls, sent at once:
//! the server's limit is 8 s, and the embedding of a hybrid query takes
//! 7.25 s. That is past the 7.2 s at which a search that allows partial
//! results stops, whatever the load, as the limit starts before the
//! embedding; and it leaves the calls 750 ms to answer before the call's
//! own limit, which a search that does not allow partial results runs to.

use std::any::Any;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{Value, json};
use tokio::sync::RwLock;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::Code;
use tonic::transport::{Channel, Endpoint, Server};
use tower::ServiceExt;

use laurus::storage::memory::MemoryStorage;
use laurus::vector::core::vector::Vector;
use laurus::{
    Document, EmbedInput, EmbedInputType, Embedder, Engine, FlatOption, Schema, Storage, TextOption,
};
use laurus_server::config::DEFAULT_MAX_RESULT_WINDOW;
use laurus_server::gateway::{self, GatewayState};
use laurus_server::proto::laurus::v1::search_service_client::SearchServiceClient;
use laurus_server::proto::laurus::v1::search_service_server::SearchServiceServer;
use laurus_server::proto::laurus::v1::{
    SearchBatchRequest, SearchRequest, TotalHitsRelation, TrackTotalHits, track_total_hits,
};
use laurus_server::service::search::SearchService;

/// An embedder that answers `[1, 0, 0, 0]` after `delay`.
#[derive(Debug)]
struct SlowEmbedder(Duration);

#[async_trait]
impl Embedder for SlowEmbedder {
    async fn embed(&self, _input: &EmbedInput<'_>) -> laurus::Result<Vector> {
        tokio::time::sleep(self.0).await;
        Ok(Vector::new(vec![1.0, 0.0, 0.0, 0.0]))
    }

    fn supported_input_types(&self) -> Vec<EmbedInputType> {
        vec![EmbedInputType::Text]
    }

    fn name(&self) -> &str {
        "slow"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// A server over an index of `title` (Text) and `flat` (Flat, 4
/// dimensions) with two documents that hold `hello`.
struct TestServer {
    /// A gRPC channel to the search service.
    channel: Channel,
    /// The gateway in front of it.
    router: Router,
}

/// Serve the search service with `search_timeout` on an ephemeral port,
/// embedding with a [`SlowEmbedder`] of `delay`.
async fn serve(search_timeout: Option<Duration>, delay: Duration) -> TestServer {
    let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
    let schema = Schema::builder()
        .add_text_field("title", TextOption::default())
        .add_flat_field("flat", FlatOption::new(4))
        .build();
    let engine = Engine::builder(storage, schema)
        .embedder(Arc::new(SlowEmbedder(delay)) as Arc<dyn Embedder>)
        .build()
        .await
        .unwrap();
    for (id, title) in [("1", "hello world"), ("2", "hello there")] {
        let document = Document::builder()
            .add_text("title", title)
            .add_vector("flat", vec![1.0, 0.0, 0.0, 0.0])
            .build();
        engine.put_document(id, document).await.unwrap();
    }
    engine.commit().await.unwrap();
    let engine = Arc::new(RwLock::new(Some(engine)));

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let search = SearchService {
        engine,
        max_result_window: DEFAULT_MAX_RESULT_WINDOW,
        search_timeout,
    };
    tokio::spawn(
        Server::builder()
            .add_service(SearchServiceServer::new(search))
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );
    let channel = Endpoint::from_shared(format!("http://{addr}"))
        .unwrap()
        .connect_lazy();
    TestServer {
        router: gateway::create_router(GatewayState::new(channel.clone())),
        channel,
    }
}

/// The server's limit, and the time the embedding of a query takes.
const LIMIT: Duration = Duration::from_millis(8_000);
const EMBEDDING: Duration = Duration::from_millis(7_250);

/// The reason of a search cut at 90% of [`LIMIT`] after its embedding.
const REASON: &str =
    "the request ran past 90% of the server's time limit of 8000 ms while embedding the query";

/// The query of a hybrid search, which embeds, or of a lexical one.
fn query(hybrid: bool) -> &'static str {
    if hybrid {
        "title:hello flat:\"a search\""
    } else {
        "title:hello"
    }
}

/// A search for [`query`], counting every match.
fn search_request(hybrid: bool, allow_partial_results: bool) -> SearchRequest {
    SearchRequest {
        query: query(hybrid).to_string(),
        limit: 5,
        track_total_hits: Some(TrackTotalHits {
            mode: Some(track_total_hits::Mode::Exact(true)),
        }),
        allow_partial_results,
        ..Default::default()
    }
}

/// The HTTP body of [`search_request`].
fn search_body(hybrid: bool, allow_partial_results: bool) -> Value {
    json!({
        "query": query(hybrid),
        "limit": 5,
        "track_total_hits": true,
        "allow_partial_results": allow_partial_results,
    })
}

/// Send `body` to `uri` through the gateway; return the status and the
/// JSON body, or the body as a string when it is not JSON.
async fn send(router: &Router, uri: &str, body: Value) -> (StatusCode, Value) {
    let request = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let response = router.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let body = serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&bytes).into_owned()));
    (status, body)
}

/// A search that allows partial results stops at 90% of the server's limit
/// and answers what it has, marked partial with the reason and a total that
/// is a lower bound, over gRPC and HTTP. One that does not runs on to the
/// full limit, finds both documents, and is not marked: its HTTP body has no
/// `"partial"` key. In a batch, each search reads its own
/// `allow_partial_results` and carries its own mark: the hybrid one that
/// allows partial results is cut, and the lexical one that does not runs
/// after it, complete.
#[tokio::test(flavor = "multi_thread")]
async fn a_partial_search_stops_at_90_percent_of_the_server_limit() {
    let server = serve(Some(LIMIT), EMBEDDING).await;
    let client = SearchServiceClient::new(server.channel.clone());
    let (mut partial, mut complete, mut batch) = (client.clone(), client.clone(), client);
    let batch_body = json!({"queries": [search_body(true, true), search_body(false, false)]});
    let (partial, complete, partial_http, complete_http, batch, batch_http) = tokio::join!(
        partial.search(search_request(true, true)),
        complete.search(search_request(true, false)),
        send(&server.router, "/v1/search", search_body(true, true)),
        send(&server.router, "/v1/search", search_body(true, false)),
        batch.search_batch(SearchBatchRequest {
            queries: vec![search_request(true, true), search_request(false, false)],
        }),
        send(&server.router, "/v1/search/batch", batch_body),
    );

    let partial = partial.unwrap().into_inner();
    assert!(partial.partial);
    assert!(partial.results.is_empty(), "{partial:?}");
    assert_eq!(partial.partial_reason.as_deref(), Some(REASON));
    assert_eq!(
        partial
            .total_hits
            .map(|total| (total.value, total.relation)),
        Some((0, TotalHitsRelation::AtLeast as i32))
    );
    let complete = complete.unwrap().into_inner();
    assert!(!complete.partial);
    assert_eq!(complete.partial_reason, None);
    assert_eq!(complete.results.len(), 2);

    let (status, body) = partial_http;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["partial"], json!(true), "{body}");
    assert_eq!(body["partial_reason"], json!(REASON), "{body}");
    assert_eq!(
        body["total_hits"],
        json!({"value": 0, "relation": "gte"}),
        "{body}"
    );
    let (status, body) = complete_http;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body.get("partial"), None, "{body}");
    assert_eq!(body.get("partial_reason"), None, "{body}");
    assert_eq!(body["results"].as_array().map(Vec::len), Some(2), "{body}");

    let batch = batch.unwrap().into_inner();
    let marks: Vec<(bool, Option<&str>, usize)> = batch
        .results
        .iter()
        .map(|result| {
            (
                result.partial,
                result.partial_reason.as_deref(),
                result.results.len(),
            )
        })
        .collect();
    assert_eq!(marks, [(true, Some(REASON), 0), (false, None, 2)]);
    let (status, body) = batch_http;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["results"][0]["partial"], json!(true), "{body}");
    assert_eq!(
        body["results"][0]["partial_reason"],
        json!(REASON),
        "{body}"
    );
    assert_eq!(body["results"][1].get("partial"), None, "{body}");
}

/// A streamed search has no place for the mark, so it refuses a request
/// that allows partial results: `INVALID_ARGUMENT` over gRPC, 400 over SSE.
#[tokio::test(flavor = "multi_thread")]
async fn a_streamed_search_refuses_partial_results() {
    let server = serve(Some(LIMIT), Duration::ZERO).await;
    let mut client = SearchServiceClient::new(server.channel.clone());

    let request = SearchRequest {
        track_total_hits: None,
        ..search_request(false, true)
    };
    let message = "a streamed search cannot mark a partial result; send allow_partial_results \
                   to a search that is not streamed";
    let status = client.search_stream(request).await.unwrap_err();
    assert_eq!(status.code(), Code::InvalidArgument, "{status:?}");
    assert_eq!(status.message(), message);

    let body = json!({"query": "title:hello", "allow_partial_results": true});
    let (status, body) = send(&server.router, "/v1/search/stream", body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body, json!({"error": {"code": 400, "message": message}}));
}
