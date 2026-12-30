//! The limits on one search or suggest request (Issue #1965) through the
//! server: an index created by `CreateIndex` takes the service's
//! [`laurus::QueryLimits`], and a request past one gets `INVALID_ARGUMENT`
//! over gRPC and a 400 over HTTP, naming the limit.
//!
//! The gateway forwards each call to the gRPC services, so the HTTP requests
//! go through both, over a gRPC connection on an ephemeral port.

use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{Value, json};
use tokio::sync::RwLock;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::transport::{Channel, Endpoint, Server};
use tower::ServiceExt;

use laurus::QueryLimits;
use laurus_server::config::DEFAULT_MAX_RESULT_WINDOW;
use laurus_server::config::EngineOptions;
use laurus_server::gateway::{self, GatewayState};
use laurus_server::proto::laurus::v1::document_service_server::DocumentServiceServer;
use laurus_server::proto::laurus::v1::index_service_server::IndexServiceServer;
use laurus_server::proto::laurus::v1::search_service_client::SearchServiceClient;
use laurus_server::proto::laurus::v1::search_service_server::SearchServiceServer;
use laurus_server::proto::laurus::v1::{SearchRequest, SuggestPhraseRequest, SuggestRequest};
use laurus_server::service::document::DocumentService;
use laurus_server::service::index::IndexService;
use laurus_server::service::search::SearchService;

/// Limits low enough to reach with a short request: 3 clauses and 2 suggest
/// tokens.
fn limits() -> QueryLimits {
    QueryLimits {
        max_clause_count: NonZeroUsize::new(3).unwrap(),
        max_suggest_tokens: NonZeroUsize::new(2).unwrap(),
        ..QueryLimits::default()
    }
}

/// Serve the index, document and search services over `data_dir`, with no
/// index yet and [`limits`] for the indexes created, on an ephemeral port.
/// Return the gateway router in front of them and a gRPC channel to them.
async fn serve(data_dir: PathBuf) -> (Router, Channel) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let engine = Arc::new(RwLock::new(None));
    let index = IndexService {
        engine: engine.clone(),
        data_dir,
        engine_options: EngineOptions {
            query_limits: limits(),
            ..EngineOptions::default()
        },
    };
    let documents = DocumentService {
        engine: engine.clone(),
    };
    let search = SearchService {
        engine,
        max_result_window: DEFAULT_MAX_RESULT_WINDOW,
        search_timeout: None,
    };
    tokio::spawn(
        Server::builder()
            .add_service(IndexServiceServer::new(index))
            .add_service(DocumentServiceServer::new(documents))
            .add_service(SearchServiceServer::new(search))
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );
    let channel = Endpoint::from_shared(format!("http://{addr}"))
        .unwrap()
        .connect_lazy();
    (
        gateway::create_router(GatewayState::new(channel.clone())),
        channel,
    )
}

/// Send `body` as JSON to `uri` and return the status and the body: its
/// JSON, or its text when it is not JSON.
async fn send(router: &Router, method: &str, uri: &str, body: Value) -> (StatusCode, Value) {
    let request = Request::builder()
        .method(method)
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

/// A server whose index over a `body` text field was created through
/// `CreateIndex`, with one document committed.
async fn server_with_index() -> (tempfile::TempDir, Router, Channel) {
    let dir = tempfile::tempdir().unwrap();
    let (router, channel) = serve(dir.path().join("idx")).await;
    for (method, uri, body) in [
        (
            "POST",
            "/v1/index",
            json!({"schema": {"fields": {"body": {"text": {"stored": true}}}}}),
        ),
        (
            "POST",
            "/v1/documents:bulk",
            json!({"documents": [{"id": "1", "fields": {"body": "alpha beta gamma"}}]}),
        ),
        ("POST", "/v1/commit", json!({})),
    ] {
        let (status, body) = send(&router, method, uri, body).await;
        assert_eq!(status, StatusCode::OK, "{method} {uri}: {body}");
    }
    (dir, router, channel)
}

#[tokio::test]
async fn a_search_past_max_clause_count_is_a_400_and_invalid_argument() {
    let (_dir, router, channel) = server_with_index().await;
    let three = "body:alpha body:beta body:gamma";
    let four = "body:alpha body:beta body:gamma body:delta";

    let (status, body) = send(&router, "POST", "/v1/search", json!({"query": three})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = send(&router, "POST", "/v1/search", json!({"query": four})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body.to_string().contains("max_clause_count (3)"), "{body}");

    let mut client = SearchServiceClient::new(channel);
    let request = |query: &str| SearchRequest {
        query: query.to_string(),
        limit: 10,
        ..Default::default()
    };
    client.search(request(three)).await.unwrap();
    let status = client.search(request(four)).await.unwrap_err();
    assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
    assert!(
        status.message().contains("max_clause_count (3)"),
        "{status:?}"
    );
}

#[tokio::test]
async fn a_suggest_past_max_suggest_tokens_is_a_400_and_invalid_argument() {
    let (_dir, router, channel) = server_with_index().await;
    let suggest = |text: &str| json!({"field": "body", "text": text});

    let (status, body) = send(&router, "POST", "/v1/suggest", suggest("alpah betta")).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = send(&router, "POST", "/v1/suggest", suggest("alpah betta gamam")).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body.to_string().contains("max_suggest_tokens (2)"),
        "{body}"
    );

    let mut client = SearchServiceClient::new(channel);
    let status = client
        .suggest(SuggestRequest {
            field: "body".to_string(),
            text: "alpah betta gamam".to_string(),
            ..Default::default()
        })
        .await
        .unwrap_err();
    assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
    assert!(
        status.message().contains("max_suggest_tokens (2)"),
        "{status:?}"
    );
}

/// Issue #2004: a phrase suggestion's words count against
/// `max_suggest_tokens` too, before its `token_limit`.
#[tokio::test]
async fn a_phrase_suggestion_past_max_suggest_tokens_is_a_400_and_invalid_argument() {
    let (_dir, router, channel) = server_with_index().await;
    let suggest = |text: &str| json!({"field": "body", "text": text, "token_limit": 1000});

    let (status, body) = send(
        &router,
        "POST",
        "/v1/suggest_phrase",
        suggest("alpah betta"),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = send(
        &router,
        "POST",
        "/v1/suggest_phrase",
        suggest("alpah betta gamam"),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body.to_string().contains("max_suggest_tokens (2)"),
        "{body}"
    );

    let mut client = SearchServiceClient::new(channel);
    let status = client
        .suggest_phrase(SuggestPhraseRequest {
            field: "body".to_string(),
            text: "alpah betta gamam".to_string(),
            ..Default::default()
        })
        .await
        .unwrap_err();
    assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
    assert!(
        status.message().contains("max_suggest_tokens (2)"),
        "{status:?}"
    );
}

/// A query string nested past `max_nested_depth` (30 by default), and a
/// fuzzy term of more than 2 edits, are a 400 naming the limit; within
/// them, the search runs.
#[tokio::test]
async fn a_deep_query_or_a_far_fuzzy_term_is_a_400() {
    let (_dir, router, _channel) = server_with_index().await;
    let search = |query: String| json!({"query": query});
    let groups = |levels: usize| format!("{}body:alpha{}", "(".repeat(levels), ")".repeat(levels));

    for (query, status, named) in [
        (groups(30), StatusCode::OK, ""),
        (
            groups(10_000),
            StatusCode::BAD_REQUEST,
            "max_nested_depth (30, at most 256)",
        ),
        ("body:alpah~2".to_string(), StatusCode::OK, ""),
        (
            "body:alpah~3".to_string(),
            StatusCode::BAD_REQUEST,
            "max_edits",
        ),
    ] {
        let (got, body) = send(&router, "POST", "/v1/search", search(query.clone())).await;
        let shown = &query[..query.len().min(40)];
        assert_eq!(got, status, "{shown}: {body}");
        assert!(body.to_string().contains(named), "{shown}: {body}");
    }
}
