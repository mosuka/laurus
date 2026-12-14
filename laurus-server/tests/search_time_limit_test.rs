//! The time limit and the cancellation of search and suggest calls (Issue
//! #1965) through the server: a call past the server's time limit answers
//! `DEADLINE_EXCEEDED` over gRPC and 504 over HTTP, and its work stops and
//! frees the index, as it does when its client's deadline passes, or its
//! client cancels it or closes the connection.
//!
//! The gateway forwards each call to the gRPC service, so the HTTP requests
//! go through both, over a gRPC connection on an ephemeral port. A test
//! keeps a call waiting by holding the engine's write lock, or by an
//! embedder that never answers.

use std::any::Any;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{Value, json};
use tokio::io::AsyncWriteExt;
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
    SearchBatchRequest, SearchRequest, SuggestPhraseRequest, SuggestRequest,
};
use laurus_server::service::search::SearchService;

/// An embedder that counts its calls and never answers.
#[derive(Debug, Default)]
struct SilentEmbedder(AtomicUsize);

#[async_trait]
impl Embedder for SilentEmbedder {
    async fn embed(&self, _input: &EmbedInput<'_>) -> laurus::Result<Vector> {
        self.0.fetch_add(1, Ordering::SeqCst);
        std::future::pending().await
    }

    fn supported_input_types(&self) -> Vec<EmbedInputType> {
        vec![EmbedInputType::Text]
    }

    fn name(&self) -> &str {
        "silent"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// A server over an index of `title` (Text) and `flat` (Flat, 4
/// dimensions) with two documents, embedding with a [`SilentEmbedder`].
struct TestServer {
    /// The engine, whose write lock a test holds to keep calls waiting.
    engine: Arc<RwLock<Option<Engine>>>,
    /// The embedder, to count its calls.
    embedder: Arc<SilentEmbedder>,
    /// A gRPC channel to the search service.
    channel: Channel,
    /// The gateway in front of it.
    router: Router,
}

/// Serve the search service with `search_timeout` on an ephemeral port.
async fn serve(search_timeout: Option<Duration>) -> TestServer {
    let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
    let schema = Schema::builder()
        .add_text_field("title", TextOption::default())
        .add_flat_field("flat", FlatOption::new(4))
        .build();
    let embedder = Arc::new(SilentEmbedder::default());
    let engine = Engine::builder(storage, schema)
        .embedder(Arc::clone(&embedder) as Arc<dyn Embedder>)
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
        engine: Arc::clone(&engine),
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
        engine,
        embedder,
        router: gateway::create_router(GatewayState::new(channel.clone())),
        channel,
    }
}

fn search_request(query: &str) -> SearchRequest {
    SearchRequest {
        query: query.to_string(),
        limit: 5,
        ..Default::default()
    }
}

fn suggest_request() -> SuggestRequest {
    SuggestRequest {
        field: "title".to_string(),
        text: "hellp".to_string(),
        ..Default::default()
    }
}

/// `message` with the client's `grpc-timeout` set to `timeout`.
fn with_timeout<T>(message: T, timeout: Option<Duration>) -> tonic::Request<T> {
    let mut request = tonic::Request::new(message);
    if let Some(timeout) = timeout {
        request.set_timeout(timeout);
    }
    request
}

/// The status of each of the five calls, with `timeout` as the client's
/// deadline.
async fn every_call(
    channel: &Channel,
    timeout: Option<Duration>,
) -> Vec<(&'static str, tonic::Status)> {
    let mut client = SearchServiceClient::new(channel.clone());
    vec![
        (
            "Search",
            client
                .search(with_timeout(search_request("title:hello"), timeout))
                .await
                .unwrap_err(),
        ),
        (
            "SearchStream",
            client
                .search_stream(with_timeout(search_request("title:hello"), timeout))
                .await
                .unwrap_err(),
        ),
        (
            "SearchBatch",
            client
                .search_batch(with_timeout(
                    SearchBatchRequest {
                        queries: vec![search_request("title:hello")],
                    },
                    timeout,
                ))
                .await
                .unwrap_err(),
        ),
        (
            "Suggest",
            client
                .suggest(with_timeout(suggest_request(), timeout))
                .await
                .unwrap_err(),
        ),
        // Issue #2004.
        (
            "SuggestPhrase",
            client
                .suggest_phrase(with_timeout(
                    SuggestPhraseRequest {
                        field: "title".to_string(),
                        text: "hellp world".to_string(),
                        ..Default::default()
                    },
                    timeout,
                ))
                .await
                .unwrap_err(),
        ),
    ]
}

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

/// Whether the engine's write lock is free within 5 seconds: the calls'
/// work released its read lock.
async fn released(server: &TestServer) -> bool {
    tokio::time::timeout(Duration::from_secs(5), server.engine.write())
        .await
        .is_ok()
}

/// Wait up to 5 seconds for the embedder to have been called `calls` times.
async fn embedded(server: &TestServer, calls: usize) {
    tokio::time::timeout(Duration::from_secs(5), async {
        while server.embedder.0.load(Ordering::SeqCst) < calls {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the embedder was not called");
}

const SERVER_LIMIT: &str = "the server's time limit of 300 ms; raise server.search_timeout_ms \
     (--search-timeout-ms, LAURUS_SEARCH_TIMEOUT_MS), or set it to 0 for none";

/// A call that waits for the index past the server's time limit answers
/// `DEADLINE_EXCEEDED` over gRPC and 504 over HTTP, naming the limit.
#[tokio::test(flavor = "multi_thread")]
async fn the_server_limit_stops_a_call_waiting_for_the_index() {
    let server = serve(Some(Duration::from_millis(300))).await;
    let writer = server.engine.write().await;
    let statuses = tokio::time::timeout(Duration::from_secs(10), every_call(&server.channel, None))
        .await
        .expect("the calls outlived the limit");
    for (call, status) in statuses {
        assert_eq!(status.code(), Code::DeadlineExceeded, "{call}: {status:?}");
        assert_eq!(
            status.message(),
            format!("Deadline exceeded: the request ran past {SERVER_LIMIT}"),
            "{call}"
        );
    }
    for (uri, body) in [
        ("/v1/search", json!({"query": "title:hello"})),
        ("/v1/suggest", json!({"field": "title", "text": "hellp"})),
        (
            "/v1/suggest_phrase",
            json!({"field": "title", "text": "hellp world"}),
        ),
    ] {
        let (status, body) =
            tokio::time::timeout(Duration::from_secs(10), send(&server.router, uri, body))
                .await
                .expect("the call outlived the limit");
        assert_eq!(status, StatusCode::GATEWAY_TIMEOUT, "{uri}: {body}");
        assert_eq!(body["error"]["code"], 504, "{uri}: {body}");
        let message = body["error"]["message"].as_str().unwrap_or_default();
        assert!(message.ends_with(SERVER_LIMIT), "{uri}: {message}");
    }
    drop(writer);
    // Once the index is free, the same calls succeed.
    SearchServiceClient::new(server.channel.clone())
        .search(search_request("title:hello"))
        .await
        .unwrap();
}

/// The work of a call stops when its client's deadline passes: tonic drops
/// the call, the work it awaits is dropped, and the index is freed. Over
/// `Search` and `SearchBatch`, each with an embedding that never ends.
#[tokio::test(flavor = "multi_thread")]
async fn a_client_deadline_stops_the_work() {
    let server = serve(None).await;
    let mut client = SearchServiceClient::new(server.channel.clone());
    // Long enough for a loaded machine to reach the embedding.
    let timeout = Some(Duration::from_secs(1));

    let status = client
        .search(with_timeout(
            search_request("title:hello flat:\"a search\""),
            timeout,
        ))
        .await
        .unwrap_err();
    assert_eq!(server.embedder.0.load(Ordering::SeqCst), 1, "{status:?}");
    assert!(
        released(&server).await,
        "the work kept the index: {status:?}"
    );

    let status = client
        .search_batch(with_timeout(
            SearchBatchRequest {
                queries: vec![search_request("title:hello flat:\"a batch\"")],
            },
            timeout,
        ))
        .await
        .unwrap_err();
    assert_eq!(server.embedder.0.load(Ordering::SeqCst), 2, "{status:?}");
    assert!(
        released(&server).await,
        "the work kept the index: {status:?}"
    );
}

/// The work of a call past its deadline stops: an embedding it awaits is
/// dropped, not retried, and the index is freed.
#[tokio::test(flavor = "multi_thread")]
async fn the_work_of_a_call_past_its_deadline_stops() {
    // Long enough for a loaded machine to reach the embedding.
    let server = serve(Some(Duration::from_secs(1))).await;
    let status = tokio::time::timeout(
        Duration::from_secs(10),
        SearchServiceClient::new(server.channel.clone())
            .search(search_request("title:hello flat:\"a text\"")),
    )
    .await
    .expect("the call outlived its deadline")
    .unwrap_err();
    assert_eq!(status.code(), Code::DeadlineExceeded, "{status:?}");
    assert!(released(&server).await, "the work kept the index");
    assert_eq!(server.embedder.0.load(Ordering::SeqCst), 1);
}

/// The work of a call stops when its client cancels it over gRPC, or closes
/// its HTTP connection to the gateway: the index is freed. The HTTP request
/// goes over a TCP connection to the gateway served on a port, which the
/// test closes while the work awaits its embedding.
#[tokio::test(flavor = "multi_thread")]
async fn a_cancelled_call_or_a_closed_connection_stops_the_work() {
    let server = serve(None).await;

    let mut client = SearchServiceClient::new(server.channel.clone());
    let call = tokio::spawn(async move {
        client
            .search(search_request("title:hello flat:\"over grpc\""))
            .await
    });
    embedded(&server, 1).await;
    call.abort();
    assert!(released(&server).await, "a cancelled call kept the index");

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let http = listener.local_addr().unwrap();
    let router = server.router.clone();
    tokio::spawn(async move { axum::serve(listener, router).await });
    let body = json!({"query": "title:hello flat:\"over http\""}).to_string();
    let mut connection = tokio::net::TcpStream::connect(http).await.unwrap();
    connection
        .write_all(
            format!(
                "POST /v1/search HTTP/1.1\r\nHost: localhost\r\n\
                 Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .as_bytes(),
        )
        .await
        .unwrap();
    embedded(&server, 2).await;
    drop(connection);
    assert!(
        released(&server).await,
        "a closed connection kept the index"
    );
}
