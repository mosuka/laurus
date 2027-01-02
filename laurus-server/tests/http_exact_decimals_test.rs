//! Issue #2156: over HTTP, a decimal is indexed as it was sent and comes back
//! as it was sent. `serde_json`, which reads the request bodies and the
//! stored documents, read some numbers of 16 or 17 digits as one of their
//! neighbors, so a range from the number that was sent to itself did not
//! find the document.
//!
//! The bodies are compared as text, so that reading them cannot hide a
//! change. The gateway forwards each call to the gRPC services, so these
//! requests go through both, over a gRPC connection on an ephemeral port.

use std::path::PathBuf;
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use tokio::sync::RwLock;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::transport::{Endpoint, Server};
use tower::ServiceExt;

use laurus_server::config::{DEFAULT_MAX_RESULT_WINDOW, EngineOptions};
use laurus_server::gateway::{self, GatewayState};
use laurus_server::proto::laurus::v1::document_service_server::DocumentServiceServer;
use laurus_server::proto::laurus::v1::index_service_server::IndexServiceServer;
use laurus_server::proto::laurus::v1::search_service_server::SearchServiceServer;
use laurus_server::service::document::DocumentService;
use laurus_server::service::index::IndexService;
use laurus_server::service::search::SearchService;

/// The router of a gateway over the services of an empty `data_dir`.
async fn gateway(data_dir: PathBuf) -> Router {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let engine = Arc::new(RwLock::new(None));
    let index = IndexService {
        engine: engine.clone(),
        data_dir,
        engine_options: EngineOptions::default(),
    };
    let document = DocumentService {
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
            .add_service(DocumentServiceServer::new(document))
            .add_service(SearchServiceServer::new(search))
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );
    let channel = Endpoint::from_shared(format!("http://{addr}"))
        .unwrap()
        .connect_lazy();
    gateway::create_router(GatewayState::new(channel))
}

/// Send the text `body` to `uri` and return the text of the response, which
/// must succeed.
async fn send(router: &Router, method: &str, uri: &str, body: String) -> String {
    let request = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap();
    let response = router.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    assert_eq!(status, StatusCode::OK, "{method} {uri}: {text}");
    text
}

#[tokio::test]
async fn decimals_are_indexed_and_returned_as_they_were_sent() {
    let dir = tempfile::TempDir::new().unwrap();
    let router = gateway(dir.path().to_path_buf()).await;
    send(
        &router,
        "POST",
        "/v1/index",
        r#"{"schema": {"fields": {"price": {"float": {}}, "place": {"geo": {}}}}}"#.to_string(),
    )
    .await;

    // Each was read as its neighbor.
    let numbers = [
        "12.968354728526421",
        "19.070108114860318",
        "-13.953523991325989",
    ];
    let (lat, lon) = ("35.681236123456785", "114.56009942064065");
    for (i, number) in numbers.iter().enumerate() {
        send(
            &router,
            "PUT",
            &format!("/v1/documents/{i}"),
            format!(
                r#"{{"fields": {{"price": {number}, "place": {{"lat": {lat}, "lon": {lon}}}}}}}"#
            ),
        )
        .await;
    }
    send(&router, "POST", "/v1/commit", "{}".to_string()).await;

    for (i, number) in numbers.iter().enumerate() {
        let document = send(&router, "GET", &format!("/v1/documents/{i}"), String::new()).await;
        assert!(
            document.contains(&format!(r#""price":{number}"#)),
            "{number} came back as {document}"
        );
        assert!(
            document.contains(lat) && document.contains(lon),
            "{lat}, {lon} came back as {document}"
        );
        let found = send(
            &router,
            "POST",
            "/v1/search",
            format!(r#"{{"query": "price:[{number} TO {number}]"}}"#),
        )
        .await;
        assert!(
            found.contains(&format!(r#""id":"{i}""#)) && found.contains(number),
            "a range from {number} to itself found {found}"
        );
    }
}
