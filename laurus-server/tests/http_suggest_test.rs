//! Spelling suggestions over the HTTP gateway (Issue #1945).
//!
//! `POST /v1/suggest` takes the JSON form of a suggest request and returns
//! each token of the text with its suggestions. The gateway forwards it to
//! the gRPC `Suggest` call, so these requests go through both, over a gRPC
//! connection on an ephemeral port.

use std::path::PathBuf;
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{Value, json};
use tokio::sync::RwLock;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::transport::{Endpoint, Server};
use tower::ServiceExt;

use laurus::{CommitPolicy, WalSyncPolicy};
use laurus_server::config::DEFAULT_MAX_RESULT_WINDOW;
use laurus_server::gateway::{self, GatewayState};
use laurus_server::proto::laurus::v1::document_service_server::DocumentServiceServer;
use laurus_server::proto::laurus::v1::index_service_server::IndexServiceServer;
use laurus_server::proto::laurus::v1::search_service_server::SearchServiceServer;
use laurus_server::service::document::DocumentService;
use laurus_server::service::index::IndexService;
use laurus_server::service::search::SearchService;

/// The `body` of each document. "engine" is in 2 of them, "search" in 2,
/// and the misspelling "engin" in 1.
const BODIES: [&str; 4] = ["search engine", "search index", "engine room", "engin"];

/// Serve the index, document and search services over `data_dir`, with no
/// index yet, on an ephemeral port, and return the gateway router in front
/// of them.
async fn gateway(data_dir: PathBuf) -> Router {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let engine = Arc::new(RwLock::new(None));
    let index = IndexService {
        engine: engine.clone(),
        data_dir,
        wal_policy: WalSyncPolicy::PerRecord,
        commit_policy: CommitPolicy::Manual,
        query_limits: laurus::QueryLimits::default(),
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
    gateway::create_router(GatewayState::new(channel))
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

/// Send `body` and assert a 200.
async fn ok(router: &Router, method: &str, uri: &str, body: Value) -> Value {
    let (status, body) = send(router, method, uri, body).await;
    assert_eq!(status, StatusCode::OK, "{method} {uri}: {body}");
    body
}

/// Send `body` to `POST /v1/suggest` and assert `status` with an error
/// message that contains `part`.
async fn refused(router: &Router, body: Value, status: StatusCode, part: &str) {
    let (got, response) = send(router, "POST", "/v1/suggest", body.clone()).await;
    assert_eq!(got, status, "{body}: {response}");
    let message = response["error"]["message"].as_str().unwrap_or("");
    assert!(
        message.contains(part),
        "{body}: missing {part:?}: {message}"
    );
}

/// A gateway over an index of [`BODIES`], committed, with an Integer field
/// `count` and a Text field `raw` that is not indexed.
async fn gateway_with_bodies(dir: &tempfile::TempDir) -> Router {
    let router = gateway(dir.path().join("idx")).await;
    ok(
        &router,
        "POST",
        "/v1/index",
        json!({"schema": {"fields": {
            "body": {"text": {"stored": true}},
            "raw": {"text": {"indexed": false, "stored": true}},
            "count": {"integer": {}},
        }}}),
    )
    .await;
    for (i, body) in BODIES.iter().enumerate() {
        ok(
            &router,
            "PUT",
            &format!("/v1/documents/doc{i}"),
            json!({"fields": {"body": body}}),
        )
        .await;
    }
    ok(&router, "POST", "/v1/commit", json!({})).await;
    router
}

/// The words of each token, in order.
fn words(response: &Value) -> Vec<Vec<String>> {
    response["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|token| {
            token["suggestions"]
                .as_array()
                .unwrap()
                .iter()
                .map(|suggestion| suggestion["word"].as_str().unwrap().to_string())
                .collect()
        })
        .collect()
}

/// Each token of the text gets its offsets and its suggestions, best first,
/// each with its score and document frequency.
#[tokio::test]
async fn each_token_gets_its_suggestions() {
    let dir = tempfile::tempdir().unwrap();
    let router = gateway_with_bodies(&dir).await;

    let response = ok(
        &router,
        "POST",
        "/v1/suggest",
        json!({"field": "body", "text": "serch engne"}),
    )
    .await;
    let tokens = response["tokens"].as_array().unwrap();
    let located: Vec<(&str, u64, u64)> = tokens
        .iter()
        .map(|token| {
            (
                token["token"].as_str().unwrap(),
                token["start_offset"].as_u64().unwrap(),
                token["end_offset"].as_u64().unwrap(),
            )
        })
        .collect();
    assert_eq!(located, [("serch", 0, 5), ("engne", 6, 11)]);
    assert_eq!(words(&response), [vec!["search"], vec!["engine", "engin"]]);

    // "search" is 1 edit from "serch", whose length is 5, and is in 2
    // documents.
    let search = &tokens[0]["suggestions"][0];
    assert!(
        (search["score"].as_f64().unwrap() - 0.8).abs() < 1e-6,
        "{search}"
    );
    assert_eq!(search["freq"], json!(2));
}

/// A token the index holds is listed with no suggestions, as an empty list;
/// an empty text gets no tokens.
#[tokio::test]
async fn a_token_without_suggestions_is_listed() {
    let dir = tempfile::tempdir().unwrap();
    let router = gateway_with_bodies(&dir).await;

    let response = ok(
        &router,
        "POST",
        "/v1/suggest",
        json!({"field": "body", "text": "search"}),
    )
    .await;
    assert_eq!(
        response,
        json!({"tokens": [
            {"field": "body", "token": "search", "start_offset": 0, "end_offset": 6, "suggestions": []},
        ]})
    );

    let response = ok(
        &router,
        "POST",
        "/v1/suggest",
        json!({"field": "body", "text": ""}),
    )
    .await;
    assert_eq!(response, json!({"tokens": []}));
}

/// The settings reach the engine: a mode, by its name in any ASCII case,
/// and a number.
#[tokio::test]
async fn the_settings_reach_the_engine() {
    let dir = tempfile::tempdir().unwrap();
    let router = gateway_with_bodies(&dir).await;
    let suggest = |extra: Value| {
        let router = router.clone();
        async move {
            let mut body = json!({"field": "body"});
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            words(&ok(&router, "POST", "/v1/suggest", body).await)
        }
    };

    // "engin" is in the index, so by default it gets no suggestions.
    assert_eq!(
        suggest(json!({"text": "engin"})).await,
        [Vec::<String>::new()]
    );
    for mode in ["always", "MORE_POPULAR"] {
        assert_eq!(
            suggest(json!({"text": "engin", "suggest_mode": mode})).await,
            [vec!["engine"]],
            "{mode}"
        );
    }
    // "engine", in 2 documents, gets "engin", in 1, only in the mode that
    // suggests words fewer documents hold; `max_query_frequency` lets a
    // token in 2 of the 4 documents get suggestions at all.
    let held =
        |mode: &str| json!({"text": "engine", "suggest_mode": mode, "max_query_frequency": 3});
    assert_eq!(suggest(held("Always")).await, [vec!["engin"]]);
    assert_eq!(suggest(held("more_popular")).await, [Vec::<String>::new()]);

    // "search" is 2 edits from "serh".
    assert_eq!(suggest(json!({"text": "serh"})).await, [vec!["search"]]);
    assert_eq!(
        suggest(json!({"text": "serh", "max_edits": 1})).await,
        [Vec::<String>::new()]
    );

    // "engin" is 1 edit from "engim" and in 1 document; "engine" is 2
    // edits away and in 2 documents. The default noisy channel (Issue
    // #1944) puts the closer word first, as `score` does, unless the other
    // is held by over 333 times as many documents.
    assert_eq!(
        suggest(json!({"text": "engim"})).await,
        [vec!["engin", "engine"]]
    );
    for comparator in ["noisy_channel", "score"] {
        assert_eq!(
            suggest(json!({"text": "engim", "comparator": comparator})).await,
            [vec!["engin", "engine"]],
            "{comparator}"
        );
    }
    assert_eq!(
        suggest(json!({"text": "engim", "num_sug": 1})).await,
        [vec!["engin"]]
    );
    assert_eq!(
        suggest(json!({"text": "engim", "comparator": "frequency"})).await,
        [vec!["engine", "engin"]]
    );

    // Issue #1994: "engine" scores 0.6 by the internal distance, under an
    // accuracy of 0.7, and 0.89 by Jaro-Winkler.
    assert_eq!(
        suggest(json!({"text": "engim", "accuracy": 0.7})).await,
        [vec!["engin"]]
    );
    assert_eq!(
        suggest(json!({"text": "engim", "accuracy": 0.7, "string_distance": "JARO_WINKLER"})).await,
        [vec!["engin", "engine"]]
    );
}

/// A field that is not an indexed Text field, a value the engine refuses
/// and a malformed body are 400s naming the problem.
#[tokio::test]
async fn an_invalid_request_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let router = gateway_with_bodies(&dir).await;
    let bad = StatusCode::BAD_REQUEST;

    refused(
        &router,
        json!({"field": "nope", "text": "serch"}),
        bad,
        "unknown field 'nope'",
    )
    .await;
    refused(
        &router,
        json!({"field": "_id", "text": "serch"}),
        bad,
        "holds the document ids",
    )
    .await;
    refused(
        &router,
        json!({"field": "count", "text": "1"}),
        bad,
        "is not a Text field",
    )
    .await;
    refused(
        &router,
        json!({"field": "raw", "text": "serch"}),
        bad,
        "is not indexed",
    )
    .await;
    refused(
        &router,
        json!({"field": "body", "text": "serch", "num_sug": 0}),
        bad,
        "suggest: num_sug must be 1 or more, got 0",
    )
    .await;
    refused(
        &router,
        json!({"field": "body", "text": "serch", "max_edits": 3}),
        bad,
        "suggest: ",
    )
    .await;
    refused(
        &router,
        json!({"field": "body", "text": "serch", "suggest_mode": "missing"}),
        bad,
        "suggest_mode: unknown suggest mode \"missing\"",
    )
    .await;
    refused(
        &router,
        json!({"field": "body", "text": "serch", "string_distance": "hamming"}),
        bad,
        "string_distance: unknown string distance \"hamming\"",
    )
    .await;
    refused(
        &router,
        json!({"field": "body", "text": "serch", "size": 3}),
        bad,
        "unknown key \"size\" in the suggest request",
    )
    .await;
    refused(&router, json!({"field": "body"}), bad, "text is required").await;
}

/// Without an index, the request fails its precondition, as a search does.
#[tokio::test]
async fn a_request_without_an_index_fails_its_precondition() {
    let dir = tempfile::tempdir().unwrap();
    let router = gateway(dir.path().join("idx")).await;
    refused(
        &router,
        json!({"field": "body", "text": "serch"}),
        StatusCode::PRECONDITION_FAILED,
        "No index is open",
    )
    .await;
}
