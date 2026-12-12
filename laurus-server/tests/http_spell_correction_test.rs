//! A search's spell correction over the HTTP gateway (Issue #1960), with
//! several collations (Issue #1991).
//!
//! `POST /v1/search` and `/v1/search/batch` take a `spell_correction` and
//! return what it found. The gateway forwards them to the gRPC search
//! calls, so these requests go through both, over a gRPC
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

/// The `body` of each document. "search" is in 2 of them and "engine" in
/// 2, and one of them holds both.
const BODIES: [&str; 3] = ["search engine", "search index", "engine room"];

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

/// Send `body` to `uri` and assert a 400 whose message contains `part`.
async fn refused(router: &Router, uri: &str, body: Value, part: &str) {
    let (status, response) = send(router, "POST", uri, body.clone()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}: {response}");
    let message = response["error"]["message"].as_str().unwrap_or("");
    assert!(
        message.contains(part),
        "{body}: missing {part:?}: {message}"
    );
}

/// A gateway over an index of [`BODIES`] in `body`, committed.
async fn gateway_with_bodies(dir: &tempfile::TempDir) -> Router {
    gateway_over(dir, &BODIES).await
}

/// A gateway over an index of `bodies` in `body`, committed.
async fn gateway_over(dir: &tempfile::TempDir, bodies: &[&str]) -> Router {
    let router = gateway(dir.path().join("idx")).await;
    ok(
        &router,
        "POST",
        "/v1/index",
        json!({"schema": {"fields": {"body": {"text": {"stored": true}}}}}),
    )
    .await;
    for (i, body) in bodies.iter().enumerate() {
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

/// Each checked word and its best suggestion.
fn words(correction: &Value) -> Vec<(String, String, Option<String>)> {
    correction["suggestions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|word| {
            let best = word["suggestions"][0]["word"].as_str().map(str::to_string);
            (
                word["field"].as_str().unwrap().to_string(),
                word["token"].as_str().unwrap().to_string(),
                best,
            )
        })
        .collect()
}

/// The ids of a response's results.
fn ids(response: &Value) -> Vec<String> {
    let mut ids: Vec<String> = response["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|result| result["id"].as_str().unwrap().to_string())
        .collect();
    ids.sort();
    ids
}

/// A search that asks for a correction gets its words' suggestions, with
/// their fields, and the collation, with its total and the words it
/// replaced; below `replace_below`, the collation's results. A search that
/// does not ask gets no `"spell_correction"` key, and one that finds no
/// collation an empty `"collations"`.
#[tokio::test]
async fn a_search_gets_its_spell_correction() {
    let dir = tempfile::tempdir().unwrap();
    let router = gateway_with_bodies(&dir).await;
    let search = |correction: Option<Value>| {
        let mut body = json!({"query": "body:serch body:engne", "track_total_hits": true});
        if let Some(correction) = correction {
            body["spell_correction"] = correction;
        }
        body
    };

    let body = ok(&router, "POST", "/v1/search", search(Some(json!({})))).await;
    let correction = &body["spell_correction"];
    let expected = |field: &str, token: &str, best: &str| {
        (field.to_string(), token.to_string(), Some(best.to_string()))
    };
    assert_eq!(
        words(correction),
        [
            expected("body", "serch", "search"),
            expected("body", "engne", "engine"),
        ]
    );
    assert_eq!(
        correction["collations"],
        json!([{
            "query": "body:search body:engine",
            "total_hits": {"value": 3, "relation": "eq"},
            "corrections": [
                {"token": "serch", "start_offset": 5, "end_offset": 10, "word": "search"},
                {"token": "engne", "start_offset": 16, "end_offset": 21, "word": "engine"},
            ],
        }])
    );
    assert_eq!(correction["replaced"], json!(false));
    assert!(ids(&body).is_empty(), "{body}");
    assert_eq!(body["total_hits"], json!({"value": 0, "relation": "eq"}));

    let body = ok(
        &router,
        "POST",
        "/v1/search",
        search(Some(json!({"replace_below": 1}))),
    )
    .await;
    assert_eq!(body["spell_correction"]["replaced"], json!(true));
    assert_eq!(ids(&body), ["doc0", "doc1", "doc2"]);
    assert_eq!(body["total_hits"], json!({"value": 3, "relation": "eq"}));

    for correction in [None, Some(Value::Null)] {
        let body = ok(&router, "POST", "/v1/search", search(correction)).await;
        assert!(body.get("spell_correction").is_none(), "{body}");
    }

    // Issue #1991: "search" is in the index, so it gets no suggestion and
    // there is no collation.
    let body = ok(
        &router,
        "POST",
        "/v1/search",
        json!({"query": "body:search", "spell_correction": {}}),
    )
    .await;
    assert_eq!(body["spell_correction"]["collations"], json!([]), "{body}");
}

/// Issue #1991: `max_collation_tries` and `max_collations` reach the
/// engine, which returns the collations that find documents, best first.
/// "gren" suggests "green" (3 documents) and "grin" (2), "trea" "tree" (3)
/// and "treat" (2); "green tree" is in no document, so it uses up one of
/// the four tries.
#[tokio::test]
async fn a_search_gets_several_collations_best_first() {
    let dir = tempfile::tempdir().unwrap();
    let router = gateway_over(
        &dir,
        &[
            "green treat",
            "green leaf",
            "green grass",
            "grin tree",
            "grin treat",
            "tree house",
            "tree top",
        ],
    )
    .await;
    let body = ok(
        &router,
        "POST",
        "/v1/search",
        json!({
            "query": "+body:gren +body:trea",
            "spell_correction": {"num_sug": 2, "max_collation_tries": 4, "max_collations": 3},
        }),
    )
    .await;
    let queries: Vec<&str> = body["spell_correction"]["collations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|collation| collation["query"].as_str().unwrap())
        .collect();
    assert_eq!(
        queries,
        [
            "+body:green +body:treat",
            "+body:grin +body:tree",
            "+body:grin +body:treat"
        ],
        "{body}"
    );
}

/// Each query of a batch takes its own `"spell_correction"`, and only the
/// entries that asked for one carry it.
#[tokio::test]
async fn each_query_of_a_batch_takes_its_own_correction() {
    let dir = tempfile::tempdir().unwrap();
    let router = gateway_with_bodies(&dir).await;
    let body = ok(
        &router,
        "POST",
        "/v1/search/batch",
        json!({"queries": [
            {"query": "body:serch", "spell_correction": {}},
            {"query": "body:serch"},
        ]}),
    )
    .await;
    let entries = body["results"].as_array().unwrap();
    assert_eq!(
        entries[0]["spell_correction"]["collations"][0]["query"],
        json!("body:search")
    );
    assert!(entries[1].get("spell_correction").is_none(), "{body}");
}

/// Issue #1994: the correction's string distance scores the suggestions.
/// For "martha", "marhta" is one swap away: 0.83 internally, kept by an
/// accuracy of 0.7, but 0.67 by Levenshtein, which counts a swap as two
/// edits, and left out.
#[tokio::test]
async fn the_string_distance_reaches_the_correction() {
    let dir = tempfile::tempdir().unwrap();
    let router = gateway_over(&dir, &["marhta", "marta", "mantha", "martin"]).await;
    let suggested = |distance: &str| {
        let router = router.clone();
        let body = json!({
            "query": "body:martha",
            "spell_correction": {"num_sug": 5, "accuracy": 0.7, "string_distance": distance},
        });
        async move {
            let response = ok(&router, "POST", "/v1/search", body).await;
            let mut words: Vec<String> =
                response["spell_correction"]["suggestions"][0]["suggestions"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|word| word["word"].as_str().unwrap().to_string())
                    .collect();
            words.sort();
            words
        }
    };
    assert_eq!(suggested("internal").await, ["mantha", "marhta", "marta"]);
    assert_eq!(suggested("LEVENSHTEIN").await, ["mantha", "marta"]);
}

/// Issue #1998: a word written as one is split, and two written apart are
/// joined, only when the correction asks for it.
#[tokio::test]
async fn words_are_split_and_joined_when_asked() {
    let queries = |body: &Value| -> Vec<String> {
        body["spell_correction"]["collations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|collation| collation["query"].as_str().unwrap().to_string())
            .collect()
    };
    let split_dir = tempfile::tempdir().unwrap();
    let split = gateway_over(&split_dir, &["ice cream", "vanilla"]).await;
    for (correction, expected) in [
        (json!({}), Vec::<&str>::new()),
        (json!({"break_words": true}), vec!["body:\"ice cream\""]),
    ] {
        let body = json!({"query": "body:icecream", "spell_correction": correction});
        let response = ok(&split, "POST", "/v1/search", body).await;
        assert_eq!(queries(&response), expected, "{response}");
    }
    let join_dir = tempfile::tempdir().unwrap();
    let join = gateway_over(&join_dir, &["icecream parlor"]).await;
    for (correction, expected) in [
        (json!({}), Vec::<&str>::new()),
        (json!({"combine_words": true}), vec!["body:icecream"]),
    ] {
        let body = json!({"query": "body:ice body:cream", "spell_correction": correction});
        let response = ok(&join, "POST", "/v1/search", body).await;
        assert_eq!(queries(&response), expected, "{response}");
    }
}

/// A malformed correction is refused by the gateway, an invalid setting by
/// the engine, and a streamed search refuses any correction: its stream
/// has no place for one.
#[tokio::test]
async fn an_invalid_correction_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let router = gateway_with_bodies(&dir).await;
    let search = |correction: Value| json!({"query": "body:serch", "spell_correction": correction});
    for (correction, part) in [
        (json!("{}"), "spell_correction must be an object"),
        (
            json!({"text": "serch"}),
            "unknown key \"text\" in spell_correction",
        ),
        (json!({"num_sug": "1"}), "spell_correction.num_sug"),
        (
            json!({"suggest_mode": "sometimes"}),
            "spell_correction.suggest_mode",
        ),
        (
            json!({"num_sug": 0}),
            "spell_correction: num_sug must be 1 or more",
        ),
        (
            json!({"field": "nope"}),
            "spell_correction: unknown field 'nope'",
        ),
        // Issue #1991.
        (
            json!({"max_collations": 0}),
            "spell_correction: max_collations must be 1 or more",
        ),
        (
            json!({"max_collation_tries": 0}),
            "spell_correction: max_collation_tries must be 1 or more",
        ),
        (
            json!({"max_collation_tries": 101}),
            "more than the engine's max_collation_tries (100)",
        ),
        (
            json!({"max_collations": "2"}),
            "spell_correction.max_collations",
        ),
        // Issue #1994.
        (
            json!({"string_distance": "hamming"}),
            "spell_correction.string_distance: unknown string distance",
        ),
    ] {
        refused(&router, "/v1/search", search(correction), part).await;
    }
    refused(
        &router,
        "/v1/search/stream",
        search(json!({})),
        "a streamed search returns no spell correction",
    )
    .await;
}
