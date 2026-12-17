//! Phrase suggestions and a search's collations ordered by a language model
//! over the HTTP gateway (Issue #2004).
//!
//! `POST /v1/suggest_phrase` takes the JSON form of a phrase suggest
//! request and returns the corrections of the whole text; a search's
//! `spell_correction` takes a `language_model`. The gateway forwards both
//! to the gRPC calls, so these requests go through both, over a gRPC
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

/// A gateway over `bodies`, each in `body`, the default field, and in
/// `body_lm`, analyzed with shingles of 2 to 3 words, committed; with an
/// Integer field `count`.
async fn gateway_over(dir: &tempfile::TempDir, bodies: &[&str]) -> Router {
    let router = gateway(dir.path().join("idx")).await;
    ok(
        &router,
        "POST",
        "/v1/index",
        json!({"schema": {
            "default_fields": ["body"],
            "analyzers": {"shingles": {
                "tokenizer": {"type": "regex"},
                "token_filters": [
                    {"type": "lowercase"},
                    {"type": "shingle", "min_shingle_size": 2, "max_shingle_size": 3},
                ],
            }},
            "fields": {
                "body": {"text": {"stored": true}},
                "body_lm": {"text": {"analyzer": "shingles"}},
                "count": {"integer": {}},
            },
        }}),
    )
    .await;
    for (i, body) in bodies.iter().enumerate() {
        ok(
            &router,
            "PUT",
            &format!("/v1/documents/doc{i}"),
            json!({"fields": {"body": body, "body_lm": body}}),
        )
        .await;
    }
    ok(&router, "POST", "/v1/commit", json!({})).await;
    router
}

/// The texts of a phrase suggest response.
fn texts(response: &Value) -> Vec<String> {
    response["suggestions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|suggestion| suggestion["text"].as_str().unwrap().to_string())
        .collect()
}

/// Elasticsearch's example: "noble prize" is corrected to "nobel prize",
/// which the field of shingles holds as a bigram, with the changed word
/// highlighted.
#[tokio::test]
async fn a_phrase_is_corrected_by_the_next_word() {
    let dir = tempfile::tempdir().unwrap();
    let router = gateway_over(&dir, &["noble warriors", "nobel prize"]).await;
    let body = ok(
        &router,
        "POST",
        "/v1/suggest_phrase",
        json!({
            "field": "body_lm",
            "text": "noble prize",
            "suggest_mode": "always",
            "min_query_length": 1,
            "pre_tag": "<em>",
            "post_tag": "</em>",
        }),
    )
    .await;
    let first = &body["suggestions"][0];
    assert_eq!(first["text"], "nobel prize", "{body}");
    assert_eq!(first["highlighted"], "<em>nobel</em> prize", "{body}");
    assert!(first["score"].as_f64().unwrap() > 0.0, "{body}");
}

/// The settings reach the engine: `size` bounds the suggestions,
/// `token_limit` leaves a text of as many words without any, and each
/// smoothing is taken.
#[tokio::test]
async fn the_settings_reach_the_engine() {
    let dir = tempfile::tempdir().unwrap();
    let router = gateway_over(&dir, &["noble warriors", "nobel prize"]).await;
    let request = |extra: Value| {
        let mut body = json!({
            "field": "body_lm",
            "text": "noble prize",
            "suggest_mode": "always",
            "min_query_length": 1,
            "confidence": 0.0,
        });
        for (key, value) in extra.as_object().unwrap() {
            body[key] = value.clone();
        }
        body
    };
    let all = ok(&router, "POST", "/v1/suggest_phrase", request(json!({}))).await;
    assert!(texts(&all).len() > 1, "{all}");
    let one = ok(
        &router,
        "POST",
        "/v1/suggest_phrase",
        request(json!({"size": 1})),
    )
    .await;
    assert_eq!(texts(&one), texts(&all)[..1], "{one}");
    let limited = ok(
        &router,
        "POST",
        "/v1/suggest_phrase",
        request(json!({"token_limit": 2})),
    )
    .await;
    assert_eq!(limited, json!({"suggestions": []}));
    for smoothing in [
        json!({"stupid_backoff": {"discount": 0.3}}),
        json!({"laplace": {"alpha": 0.7}}),
        json!({"linear_interpolation": {
            "trigram_lambda": 0.5, "bigram_lambda": 0.3, "unigram_lambda": 0.2,
        }}),
    ] {
        let body = ok(
            &router,
            "POST",
            "/v1/suggest_phrase",
            request(json!({"smoothing": smoothing})),
        )
        .await;
        assert!(!texts(&body).is_empty(), "{smoothing}: {body}");
        assert!(
            body["suggestions"][0].get("highlighted").is_none(),
            "{body}"
        );
    }
}

/// A malformed body, a refused setting and a field that is not an indexed
/// Text field are a 400 naming what is wrong.
#[tokio::test]
async fn an_invalid_request_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let router = gateway_over(&dir, &["noble warriors", "nobel prize"]).await;
    let cases = [
        (
            json!({"field": "body_lm", "text": "t", "sise": 1}),
            "unknown key \"sise\"",
        ),
        (json!({"text": "t"}), "field is required"),
        (
            json!({"field": "body_lm", "text": "t", "smoothing": {"laplace": {"alpha": -1}}}),
            "alpha must be finite and above 0",
        ),
        // Each smoothing reaches the engine, which checks its values.
        (
            json!({"field": "body_lm", "text": "t", "smoothing": {"stupid_backoff": {"discount": 0}}}),
            "discount must be finite and above 0",
        ),
        (
            json!({"field": "body_lm", "text": "t", "smoothing": {"linear_interpolation": {
                "trigram_lambda": 0.5, "bigram_lambda": 0.5, "unigram_lambda": 0.5,
            }}}),
            "the lambdas must sum to 1",
        ),
        (
            json!({"field": "body_lm", "text": "t", "smoothing": {}}),
            "smoothing must have exactly one of",
        ),
        (
            json!({"field": "body_lm", "text": "t", "pre_tag": "<em>"}),
            "pre_tag and post_tag must be set together",
        ),
        (json!({"field": "body_lm", "text": "t", "size": 0}), "size"),
        (json!({"field": "count", "text": "t"}), "count"),
    ];
    let mut wrong = Vec::new();
    for (body, part) in cases {
        let (status, response) = send(&router, "POST", "/v1/suggest_phrase", body.clone()).await;
        let message = response["error"]["message"].as_str().unwrap_or("");
        if status != StatusCode::BAD_REQUEST || !message.contains(part) {
            wrong.push(format!("{body}: {status} {response}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A search's `language_model` orders its collations by the next word:
/// "bell" is more frequent, so Solr's order tries "bell game" first, and
/// the model tries "ball game" first, as the field of shingles holds it; a
/// refused model is a 400.
#[tokio::test]
async fn a_search_orders_its_collations_by_the_language_model() {
    let dir = tempfile::tempdir().unwrap();
    let router = gateway_over(
        &dir,
        &["ball game", "bell tower", "bell tower", "bell tower"],
    )
    .await;
    let collations = |body: &Value| -> Vec<String> {
        body["spell_correction"]["collations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|collation| collation["query"].as_str().unwrap().to_string())
            .collect()
    };
    let correction = json!({"num_sug": 2, "max_collations": 2, "max_collation_tries": 2});
    let solr = ok(
        &router,
        "POST",
        "/v1/search",
        json!({"query": "bxll game", "spell_correction": correction}),
    )
    .await;
    assert_eq!(collations(&solr), ["bell game", "ball game"], "{solr}");
    let mut with_model = correction.clone();
    with_model["language_model"] = json!({"field": "body_lm"});
    let modeled = ok(
        &router,
        "POST",
        "/v1/search",
        json!({"query": "bxll game", "spell_correction": with_model}),
    )
    .await;
    assert_eq!(
        collations(&modeled),
        ["ball game", "bell game"],
        "{modeled}"
    );

    let mut refused = correction;
    refused["language_model"] = json!({"field": "body_lm", "separator": ""});
    let (status, response) = send(
        &router,
        "POST",
        "/v1/search",
        json!({"query": "bxll game", "spell_correction": refused}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{response}");
    let message = response["error"]["message"].as_str().unwrap_or("");
    assert!(message.contains("language_model.separator"), "{message}");
}

/// Issue #2019: a search's `readings` and its language model's
/// `confidence`, and `suggest_phrase`'s `readings`, reach the engine
/// through the gateway and the server. No collation scores above the query
/// as written times a huge confidence, so none is tried; `readings` needs
/// a language model and a field that records readings, which `body_lm`
/// does not, and the engine's refusal comes back as a 400.
#[tokio::test]
async fn confidence_and_readings_reach_the_engine() {
    let dir = tempfile::tempdir().unwrap();
    let router = gateway_over(
        &dir,
        &["ball game", "bell tower", "bell tower", "bell tower"],
    )
    .await;
    let collations = |body: &Value| -> Vec<String> {
        body["spell_correction"]["collations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|collation| collation["query"].as_str().unwrap().to_string())
            .collect()
    };
    let search = |correction: Value| json!({"query": "bxll game", "spell_correction": correction});
    let correction = json!({"num_sug": 2, "max_collations": 2, "max_collation_tries": 2});
    for (confidence, expected) in [(0.0, vec!["ball game", "bell game"]), (1e9, vec![])] {
        let mut with_model = correction.clone();
        with_model["language_model"] = json!({"field": "body_lm", "confidence": confidence});
        let body = ok(&router, "POST", "/v1/search", search(with_model)).await;
        assert_eq!(collations(&body), expected, "{confidence}: {body}");
    }

    let mut wrong = Vec::new();
    for (path, body, part) in [
        (
            "/v1/search",
            search(json!({"readings": true})),
            "readings needs a language_model",
        ),
        (
            "/v1/search",
            search(json!({"readings": true, "language_model": {"field": "body_lm"}})),
            "records no readings",
        ),
        (
            "/v1/suggest_phrase",
            json!({"field": "body_lm", "text": "bxll game", "readings": true}),
            "records no readings",
        ),
    ] {
        let (status, response) = send(&router, "POST", path, body.clone()).await;
        let message = response["error"]["message"].as_str().unwrap_or("");
        if status != StatusCode::BAD_REQUEST || !message.contains(part) {
            wrong.push(format!("{path} {body}: {status} {response}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
