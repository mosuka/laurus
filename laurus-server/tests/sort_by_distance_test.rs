//! A sort by distance, and the distance of each hit, end to end over the
//! HTTP gateway (Issue #2143).
//!
//! The gateway forwards each call to the gRPC services, so these requests go
//! through both, over a gRPC connection on an ephemeral port. The JSON and
//! the protobuf forms are checked next to the code that reads them, in
//! `convert::sort`.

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

use laurus_server::config::DEFAULT_MAX_RESULT_WINDOW;
use laurus_server::config::EngineOptions;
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
        engine_options: EngineOptions::default(),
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

/// Send `body` as JSON to `uri` and return the status and the body's text.
async fn send(router: &Router, method: &str, uri: &str, body: Value) -> (StatusCode, String) {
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
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

/// Send `body`, assert a 200, and return the body's text.
async fn ok(router: &Router, method: &str, uri: &str, body: Value) -> String {
    let (status, text) = send(router, method, uri, body).await;
    assert_eq!(status, StatusCode::OK, "{method} {uri}: {text}");
    text
}

/// A gateway over an index of four documents that match `title:cafe`, in
/// this order by score: `b`, `c`, `d` and `a`. `position` puts `a`, `c` and
/// `b` 0, 1 and 2 meters from (-1, 0, 0), and `location` as many degrees
/// from latitude -1. `d` has no point.
async fn gateway_with_cafes(dir: &tempfile::TempDir) -> Router {
    let router = gateway(dir.path().join("idx")).await;
    ok(
        &router,
        "POST",
        "/v1/index",
        json!({"schema": {"fields": {
            "title": {"text": {}},
            "year": {"integer": {}},
            "location": {"geo": {}},
            "position": {"geo3d": {}},
            "vec": {"flat": {"dimension": 2}},
        }}}),
    )
    .await;
    for (id, title, year, at) in [
        ("a", "cafe one two three", 2022, Some(-1)),
        ("b", "cafe", 2020, Some(-3)),
        ("c", "cafe one", 2021, Some(-2)),
        ("d", "cafe one two", 2023, None),
    ] {
        let mut fields = json!({"title": title, "year": year, "vec": [1.0, 0.0]});
        if let Some(at) = at {
            fields["location"] = json!({"lat": at, "lon": 0});
            fields["position"] = json!({"x": at, "y": 0, "z": 0});
        }
        ok(
            &router,
            "PUT",
            &format!("/v1/documents/{id}"),
            json!({"fields": fields}),
        )
        .await;
    }
    ok(&router, "POST", "/v1/commit", json!({})).await;
    router
}

/// The id and the distance of each hit, `None` for a hit without the key.
fn hits<'a>(results: impl IntoIterator<Item = &'a Value>) -> Vec<(String, Option<f64>)> {
    results
        .into_iter()
        .map(|hit| {
            let distance = hit.get("distance").map(|d| d.as_f64().expect("a number"));
            (hit["id"].as_str().unwrap().to_string(), distance)
        })
        .collect()
}

async fn search(router: &Router, body: Value) -> Vec<(String, Option<f64>)> {
    let text = ok(router, "POST", "/v1/search", body).await;
    let body: Value = serde_json::from_str(&text).unwrap();
    hits(body["results"].as_array().unwrap())
}

fn expected(hits: &[(&str, Option<f64>)]) -> Vec<(String, Option<f64>)> {
    hits.iter().map(|(id, d)| (id.to_string(), *d)).collect()
}

/// A search for the cafes, sorted by `sort_by`.
fn sorted(sort_by: Value) -> Value {
    json!({"query": "title:cafe", "lexical_params": {"sort_by": sort_by}})
}

const NEAREST: [(&str, Option<f64>); 4] = [
    ("a", Some(0.0)),
    ("c", Some(1.0)),
    ("b", Some(2.0)),
    ("d", None),
];

/// A `sort_by` with a `center` orders the hits by distance in the order
/// asked for, and each carries its distance in meters, which one without a
/// point, last in both orders, has not.
#[tokio::test]
async fn a_search_is_sorted_by_distance() {
    let dir = tempfile::tempdir().unwrap();
    let router = gateway_with_cafes(&dir).await;
    let center = json!({"x": -1, "y": 0, "z": 0});

    let near = json!({"field": "position", "center": center});
    assert_eq!(search(&router, sorted(near)).await, expected(&NEAREST));
    let far = json!({"field": "position", "center": center, "order": "desc"});
    assert_eq!(
        search(&router, sorted(far)).await,
        expected(&[
            ("b", Some(2.0)),
            ("c", Some(1.0)),
            ("a", Some(0.0)),
            ("d", None)
        ])
    );

    let near = json!({"field": "location", "center": {"lat": -1, "lon": 0}});
    let found = search(&router, sorted(near)).await;
    let ids: Vec<&str> = found.iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(ids, ["a", "c", "b", "d"]);
    let degree = found[1].1.unwrap();
    assert!((degree - 111_194.9).abs() < 1.0, "{degree}");

    // A sort by a field's value returns no distance.
    assert_eq!(
        search(&router, sorted(json!({"field": "year"}))).await,
        expected(&[("b", None), ("c", None), ("a", None), ("d", None)])
    );
}

/// `distance` adds each hit's distance to a search of any kind, the
/// streamed and the batch ones included, and leaves its order alone.
#[tokio::test]
async fn a_search_returns_the_distance_it_asks_for() {
    let dir = tempfile::tempdir().unwrap();
    let router = gateway_with_cafes(&dir).await;
    let distance = json!({"field": "position", "center": {"x": -1, "y": 0, "z": 0}});
    let by_score = expected(&[
        ("b", Some(2.0)),
        ("c", Some(1.0)),
        ("d", None),
        ("a", Some(0.0)),
    ]);

    let lexical = json!({"query": "title:cafe", "distance": distance});
    assert_eq!(search(&router, lexical.clone()).await, by_score);

    let mut vector = search(
        &router,
        json!({
            "query_vectors": [{"vector": [1.0, 0.0], "fields": ["vec"]}],
            "distance": distance,
        }),
    )
    .await;
    vector.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(
        vector,
        expected(&[
            ("a", Some(0.0)),
            ("b", Some(2.0)),
            ("c", Some(1.0)),
            ("d", None)
        ])
    );

    let events = ok(&router, "POST", "/v1/search/stream", lexical.clone()).await;
    let events: Vec<Value> = events
        .lines()
        .filter_map(|line| line.strip_prefix("data:"))
        .filter_map(|data| serde_json::from_str(data).ok())
        .filter(|event: &Value| event.get("id").is_some())
        .collect();
    assert_eq!(hits(&events), by_score, "{events:?}");

    let near = json!({"field": "position", "center": {"x": -1, "y": 0, "z": 0}});
    let batch = json!({"queries": [lexical, sorted(near), {"query": "title:cafe"}]});
    let batch: Value =
        serde_json::from_str(&ok(&router, "POST", "/v1/search/batch", batch).await).unwrap();
    let batch: Vec<_> = batch["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|response| hits(response["results"].as_array().unwrap()))
        .collect();
    let plain = expected(&[("b", None), ("c", None), ("d", None), ("a", None)]);
    assert_eq!(batch, [by_score, expected(&NEAREST), plain]);
}

/// A search with a vector part takes no sort: the gateway used to drop the
/// `sort_by` of one without a `query`, and returned its hits by score.
/// None takes a field that it cannot sort by, a point field without a center,
/// nor a center out of range.
#[tokio::test]
async fn a_sort_the_engine_refuses_is_a_400() {
    let dir = tempfile::tempdir().unwrap();
    let router = gateway_with_cafes(&dir).await;
    let vectors = json!([{"vector": [1.0, 0.0], "fields": ["vec"]}]);
    let by_year = json!({"sort_by": {"field": "year"}});
    let near = json!({"sort_by": {"field": "location", "center": {"lat": 1, "lon": 2}}});
    let by_score = json!({"sort_by": {"field": ""}});

    let body = json!({"query_vectors": vectors, "lexical_params": by_score});
    assert_eq!(search(&router, body).await.len(), 4);

    let refused = "sort_by: cannot be combined with a vector query";
    for (body, expected) in [
        (
            json!({"query_vectors": vectors, "lexical_params": by_year}),
            refused,
        ),
        (
            json!({"query_vectors": vectors, "lexical_params": near}),
            refused,
        ),
        (
            json!({"query": "title:cafe", "query_vectors": vectors, "lexical_params": by_year}),
            refused,
        ),
        (
            sorted(json!({"field": "yaer", "order": "desc"})),
            "sort_by: unknown field 'yaer'",
        ),
        (
            sorted(json!({"field": "location"})),
            "sort_by: field 'location' holds points",
        ),
        (
            sorted(json!({"field": "location", "center": {"lat": 91, "lon": 0}})),
            "sort_by: center must be a latitude from -90 to 90",
        ),
        (
            json!({"query": "title:cafe", "distance": {"field": "location"}}),
            "distance: center must be an object",
        ),
        (
            json!({
                "query": "title:cafe",
                "distance": {"field": "year", "center": {"lat": 1, "lon": 2}},
            }),
            "distance: ",
        ),
    ] {
        for uri in ["/v1/search", "/v1/search/stream"] {
            let (status, text) = send(&router, "POST", uri, body.clone()).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{uri} {body}: {text}");
            assert!(text.contains(expected), "{uri} {body}: {text}");
        }
    }
}
