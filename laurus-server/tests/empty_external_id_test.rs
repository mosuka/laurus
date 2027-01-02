//! Issue #2160: the document calls refuse an empty external id. A document
//! stored under one could not be replaced, read or deleted by its id, and a
//! gRPC client that leaves the field unset sends one.

use std::path::PathBuf;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request as HttpRequest, StatusCode};
use serde_json::Value;
use tokio::sync::RwLock;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::transport::{Endpoint, Server};
use tonic::{Code, Request, Status};
use tower::ServiceExt;

use laurus::{Document, Schema, TextOption};
use laurus_server::config::EngineOptions;
use laurus_server::convert::{document as doc_convert, schema as schema_convert};
use laurus_server::gateway::{self, GatewayState};
use laurus_server::proto::laurus::v1::document_service_server::{
    DocumentService as _, DocumentServiceServer,
};
use laurus_server::proto::laurus::v1::index_service_server::IndexService as _;
use laurus_server::proto::laurus::v1::{
    self, AddDocumentRequest, AddDocumentsRequest, CreateIndexRequest, DeleteDocumentsRequest,
    DocumentEntry, GetDocumentsRequest, PutDocumentRequest, PutDocumentsRequest,
};
use laurus_server::service::document::DocumentService;
use laurus_server::service::index::IndexService;

const REASON: &str = "the external id of a document must not be empty";

/// The document service of a new index with a `title` text field.
async fn document_service(data_dir: PathBuf) -> DocumentService {
    let engine = Arc::new(RwLock::new(None));
    let schema = Schema::builder()
        .add_text_field("title", TextOption::default())
        .build();
    IndexService {
        engine: engine.clone(),
        data_dir,
        engine_options: EngineOptions::default(),
    }
    .create_index(Request::new(CreateIndexRequest {
        schema: Some(schema_convert::to_proto(&schema)),
    }))
    .await
    .unwrap();
    DocumentService { engine }
}

fn document() -> Option<v1::Document> {
    Some(doc_convert::to_proto(
        &Document::builder().add_text("title", "rust").build(),
    ))
}

/// A batch whose second document has an empty id.
fn documents() -> Vec<DocumentEntry> {
    ["a", ""]
        .map(|id| DocumentEntry {
            id: id.to_string(),
            document: document(),
        })
        .to_vec()
}

#[tokio::test]
async fn grpc_answers_invalid_argument() {
    let dir = tempfile::TempDir::new().unwrap();
    let service = document_service(dir.path().join("data")).await;
    let id = String::new;

    let answers: [(&str, Result<(), Status>); 6] = [
        (
            "PutDocument",
            service
                .put_document(Request::new(PutDocumentRequest {
                    id: id(),
                    document: document(),
                }))
                .await
                .map(drop),
        ),
        (
            "AddDocument",
            service
                .add_document(Request::new(AddDocumentRequest {
                    id: id(),
                    document: document(),
                }))
                .await
                .map(drop),
        ),
        (
            "PutDocuments",
            service
                .put_documents(Request::new(PutDocumentsRequest {
                    documents: documents(),
                }))
                .await
                .map(drop),
        ),
        (
            "AddDocuments",
            service
                .add_documents(Request::new(AddDocumentsRequest {
                    documents: documents(),
                }))
                .await
                .map(drop),
        ),
        (
            "GetDocuments",
            service
                .get_documents(Request::new(GetDocumentsRequest { id: id() }))
                .await
                .map(drop),
        ),
        (
            "DeleteDocuments",
            service
                .delete_documents(Request::new(DeleteDocumentsRequest { id: id() }))
                .await
                .map(drop),
        ),
    ];

    let wrong: Vec<_> = answers
        .iter()
        .filter(|(_, answer)| {
            !answer.as_ref().is_err_and(|status| {
                status.code() == Code::InvalidArgument && status.message().contains(REASON)
            })
        })
        .collect();
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Of the HTTP requests, only a bulk one can carry an empty id: the others
/// take it from the path.
#[tokio::test]
async fn http_answers_400_to_a_bulk_request() {
    let dir = tempfile::TempDir::new().unwrap();
    let service = document_service(dir.path().join("data")).await;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(
        Server::builder()
            .add_service(DocumentServiceServer::new(service))
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );
    let channel = Endpoint::from_shared(format!("http://{addr}"))
        .unwrap()
        .connect_lazy();
    let router = gateway::create_router(GatewayState::new(channel));

    for mode in ["put", "add"] {
        let request = HttpRequest::builder()
            .method("POST")
            .uri(format!("/v1/documents:bulk?mode={mode}"))
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"documents": [
                    {"id": "a", "fields": {"title": "rust"}},
                    {"id": "", "fields": {"title": "rust"}}
                ]}"#,
            ))
            .unwrap();
        let response = router.clone().oneshot(request).await.unwrap();
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(status, StatusCode::BAD_REQUEST, "mode={mode}: {body}");
        let message = body["error"]["message"].as_str().unwrap();
        assert!(
            message.contains("failed at doc 1") && message.contains(REASON),
            "mode={mode}: {message}"
        );
    }
}
