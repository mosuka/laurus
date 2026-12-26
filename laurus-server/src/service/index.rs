//! Index management gRPC service.
//!
//! Handles index creation, metadata retrieval, and schema inspection through
//! the `IndexService` gRPC trait.

use std::path::PathBuf;
use std::sync::Arc;

use tokio::sync::RwLock;
use tonic::{Request, Response, Status};

use laurus::{CommitPolicy, Engine, QueryLimits, UpdateFieldOptions, WalSyncPolicy};

use crate::context;
use crate::convert::{error, schema as schema_convert};
use crate::proto::laurus::v1::{
    AddFieldRequest, AddFieldResponse, CreateIndexRequest, CreateIndexResponse, DeleteFieldRequest,
    DeleteFieldResponse, GetIndexRequest, GetIndexResponse, GetSchemaRequest, GetSchemaResponse,
    UpdateFieldRequest, UpdateFieldResponse, VectorFieldStats,
    index_service_server::IndexService as IndexServiceTrait,
};

/// gRPC IndexService implementation.
#[derive(Clone)]
pub struct IndexService {
    /// Shared, mutable reference to the current search engine instance.
    /// `None` when no index has been created yet.
    pub engine: Arc<RwLock<Option<Engine>>>,
    /// Filesystem path where the index data is persisted.
    pub data_dir: PathBuf,
    /// WAL durability policy applied to indices created via this service.
    pub wal_policy: WalSyncPolicy,
    /// Auto-commit policy applied to indices created via this service.
    pub commit_policy: CommitPolicy,
    /// Limits on one search or suggest request (Issue #1965), applied to
    /// indices created via this service.
    pub query_limits: QueryLimits,
}

#[tonic::async_trait]
impl IndexServiceTrait for IndexService {
    /// Creates a new index with the given schema. Fails if an index already exists.
    async fn create_index(
        &self,
        request: Request<CreateIndexRequest>,
    ) -> Result<Response<CreateIndexResponse>, Status> {
        let req = request.into_inner();
        let proto_schema = req
            .schema
            .as_ref()
            .ok_or_else(|| Status::invalid_argument("schema is required"))?;
        let schema = schema_convert::from_proto(proto_schema).map_err(Status::invalid_argument)?;
        // Before the data directory is looked at or written to.
        schema.validate_for_create().map_err(error::to_status)?;

        let mut guard = self.engine.write().await;
        if guard.is_some() {
            return Err(Status::already_exists("Index already exists"));
        }
        // A store/ left without schema.toml would be opened as the new
        // index's storage and serve its documents (Issue #1560). Checked
        // here too, before `context::create_index` takes the directory's
        // lock.
        laurus::index_dir::check_no_leftover_store(&self.data_dir)
            .map_err(error::index_dir_to_status)?;

        // An index another process created or is creating (Issue #1665) is
        // ALREADY_EXISTS, as one this server loaded is above. A schema the
        // engine cannot be built from is classified by its error, as
        // AddField does (Issue #1730).
        let engine = context::create_index(
            &self.data_dir,
            &schema,
            self.wal_policy,
            self.commit_policy,
            self.query_limits,
        )
        .await
        .map_err(error::index_dir_to_status)?;
        *guard = Some(engine);

        tracing::info!("Index created at {}", self.data_dir.display());
        Ok(Response::new(CreateIndexResponse {}))
    }

    /// Returns index-level statistics such as document count and per-field vector stats.
    async fn get_index(
        &self,
        _request: Request<GetIndexRequest>,
    ) -> Result<Response<GetIndexResponse>, Status> {
        let guard = self.engine.read().await;
        let engine = guard
            .as_ref()
            .ok_or_else(|| Status::failed_precondition("No index is open"))?;

        let stats = engine.stats().map_err(error::to_status)?;

        let vector_fields = stats
            .vector_fields
            .iter()
            .map(|(name, fs)| {
                (
                    name.clone(),
                    VectorFieldStats {
                        vector_count: fs.vector_count as u64,
                        dimension: fs.dimension as u64,
                    },
                )
            })
            .collect();

        Ok(Response::new(GetIndexResponse {
            document_count: stats.document_count,
            vector_fields,
        }))
    }

    /// Returns the schema definition of the current index.
    /// Returns the schema of the open index, read from its `schema.toml`.
    ///
    /// With no index open it answers `FAILED_PRECONDITION`, as the other
    /// calls that need an index do, also when another process has since
    /// written a `schema.toml` into the data directory (Issue #1724). The
    /// read lock is held while the file is read, so that a `CreateIndex`,
    /// which takes the write lock, has either not begun or finished; a field
    /// change replaces the file atomically (Issue #1587). A `schema.toml`
    /// the open index can no longer read is `INTERNAL`.
    async fn get_schema(
        &self,
        _request: Request<GetSchemaRequest>,
    ) -> Result<Response<GetSchemaResponse>, Status> {
        let guard = self.engine.read().await;
        if guard.is_none() {
            return Err(Status::failed_precondition("No index is open"));
        }
        let schema = context::read_schema(&self.data_dir).map_err(error::anyhow_to_status)?;
        drop(guard);
        let proto_schema = schema_convert::to_proto(&schema);
        Ok(Response::new(GetSchemaResponse {
            schema: Some(proto_schema),
        }))
    }

    /// Dynamically adds a new field to the current index and persists the updated schema.
    async fn add_field(
        &self,
        request: Request<AddFieldRequest>,
    ) -> Result<Response<AddFieldResponse>, Status> {
        let req = request.into_inner();
        let name = req.name;
        if name.is_empty() {
            return Err(Status::invalid_argument("field name is required"));
        }
        let proto_field_option = req
            .field_option
            .as_ref()
            .ok_or_else(|| Status::invalid_argument("field_option is required"))?;
        let field_option = schema_convert::field_option_from_proto(proto_field_option)
            .map_err(Status::invalid_argument)?;

        let guard = self.engine.read().await;
        let engine = guard
            .as_ref()
            .ok_or_else(|| Status::failed_precondition("No index is open"))?;

        let updated_schema = engine
            .add_field(&name, field_option)
            .await
            .map_err(error::to_status)?;

        tracing::info!("Field '{}' added to index", name);
        let proto_schema = schema_convert::to_proto(&updated_schema);
        Ok(Response::new(AddFieldResponse {
            schema: Some(proto_schema),
        }))
    }

    /// Removes a field from the current index schema and persists the updated schema.
    async fn delete_field(
        &self,
        request: Request<DeleteFieldRequest>,
    ) -> Result<Response<DeleteFieldResponse>, Status> {
        let req = request.into_inner();
        let name = req.name;
        if name.is_empty() {
            return Err(Status::invalid_argument("field name is required"));
        }

        let guard = self.engine.read().await;
        let engine = guard
            .as_ref()
            .ok_or_else(|| Status::failed_precondition("No index is open"))?;

        let updated_schema = engine.delete_field(&name).await.map_err(error::to_status)?;

        tracing::info!("Field '{}' deleted from index", name);
        let proto_schema = schema_convert::to_proto(&updated_schema);
        Ok(Response::new(DeleteFieldResponse {
            schema: Some(proto_schema),
        }))
    }

    /// Changes an existing field's type/options, optionally rebuilding or
    /// discarding its on-disk data, and persists the updated schema.
    async fn update_field(
        &self,
        request: Request<UpdateFieldRequest>,
    ) -> Result<Response<UpdateFieldResponse>, Status> {
        let req = request.into_inner();
        let name = req.name;
        if name.is_empty() {
            return Err(Status::invalid_argument("field name is required"));
        }
        let proto_field_option = req
            .field_option
            .as_ref()
            .ok_or_else(|| Status::invalid_argument("field_option is required"))?;
        let field_option = schema_convert::field_option_from_proto(proto_field_option)
            .map_err(Status::invalid_argument)?;

        let guard = self.engine.read().await;
        let engine = guard
            .as_ref()
            .ok_or_else(|| Status::failed_precondition("No index is open"))?;

        let outcome = engine
            .update_field(
                &name,
                field_option,
                UpdateFieldOptions {
                    reindex: req.reindex,
                    dry_run: req.dry_run,
                },
            )
            .await
            .map_err(error::to_status)?;

        // A dry run changes nothing, so it is not logged as an update (Issue
        // #1512); the wording is the CLI's for the same outcome.
        if req.dry_run {
            tracing::info!(
                "Dry run: change to field '{}' classified as {:?}. Nothing was applied.",
                name,
                outcome.classification
            );
        } else {
            tracing::info!(
                "Field '{}' updated (classification: {:?})",
                name,
                outcome.classification
            );
        }
        let proto_schema = schema_convert::to_proto(&outcome.schema);
        Ok(Response::new(UpdateFieldResponse {
            classification: schema_convert::field_change_kind_to_proto(outcome.classification)
                as i32,
            schema: Some(proto_schema),
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::proto::laurus::v1;
    use laurus::Schema;

    /// An `IndexService` over a fresh index created from `schema_toml`. The
    /// returned directory must outlive the service.
    async fn service_with_index(schema_toml: &str) -> (tempfile::TempDir, IndexService) {
        let dir = tempfile::tempdir().unwrap();
        let service = IndexService {
            engine: Arc::new(RwLock::new(None)),
            data_dir: dir.path().join("data"),
            wal_policy: WalSyncPolicy::PerRecord,
            commit_policy: CommitPolicy::Manual,
            query_limits: laurus::QueryLimits::default(),
        };
        let schema = Schema::from_toml(schema_toml).unwrap();
        service
            .create_index(Request::new(CreateIndexRequest {
                schema: Some(schema_convert::to_proto(&schema)),
            }))
            .await
            .unwrap();
        (dir, service)
    }

    /// An `IndexService` with no index loaded, over `data_dir`.
    fn service_without_index(data_dir: &std::path::Path) -> IndexService {
        IndexService {
            engine: Arc::new(RwLock::new(None)),
            data_dir: data_dir.to_path_buf(),
            wal_policy: WalSyncPolicy::PerRecord,
            commit_policy: CommitPolicy::Manual,
            query_limits: laurus::QueryLimits::default(),
        }
    }

    fn create_request() -> Request<CreateIndexRequest> {
        Request::new(CreateIndexRequest {
            schema: Some(schema_convert::to_proto(&Schema::new())),
        })
    }

    /// Issue #1665: a `CreateIndex` while another process holds the data
    /// directory (here, a claim taken in this process, which the lock
    /// excludes the same way) is `ALREADY_EXISTS` and writes nothing.
    #[tokio::test]
    async fn create_index_while_another_process_creates_it_is_already_exists() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        let service = service_without_index(&data_dir);
        let other = laurus::index_dir::IndexDirClaim::acquire_for_create(&data_dir).unwrap();

        let status = service.create_index(create_request()).await.unwrap_err();

        assert!(!data_dir.join("schema.toml").exists());
        assert!(service.engine.read().await.is_none());
        drop(other);
        assert_eq!(status.code(), tonic::Code::AlreadyExists, "{status:?}");
    }

    /// Issue #1665: a `CreateIndex` over an index another process created is
    /// `ALREADY_EXISTS`, as over one this server loaded, not `INTERNAL`.
    #[tokio::test]
    async fn create_index_over_an_index_created_elsewhere_is_already_exists() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        let engine = context::create_index(
            &data_dir,
            &Schema::new(),
            WalSyncPolicy::PerRecord,
            CommitPolicy::Manual,
            laurus::QueryLimits::default(),
        )
        .await
        .unwrap();
        drop(engine);
        let service = service_without_index(&data_dir);

        let status = service.create_index(create_request()).await.unwrap_err();

        assert_eq!(status.code(), tonic::Code::AlreadyExists, "{status:?}");
    }

    /// Issue #1724: with no index open, `GetSchema` answers as the other
    /// calls that need an index do, also after another process wrote a
    /// `schema.toml` into the data directory. It used to answer `INTERNAL`
    /// with the OS error named twice, and then the other process's schema.
    #[tokio::test]
    async fn get_schema_with_no_open_index_is_failed_precondition() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        let service = service_without_index(&data_dir);
        let get_schema = || service.get_schema(Request::new(GetSchemaRequest {}));

        let status = get_schema().await.unwrap_err();
        assert_eq!(status.code(), tonic::Code::FailedPrecondition, "{status:?}");
        assert_eq!(status.message(), "No index is open");

        // Another process creates an index in the data directory.
        let engine = context::create_index(
            &data_dir,
            &Schema::new(),
            WalSyncPolicy::PerRecord,
            CommitPolicy::Manual,
            laurus::QueryLimits::default(),
        )
        .await
        .unwrap();
        drop(engine);
        assert!(data_dir.join("schema.toml").exists());
        let status = get_schema().await.unwrap_err();
        assert_eq!(status.code(), tonic::Code::FailedPrecondition, "{status:?}");
        assert_eq!(status.message(), "No index is open");
    }

    /// Issue #1724: the schema of the open index is read from its
    /// `schema.toml`; one it can no longer read is `INTERNAL`, naming the
    /// file and the OS error once.
    #[tokio::test]
    async fn get_schema_of_an_open_index_reads_its_schema_toml() {
        let (dir, service) = service_with_index("[fields.body.Text]\n").await;
        assert!(schema_of(&service).await.fields.contains_key("body"));

        let schema_path = dir.path().join("data").join("schema.toml");
        std::fs::remove_file(&schema_path).unwrap();
        let status = service
            .get_schema(Request::new(GetSchemaRequest {}))
            .await
            .unwrap_err();
        assert_eq!(status.code(), tonic::Code::Internal, "{status:?}");
        let message = status.message();
        assert!(
            message.contains(&schema_path.display().to_string()),
            "{message}"
        );
        assert_eq!(message.matches("os error").count(), 1, "{message}");
    }

    /// Issue #1726: a `CreateIndex` whose analyzer cannot be built says why
    /// once. The message is the whole chain of causes, and the regular
    /// expression's error was in it twice.
    #[tokio::test]
    async fn create_index_names_a_malformed_regex_once() {
        let dir = tempfile::tempdir().unwrap();
        let service = service_without_index(&dir.path().join("data"));
        let schema = Schema::from_toml(
            r#"
            [analyzers.a]
            char_filters = [{ type = "pattern_replace", pattern = "(", replacement = "" }]
            tokenizer = { type = "whitespace" }

            [fields.body.Text]
            analyzer = "a"
            "#,
        )
        .unwrap();

        let status = service
            .create_index(Request::new(CreateIndexRequest {
                schema: Some(schema_convert::to_proto(&schema)),
            }))
            .await
            .unwrap_err();

        let message = status.message();
        assert_eq!(message.matches("unclosed group").count(), 1, "{message}");
    }

    /// Issue #1726: an `AddField` that cannot write `schema.toml` says why.
    /// The message used to end at `Failed to write schema file`.
    #[tokio::test]
    async fn add_field_says_why_it_cannot_write_schema_toml() {
        let (dir, service) = service_with_index("[fields.body.Text]\n").await;
        let data_dir = dir.path().join("data");
        // The temporary file that replaces schema.toml cannot be created.
        std::fs::create_dir(data_dir.join(laurus::index_dir::SCHEMA_TMP_FILE)).unwrap();
        let schema = Schema::from_toml("[fields.n.Integer]\n").unwrap();
        let field_option = schema_convert::to_proto(&schema).fields.remove("n");
        assert!(field_option.is_some());

        let status = service
            .add_field(Request::new(AddFieldRequest {
                name: "n".to_string(),
                field_option,
            }))
            .await
            .unwrap_err();

        let message = status.message();
        let schema_path = data_dir.join("schema.toml").display().to_string();
        assert!(
            message.starts_with(&format!(
                "Anyhow error: Failed to write schema file: {schema_path}: "
            )),
            "{message}"
        );
        assert_eq!(message.matches("os error").count(), 1, "{message}");
    }

    /// Issue #2070: while `schema.toml` lacks a field, as it could not be
    /// written, no document is taken. The next put after that writes it. The
    /// put used to succeed, and the field was gone after a restart.
    #[tokio::test]
    async fn a_put_writes_the_schema_toml_that_add_field_could_not() {
        let (dir, service) = service_with_index("[fields.body.Text]\n").await;
        let data_dir = dir.path().join("data");
        // The temporary file that replaces schema.toml cannot be created.
        let blocked = data_dir.join(laurus::index_dir::SCHEMA_TMP_FILE);
        std::fs::create_dir(&blocked).unwrap();
        let guard = service.engine.read().await;
        let engine = guard.as_ref().unwrap();
        let put = || {
            let doc = laurus::Document::builder().add_integer("n", 1).build();
            engine.put_document("a", doc)
        };
        let integer = laurus::FieldOption::Integer(Default::default());
        let unsaved = |result: laurus::Result<()>, what: &str| {
            let error = result.expect_err(what).to_string();
            assert!(error.contains("Failed to write schema file"), "{error}");
        };
        unsaved(
            engine.add_field("n", integer).await.map(|_| ()),
            "add_field",
        );
        unsaved(put().await, "put");
        unsaved(engine.commit().await, "commit");
        assert!(engine.get_documents("a").await.unwrap().is_empty());
        let has_n = || {
            let schema = context::read_schema(&data_dir).unwrap();
            schema.fields.contains_key("n")
        };
        assert!(!has_n());

        std::fs::remove_dir(&blocked).unwrap();
        put().await.unwrap();
        assert!(has_n());
        engine.commit().await.unwrap();
    }

    /// Issue #1730: a schema the engine cannot be built from is classified
    /// by its error, and `CreateIndex` classifies it as `AddField` does.
    /// `CreateIndex` used to answer `INTERNAL` to each of these, and
    /// `AddField` to the malformed regular expressions, n-gram sizes and
    /// mode. Neither leaves anything behind.
    #[tokio::test]
    async fn create_index_and_add_field_classify_a_rejected_field_alike() {
        use tonic::Code::{Internal, InvalidArgument};

        const TEXT: &str = "[fields.body.Text]\nanalyzer = \"a\"\n";
        let analyzer = |component: &str| format!("[analyzers.a]\n{component}\n");
        let whitespace = "tokenizer = { type = \"whitespace\" }";
        // The definitions the schema holds, the field, the code of both
        // calls, and what both messages say.
        let cases = [
            (
                String::new(),
                TEXT,
                InvalidArgument,
                "for field 'body': Unknown analyzer 'a'",
            ),
            (
                analyzer(&format!(
                    "{whitespace}\nchar_filters = [{{ type = \"unicode_normalization\", form = \"nfx\" }}]"
                )),
                TEXT,
                InvalidArgument,
                "for field 'body': Unknown normalization form: nfx",
            ),
            (
                analyzer(&format!(
                    "{whitespace}\ntoken_filters = [{{ type = \"stem\", stem_type = \"nope\" }}]"
                )),
                TEXT,
                InvalidArgument,
                "for field 'body': Unknown stemmer type: nope",
            ),
            (
                analyzer("tokenizer = { type = \"regex\", pattern = \"(\" }"),
                TEXT,
                InvalidArgument,
                "for field 'body': Invalid regex pattern: ",
            ),
            (
                analyzer(&format!(
                    "{whitespace}\nchar_filters = [{{ type = \"pattern_replace\", pattern = \"(\", replacement = \"\" }}]"
                )),
                TEXT,
                InvalidArgument,
                "for field 'body': Invalid regex pattern: ",
            ),
            (
                analyzer("tokenizer = { type = \"ngram\", min_gram = 3, max_gram = 2 }"),
                TEXT,
                InvalidArgument,
                "for field 'body': max_gram (2) must be >= min_gram (3)",
            ),
            (
                analyzer(
                    "tokenizer = { type = \"lindera\", mode = \"nope\", dict = \"/nonexistent\" }",
                ),
                TEXT,
                InvalidArgument,
                "for field 'body': Invalid mode 'nope': ",
            ),
            (
                String::new(),
                "[fields.body.Hnsw]\ndimension = 4\nembedder = \"nope\"\n",
                InvalidArgument,
                "Unknown embedder 'nope' for field 'body'",
            ),
            (
                "[embedders.c]\ntype = \"candle_colbert\"\nmodel = \"m\"\n".to_string(),
                "[fields.body.Hnsw]\ndimension = 4\nembedder = \"c\"\n",
                InvalidArgument,
                "but field 'body' holds one vector per document",
            ),
            // Not the caller's mistake (Issue #1253).
            (
                analyzer(
                    "tokenizer = { type = \"lindera\", mode = \"normal\", dict = \"/nonexistent\" }",
                ),
                TEXT,
                Internal,
                "for field 'body': Failed to load dictionary: ",
            ),
        ];

        let mut wrong = Vec::new();
        for (definitions, field, code, says) in cases {
            let mut check = |call: &str, status: Status| {
                if status.code() != code || !status.message().contains(says) {
                    wrong.push(format!("{call} of {definitions}{field}: {status:?}"));
                }
            };
            let proto = schema_convert::to_proto(
                &Schema::from_toml(&format!("{definitions}{field}")).unwrap(),
            );

            let dir = tempfile::tempdir().unwrap();
            let data_dir = dir.path().join("data");
            let service = service_without_index(&data_dir);
            let created = service
                .create_index(Request::new(CreateIndexRequest {
                    schema: Some(proto.clone()),
                }))
                .await;
            check("CreateIndex", created.unwrap_err());
            assert!(!data_dir.exists(), "a failed create must leave nothing");
            assert!(service.engine.read().await.is_none());

            let (_dir, service) =
                service_with_index(&format!("{definitions}[fields.title.Text]\n")).await;
            let added = service
                .add_field(Request::new(AddFieldRequest {
                    name: "body".to_string(),
                    field_option: proto.fields.get("body").cloned(),
                }))
                .await;
            check("AddField", added.unwrap_err());
            assert!(!schema_of(&service).await.fields.contains_key("body"));
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// The schema `GetSchema` returns, which is read back from disk.
    async fn schema_of(service: &IndexService) -> v1::Schema {
        service
            .get_schema(Request::new(GetSchemaRequest {}))
            .await
            .unwrap()
            .into_inner()
            .schema
            .unwrap()
    }

    /// The proto option of an HNSW field whose quantizer carries the raw
    /// `method` value, which may be one this build does not know.
    fn hnsw_with_quantizer_method(method: i32) -> v1::FieldOption {
        v1::FieldOption {
            option: Some(v1::field_option::Option::Hnsw(v1::HnswOption {
                dimension: 8,
                quantizer: Some(v1::QuantizationConfig {
                    method,
                    subvector_count: 4,
                }),
                ..Default::default()
            })),
        }
    }

    /// Issue #1310: CreateIndex rejects an `[analyzers.*]` entry named after
    /// a built-in analyzer as InvalidArgument, and writes nothing.
    #[tokio::test]
    async fn create_index_rejects_reserved_analyzer_name() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        let service = IndexService {
            engine: Arc::new(RwLock::new(None)),
            data_dir: data_dir.clone(),
            wal_policy: WalSyncPolicy::PerRecord,
            commit_policy: CommitPolicy::Manual,
            query_limits: laurus::QueryLimits::default(),
        };
        let schema = Schema::from_toml(
            r#"
            [analyzers.standard]
            tokenizer = { type = "whitespace" }

            [fields.body.Text]
            analyzer = "standard"
            "#,
        )
        .unwrap();

        let status = service
            .create_index(Request::new(CreateIndexRequest {
                schema: Some(schema_convert::to_proto(&schema)),
            }))
            .await
            .unwrap_err();

        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert!(
            status
                .message()
                .contains("Analyzer name 'standard' is reserved for a built-in analyzer"),
            "got: {}",
            status.message()
        );
        assert!(!data_dir.exists(), "a rejected create must write nothing");
        assert!(service.engine.read().await.is_none());
    }

    /// Issue #1560: CreateIndex over a `store/` left without `schema.toml`
    /// fails with FailedPrecondition instead of serving the store's
    /// documents, writes nothing, and keeps the store: restoring
    /// `schema.toml` opens its document again.
    #[tokio::test]
    async fn create_index_rejects_a_leftover_store() {
        const SCHEMA_TOML: &str = "[fields.title.Text]\nindexed = true\nstored = true\n";
        let (dir, service) = service_with_index(SCHEMA_TOML).await;
        let data_dir = dir.path().join("data");
        {
            let guard = service.engine.read().await;
            let engine = guard.as_ref().unwrap();
            engine
                .put_document(
                    "old",
                    laurus::Document::builder()
                        .add_text("title", "hello")
                        .build(),
                )
                .await
                .unwrap();
            engine.commit().await.unwrap();
        }
        *service.engine.write().await = None;
        let schema_toml = std::fs::read_to_string(data_dir.join("schema.toml")).unwrap();
        std::fs::remove_file(data_dir.join("schema.toml")).unwrap();

        let status = service
            .create_index(Request::new(CreateIndexRequest {
                schema: Some(schema_convert::to_proto(
                    &Schema::from_toml(SCHEMA_TOML).unwrap(),
                )),
            }))
            .await
            .unwrap_err();

        assert_eq!(status.code(), tonic::Code::FailedPrecondition);
        assert!(
            status
                .message()
                .contains("has no schema.toml but has a store/"),
            "got: {}",
            status.message()
        );
        assert!(service.engine.read().await.is_none());
        assert!(
            !data_dir.join("schema.toml").exists(),
            "a refused create must write nothing"
        );

        std::fs::write(data_dir.join("schema.toml"), schema_toml).unwrap();
        let engine = context::open_index(
            &data_dir,
            WalSyncPolicy::PerRecord,
            CommitPolicy::Manual,
            laurus::QueryLimits::default(),
        )
        .await
        .unwrap();
        assert_eq!(
            engine.get_documents("old").await.unwrap().len(),
            1,
            "the leftover store/ must keep its document"
        );
    }

    /// Issue #1329: CreateIndex rejects a `_`-prefixed field other than
    /// `_id` as InvalidArgument, and writes nothing.
    #[tokio::test]
    async fn create_index_rejects_reserved_field_name() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        let service = IndexService {
            engine: Arc::new(RwLock::new(None)),
            data_dir: data_dir.clone(),
            wal_policy: WalSyncPolicy::PerRecord,
            commit_policy: CommitPolicy::Manual,
            query_limits: laurus::QueryLimits::default(),
        };
        let schema = Schema::from_toml(
            r#"
            [fields._secret.Text]
            "#,
        )
        .unwrap();

        let status = service
            .create_index(Request::new(CreateIndexRequest {
                schema: Some(schema_convert::to_proto(&schema)),
            }))
            .await
            .unwrap_err();

        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert!(
            status
                .message()
                .contains("Field name '_secret' is reserved"),
            "got: {}",
            status.message()
        );
        assert!(!data_dir.exists(), "a rejected create must write nothing");
        assert!(service.engine.read().await.is_none());
    }

    /// Issue #2007: CreateIndex rejects a field name holding `:` as
    /// InvalidArgument, and writes nothing.
    #[tokio::test]
    async fn create_index_rejects_a_field_name_holding_a_colon() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        let service = IndexService {
            engine: Arc::new(RwLock::new(None)),
            data_dir: data_dir.clone(),
            wal_policy: WalSyncPolicy::PerRecord,
            commit_policy: CommitPolicy::Manual,
            query_limits: laurus::QueryLimits::default(),
        };
        let schema = Schema::from_toml(
            r#"
            [fields.a.Text]
            [fields."a:b".Text]
            "#,
        )
        .unwrap();

        let status = service
            .create_index(Request::new(CreateIndexRequest {
                schema: Some(schema_convert::to_proto(&schema)),
            }))
            .await
            .unwrap_err();

        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert!(
            status.message().contains(
                "Field name 'a:b' is invalid: ':' separates a field from its terms in the index"
            ) && !status.message().contains("rebuild"),
            "got: {}",
            status.message()
        );
        assert!(!data_dir.exists(), "a rejected create must write nothing");
        assert!(service.engine.read().await.is_none());
    }

    /// Issue #2007: AddField rejects a name holding `:` as InvalidArgument
    /// and leaves the schema as it was.
    #[tokio::test]
    async fn add_field_rejects_a_name_holding_a_colon() {
        let (_dir, service) = service_with_index(
            r#"
            [fields.a.Text]
            "#,
        )
        .await;
        let before = schema_of(&service).await;

        let status = service
            .add_field(Request::new(AddFieldRequest {
                name: "a:b".to_string(),
                field_option: Some(schema_convert::field_option_to_proto(
                    &laurus::FieldOption::Text(laurus::TextOption::default()),
                )),
            }))
            .await
            .unwrap_err();

        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert!(
            status.message().contains("Field name 'a:b' is invalid"),
            "got: {}",
            status.message()
        );
        assert_eq!(schema_of(&service).await, before);
    }

    /// Issue #1457: CreateIndex rejects a Flat field with a product
    /// quantizer as InvalidArgument, and writes nothing.
    #[tokio::test]
    async fn create_index_rejects_product_quantization_on_flat() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        let service = IndexService {
            engine: Arc::new(RwLock::new(None)),
            data_dir: data_dir.clone(),
            wal_policy: WalSyncPolicy::PerRecord,
            commit_policy: CommitPolicy::Manual,
            query_limits: laurus::QueryLimits::default(),
        };
        let schema = Schema::from_toml(
            r#"
            [fields.vec.Flat]
            dimension = 8

            [fields.vec.Flat.quantizer.ProductQuantization]
            subvector_count = 4
            "#,
        )
        .unwrap();

        let status = service
            .create_index(Request::new(CreateIndexRequest {
                schema: Some(schema_convert::to_proto(&schema)),
            }))
            .await
            .unwrap_err();

        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert!(
            status
                .message()
                .contains("field 'vec': Flat does not support quantizer ProductQuantization"),
            "got: {}",
            status.message()
        );
        assert!(!data_dir.exists(), "a rejected create must write nothing");
        assert!(service.engine.read().await.is_none());
    }

    /// Issue #1459: CreateIndex rejects a quantizer method this server does
    /// not know as InvalidArgument, instead of storing the field as
    /// Scalar8Bit, and writes nothing.
    #[tokio::test]
    async fn create_index_rejects_unknown_quantization_method() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        let service = IndexService {
            engine: Arc::new(RwLock::new(None)),
            data_dir: data_dir.clone(),
            wal_policy: WalSyncPolicy::PerRecord,
            commit_policy: CommitPolicy::Manual,
            query_limits: laurus::QueryLimits::default(),
        };

        let status = service
            .create_index(Request::new(CreateIndexRequest {
                schema: Some(v1::Schema {
                    fields: HashMap::from([("vec".to_string(), hnsw_with_quantizer_method(99))]),
                    ..Default::default()
                }),
            }))
            .await
            .unwrap_err();

        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert_eq!(
            status.message(),
            "Field 'vec': unknown quantization method 99"
        );
        assert!(!data_dir.exists(), "a rejected create must write nothing");
        assert!(service.engine.read().await.is_none());
    }

    /// Issue #1459: AddField rejects a quantizer method this server does not
    /// know as InvalidArgument and leaves the schema as it was.
    #[tokio::test]
    async fn add_field_rejects_unknown_quantization_method() {
        let (_dir, service) = service_with_index(
            r#"
            [fields.body.Text]
            "#,
        )
        .await;
        let before = schema_of(&service).await;

        let status = service
            .add_field(Request::new(AddFieldRequest {
                name: "vec".to_string(),
                field_option: Some(hnsw_with_quantizer_method(99)),
            }))
            .await
            .unwrap_err();

        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert_eq!(status.message(), "unknown quantization method 99");
        assert_eq!(schema_of(&service).await, before);
    }

    /// Issue #1459: UpdateField rejects a quantizer method this server does
    /// not know as InvalidArgument and leaves the field as it was.
    #[tokio::test]
    async fn update_field_rejects_unknown_quantization_method() {
        let (_dir, service) = service_with_index(
            r#"
            [fields.vec.Hnsw]
            dimension = 8
            "#,
        )
        .await;
        let before = schema_of(&service).await;

        let status = service
            .update_field(Request::new(UpdateFieldRequest {
                name: "vec".to_string(),
                field_option: Some(hnsw_with_quantizer_method(99)),
                reindex: true,
                dry_run: false,
            }))
            .await
            .unwrap_err();

        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert_eq!(status.message(), "unknown quantization method 99");
        assert_eq!(schema_of(&service).await, before);
    }

    /// Issue #1459: a server built without `pq-fastscan` rejects a FastScan
    /// quantizer as InvalidArgument, as the proto comment says, instead of
    /// adding the field as Scalar8Bit.
    #[cfg(not(feature = "pq-fastscan"))]
    #[tokio::test]
    async fn add_field_rejects_fastscan_without_the_feature() {
        let (_dir, service) = service_with_index(
            r#"
            [fields.body.Text]
            "#,
        )
        .await;
        let before = schema_of(&service).await;

        let status = service
            .add_field(Request::new(AddFieldRequest {
                name: "vec".to_string(),
                field_option: Some(hnsw_with_quantizer_method(
                    v1::QuantizationMethod::ProductQuantizationFastscan as i32,
                )),
            }))
            .await
            .unwrap_err();

        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert!(
            status.message().contains("`pq-fastscan` feature"),
            "got: {}",
            status.message()
        );
        assert_eq!(schema_of(&service).await, before);
    }

    /// Proto field options that each carry a value this build does not know
    /// in one field-level enum (Issue #1473), paired with the error they get:
    /// a distance and a rerank storage kind on an HNSW field, and a storage
    /// on a multi-vector field.
    fn options_with_unknown_enum_values() -> [(v1::FieldOption, &'static str); 3] {
        use v1::field_option::Option as Opt;
        [
            (
                Opt::Hnsw(v1::HnswOption {
                    dimension: 8,
                    distance: 99,
                    ..Default::default()
                }),
                "unknown distance metric 99",
            ),
            (
                Opt::Hnsw(v1::HnswOption {
                    dimension: 8,
                    rerank_storage: Some(99),
                    ..Default::default()
                }),
                "unknown rerank storage kind 99",
            ),
            (
                Opt::MultiVector(v1::MultiVectorOption {
                    dimension: 8,
                    storage: Some(99),
                    ..Default::default()
                }),
                "unknown multi-vector storage 99",
            ),
        ]
        .map(|(option, message)| {
            (
                v1::FieldOption {
                    option: Some(option),
                },
                message,
            )
        })
    }

    /// Issue #1473: CreateIndex rejects a distance, rerank storage kind,
    /// multi-vector storage or dynamic field policy this server does not
    /// know as InvalidArgument, instead of using the default, and writes
    /// nothing.
    #[tokio::test]
    async fn create_index_rejects_unknown_enum_values() {
        let mut cases: Vec<(v1::Schema, String)> = options_with_unknown_enum_values()
            .into_iter()
            .map(|(option, message)| {
                (
                    v1::Schema {
                        fields: HashMap::from([("vec".to_string(), option)]),
                        ..Default::default()
                    },
                    format!("Field 'vec': {message}"),
                )
            })
            .collect();
        let mut schema =
            schema_convert::to_proto(&Schema::from_toml("[fields.body.Text]").unwrap());
        schema.dynamic_field_policy = 99;
        cases.push((schema, "unknown dynamic field policy 99".to_string()));

        for (schema, message) in cases {
            let dir = tempfile::tempdir().unwrap();
            let data_dir = dir.path().join("data");
            let service = IndexService {
                engine: Arc::new(RwLock::new(None)),
                data_dir: data_dir.clone(),
                wal_policy: WalSyncPolicy::PerRecord,
                commit_policy: CommitPolicy::Manual,
                query_limits: laurus::QueryLimits::default(),
            };

            let status = service
                .create_index(Request::new(CreateIndexRequest {
                    schema: Some(schema),
                }))
                .await
                .unwrap_err();

            assert_eq!(status.code(), tonic::Code::InvalidArgument, "{message}");
            assert_eq!(status.message(), message);
            assert!(
                !data_dir.exists(),
                "a rejected create must write nothing: {message}"
            );
            assert!(service.engine.read().await.is_none(), "{message}");
        }
    }

    /// Issue #1473: AddField rejects a distance, rerank storage kind or
    /// multi-vector storage this server does not know as InvalidArgument and
    /// leaves the schema as it was.
    #[tokio::test]
    async fn add_field_rejects_unknown_enum_values() {
        let (_dir, service) = service_with_index(
            r#"
            [fields.body.Text]
            "#,
        )
        .await;
        let before = schema_of(&service).await;

        for (option, message) in options_with_unknown_enum_values() {
            let status = service
                .add_field(Request::new(AddFieldRequest {
                    name: "vec".to_string(),
                    field_option: Some(option),
                }))
                .await
                .unwrap_err();

            assert_eq!(status.code(), tonic::Code::InvalidArgument, "{message}");
            assert_eq!(status.message(), message);
            assert_eq!(schema_of(&service).await, before, "{message}");
        }
    }

    /// Issue #1473: UpdateField rejects a distance, rerank storage kind or
    /// multi-vector storage this server does not know as InvalidArgument and
    /// leaves the field as it was.
    #[tokio::test]
    async fn update_field_rejects_unknown_enum_values() {
        let (_dir, service) = service_with_index(
            r#"
            [fields.vec.Hnsw]
            dimension = 8
            "#,
        )
        .await;
        let before = schema_of(&service).await;

        for (option, message) in options_with_unknown_enum_values() {
            let status = service
                .update_field(Request::new(UpdateFieldRequest {
                    name: "vec".to_string(),
                    field_option: Some(option),
                    reindex: true,
                    dry_run: false,
                }))
                .await
                .unwrap_err();

            assert_eq!(status.code(), tonic::Code::InvalidArgument, "{message}");
            assert_eq!(status.message(), message);
            assert_eq!(schema_of(&service).await, before, "{message}");
        }
    }

    /// Proto field options that each set one parameter to a value the
    /// engine cannot work with (Issues #1479, #1491), paired with the
    /// reason it gives. `m`, `ef_construction`, `n_clusters` and `n_probe`
    /// are set explicitly (unset, they get the engine's defaults);
    /// `dimension` and a product quantizer's `subvector_count` have no
    /// default, so an unset one is 0.
    fn options_with_unusable_parameters() -> [(v1::FieldOption, &'static str); 9] {
        use v1::field_option::Option as Opt;
        let product_quantization = |subvector_count| {
            Opt::Hnsw(v1::HnswOption {
                dimension: 8,
                quantizer: Some(v1::QuantizationConfig {
                    method: v1::QuantizationMethod::ProductQuantization as i32,
                    subvector_count,
                }),
                ..Default::default()
            })
        };
        [
            (
                product_quantization(0),
                "HNSW product quantization subvector_count must be at least 1",
            ),
            (
                product_quantization(3),
                "HNSW product quantization subvector_count 3 must divide dimension 8 \
                 (got 8 % 3 = 2)",
            ),
            (
                Opt::Hnsw(v1::HnswOption {
                    dimension: 8,
                    m: Some(1),
                    ..Default::default()
                }),
                "HNSW m must be at least 2, got 1",
            ),
            (
                Opt::Hnsw(v1::HnswOption {
                    dimension: 8,
                    ef_construction: Some(0),
                    ..Default::default()
                }),
                "HNSW ef_construction must be at least 1",
            ),
            (
                Opt::Hnsw(v1::HnswOption::default()),
                "HNSW dimension must be greater than 0",
            ),
            (
                Opt::Ivf(v1::IvfOption {
                    dimension: 8,
                    n_clusters: Some(0),
                    ..Default::default()
                }),
                "IVF n_clusters must be at least 1",
            ),
            (
                Opt::Ivf(v1::IvfOption {
                    dimension: 8,
                    n_probe: Some(0),
                    ..Default::default()
                }),
                "IVF n_probe must be at least 1",
            ),
            (
                Opt::Ivf(v1::IvfOption::default()),
                "IVF dimension must be greater than 0",
            ),
            (
                Opt::Flat(v1::FlatOption::default()),
                "Flat dimension must be greater than 0",
            ),
        ]
        .map(|(option, reason)| {
            (
                v1::FieldOption {
                    option: Some(option),
                },
                reason,
            )
        })
    }

    /// Issues #1479, #1491: CreateIndex rejects each unusable parameter as
    /// InvalidArgument, instead of creating a field every write, commit or
    /// search then fails on, and writes nothing.
    #[tokio::test]
    async fn create_index_rejects_unusable_vector_parameters() {
        for (option, reason) in options_with_unusable_parameters() {
            let dir = tempfile::tempdir().unwrap();
            let data_dir = dir.path().join("data");
            let service = IndexService {
                engine: Arc::new(RwLock::new(None)),
                data_dir: data_dir.clone(),
                wal_policy: WalSyncPolicy::PerRecord,
                commit_policy: CommitPolicy::Manual,
                query_limits: laurus::QueryLimits::default(),
            };

            let status = service
                .create_index(Request::new(CreateIndexRequest {
                    schema: Some(v1::Schema {
                        fields: HashMap::from([("vec".to_string(), option)]),
                        ..Default::default()
                    }),
                }))
                .await
                .unwrap_err();

            assert_eq!(status.code(), tonic::Code::InvalidArgument, "{reason}");
            assert_eq!(
                status.message(),
                format!("Invalid argument: field 'vec': {reason}")
            );
            assert!(
                !data_dir.exists(),
                "a rejected create must write nothing: {reason}"
            );
            assert!(service.engine.read().await.is_none(), "{reason}");
        }
    }

    /// Issues #1479, #1491: AddField rejects each unusable parameter as
    /// InvalidArgument and leaves the schema as it was.
    #[tokio::test]
    async fn add_field_rejects_unusable_vector_parameters() {
        let (_dir, service) = service_with_index(
            r#"
            [fields.body.Text]
            "#,
        )
        .await;
        let before = schema_of(&service).await;

        for (option, reason) in options_with_unusable_parameters() {
            let status = service
                .add_field(Request::new(AddFieldRequest {
                    name: "vec".to_string(),
                    field_option: Some(option),
                }))
                .await
                .unwrap_err();

            assert_eq!(status.code(), tonic::Code::InvalidArgument, "{reason}");
            assert_eq!(
                status.message(),
                format!("Invalid argument: field 'vec': {reason}")
            );
            assert_eq!(schema_of(&service).await, before, "{reason}");
        }
    }

    /// Issues #1479, #1491: UpdateField rejects each unusable parameter as
    /// InvalidArgument and leaves the field as it was.
    #[tokio::test]
    async fn update_field_rejects_unusable_vector_parameters() {
        let (_dir, service) = service_with_index(
            r#"
            [fields.vec.Hnsw]
            dimension = 8
            "#,
        )
        .await;
        let before = schema_of(&service).await;

        for (option, reason) in options_with_unusable_parameters() {
            let status = service
                .update_field(Request::new(UpdateFieldRequest {
                    name: "vec".to_string(),
                    field_option: Some(option),
                    reindex: true,
                    dry_run: false,
                }))
                .await
                .unwrap_err();

            assert_eq!(status.code(), tonic::Code::InvalidArgument, "{reason}");
            assert_eq!(
                status.message(),
                format!("Invalid argument: field 'vec': {reason}")
            );
            assert_eq!(schema_of(&service).await, before, "{reason}");
        }
    }

    /// Issue #1479: an HNSW or IVF field created over gRPC without `m`,
    /// `ef_construction`, `n_clusters` or `n_probe` gets the engine's
    /// defaults, as through a TOML schema, instead of 0, and GetSchema
    /// reports them.
    #[tokio::test]
    async fn create_index_gives_unset_vector_parameters_the_engine_defaults() {
        use v1::field_option::Option as Opt;

        let dir = tempfile::tempdir().unwrap();
        let service = IndexService {
            engine: Arc::new(RwLock::new(None)),
            data_dir: dir.path().join("data"),
            wal_policy: WalSyncPolicy::PerRecord,
            commit_policy: CommitPolicy::Manual,
            query_limits: laurus::QueryLimits::default(),
        };
        let field = |option| v1::FieldOption {
            option: Some(option),
        };
        service
            .create_index(Request::new(CreateIndexRequest {
                schema: Some(v1::Schema {
                    fields: HashMap::from([
                        (
                            "hnsw".to_string(),
                            field(Opt::Hnsw(v1::HnswOption {
                                dimension: 8,
                                ..Default::default()
                            })),
                        ),
                        (
                            "ivf".to_string(),
                            field(Opt::Ivf(v1::IvfOption {
                                dimension: 8,
                                ..Default::default()
                            })),
                        ),
                    ]),
                    ..Default::default()
                }),
            }))
            .await
            .unwrap();

        let schema = schema_of(&service).await;
        match &schema.fields["hnsw"].option {
            Some(Opt::Hnsw(o)) => assert_eq!((o.m, o.ef_construction), (Some(16), Some(200))),
            other => panic!("unexpected option: {other:?}"),
        }
        match &schema.fields["ivf"].option {
            Some(Opt::Ivf(o)) => assert_eq!((o.n_clusters, o.n_probe), (Some(100), Some(1))),
            other => panic!("unexpected option: {other:?}"),
        }
    }

    /// The index `update_field_*` tests below change: one HNSW field `vec`
    /// with the engine's default `m` (16).
    const HNSW_VEC: &str = r#"
        [fields.vec.Hnsw]
        dimension = 8
        "#;

    /// An `UpdateField` request setting `vec`'s `m` to 32, a `Reindex`
    /// change.
    fn update_m_to_32(reindex: bool, dry_run: bool) -> UpdateFieldRequest {
        UpdateFieldRequest {
            name: "vec".to_string(),
            field_option: Some(v1::FieldOption {
                option: Some(v1::field_option::Option::Hnsw(v1::HnswOption {
                    dimension: 8,
                    m: Some(32),
                    ..Default::default()
                })),
            }),
            reindex,
            dry_run,
        }
    }

    /// Issue #1512: a `Reindex` change without `reindex` is
    /// `INVALID_ARGUMENT`, and the message names the opt-in as the request
    /// does (`reindex`), not by the library's `UpdateFieldOptions`. The MCP
    /// `update_field` tool puts this status in its tool error unchanged.
    #[tokio::test]
    async fn update_field_rejection_names_reindex() {
        let (_dir, service) = service_with_index(HNSW_VEC).await;

        let status = service
            .update_field(Request::new(update_m_to_32(false, false)))
            .await
            .unwrap_err();

        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert_eq!(
            status.message(),
            "Invalid argument: updating field 'vec' requires rebuilding or discarding existing \
             data (classified as Reindex); enable `reindex` to proceed"
        );
    }

    /// A writer that keeps what a `tracing` subscriber writes, for a test to
    /// read the log lines.
    #[derive(Clone, Default)]
    struct CapturedLog(Arc<std::sync::Mutex<Vec<u8>>>);

    impl CapturedLog {
        fn text(&self) -> String {
            String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
        }
    }

    impl std::io::Write for CapturedLog {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for CapturedLog {
        type Writer = CapturedLog;

        fn make_writer(&'a self) -> Self::Writer {
            self.clone()
        }
    }

    /// Issue #1512: a dry run, which changes nothing, is logged as a dry
    /// run, and only an applied change as an update.
    #[tokio::test]
    async fn update_field_logs_a_dry_run_as_a_dry_run() {
        let (_dir, service) = service_with_index(HNSW_VEC).await;
        let log = CapturedLog::default();
        // The test runs on a current-thread runtime, so the thread's default
        // subscriber sees the service's log lines.
        let subscriber = tracing_subscriber::fmt()
            .with_writer(log.clone())
            .with_ansi(false)
            .finish();
        let _guard = tracing::subscriber::set_default(subscriber);

        service
            .update_field(Request::new(update_m_to_32(true, true)))
            .await
            .unwrap();
        let dry_run = log.text();
        assert!(
            dry_run.contains(
                "Dry run: change to field 'vec' classified as Reindex. Nothing was applied."
            ),
            "{dry_run}"
        );
        assert!(!dry_run.contains("Field 'vec' updated"), "{dry_run}");

        service
            .update_field(Request::new(update_m_to_32(true, false)))
            .await
            .unwrap();
        let applied = log.text()[dry_run.len()..].to_string();
        assert!(
            applied.contains("Field 'vec' updated (classification: Reindex)"),
            "{applied}"
        );
    }
}
