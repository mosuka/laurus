//! Server bootstrap logic.
//!
//! The [`run`] function initialises logging, opens or creates the search index,
//! starts the gRPC server (and optionally the HTTP gateway), and waits for a
//! shutdown signal (`Ctrl+C` / SIGINT, or SIGTERM on Unix).

use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;

use laurus::{CommitPolicy, QueryLimits, WalSyncPolicy};
use tokio::net::TcpListener;
use tokio::sync::RwLock;
use tonic::transport::{Endpoint, Server};
use tracing_subscriber::EnvFilter;

use crate::config::Config;
use crate::context;
use crate::gateway;
use crate::proto::laurus::v1::{
    document_service_server::DocumentServiceServer, health_service_server::HealthServiceServer,
    index_service_server::IndexServiceServer, search_service_server::SearchServiceServer,
};
use crate::service::{
    document::DocumentService, health::HealthService, index::IndexService, search::SearchService,
};

/// The search service over `engine`, with the limits of `config`'s
/// `[server]` table: the result window (Issue #1367) and the time limit of
/// a call (Issue #1965).
fn search_service(config: &Config, engine: Arc<RwLock<Option<laurus::Engine>>>) -> SearchService {
    SearchService {
        engine,
        max_result_window: config.server.max_result_window,
        search_timeout: config.server.search_timeout(),
    }
}

/// Starts the server based on the given configuration.
///
/// If `http_port` is configured, both the gRPC server and HTTP Gateway are
/// started concurrently. Otherwise, only the gRPC server is started.
///
/// The function blocks until a shutdown signal (`Ctrl+C` / SIGINT, or SIGTERM
/// on Unix) is received. On shutdown it commits any pending index changes
/// before exiting.
///
/// # Arguments
///
/// * `config` - Server, index, and logging configuration.
///
/// # Returns
///
/// `Ok(())` when the server shuts down cleanly.
///
/// # Errors
///
/// Returns an error if the address cannot be parsed, the gRPC server fails to
/// start, the HTTP gateway listener cannot bind, or an existing index at the
/// configured data directory exists but fails to open.
pub async fn run(config: &Config) -> anyhow::Result<()> {
    // Initialize tracing using the RUST_LOG environment variable.
    // Falls back to "info" when RUST_LOG is not set.
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    tracing::info!("Laurus server starting");
    tracing::info!("Data directory: {}", config.index.data_dir.display());

    // Install shutdown signal handling before opening the index, so a
    // signal that arrives during a long WAL replay is recorded instead of
    // using the OS default disposition -- which, for SIGTERM, would
    // terminate the process before Rust can unwind the stack and release
    // the engine lock (Issue #1480).
    let signals = ShutdownSignals::install()?;

    // Resolve the WAL durability and auto-commit policies, and the limits on
    // one search or suggest request (Issue #1965), once; they apply to both
    // the boot-time open below and any index created later via the
    // CreateIndex RPC.
    let wal_policy = config.index.wal.to_policy();
    let commit_policy = config.index.commit.to_policy();
    let query_limits = config.index.query_limits.to_limits();

    // Open an existing index. If none exists, start without an index. If
    // one exists but fails to open, abort startup rather than silently
    // running as if the directory were empty (Issue #1480).
    let engine = open_index_at_startup(
        &config.index.data_dir,
        wal_policy,
        commit_policy,
        query_limits,
    )
    .await?;

    let engine = Arc::new(RwLock::new(engine));
    let data_dir = config.index.data_dir.clone();

    let health_service = HealthService;
    let document_service = DocumentService {
        engine: engine.clone(),
    };
    let index_service = IndexService {
        engine: engine.clone(),
        data_dir,
        wal_policy,
        commit_policy,
        query_limits,
    };
    let search_service = search_service(config, engine.clone());

    let grpc_addr: SocketAddr = format!("{}:{}", config.server.host, config.server.port).parse()?;
    tracing::info!("gRPC server listening on {grpc_addr}");

    let grpc_server = Server::builder()
        .add_service(HealthServiceServer::new(health_service))
        .add_service(DocumentServiceServer::new(document_service))
        .add_service(IndexServiceServer::new(index_service))
        .add_service(SearchServiceServer::new(search_service));

    if let Some(http_port) = config.server.http_port {
        // Also start the gRPC Gateway (HTTP server) concurrently.
        let channel = Endpoint::from_shared(format!("http://127.0.0.1:{}", config.server.port))?
            .connect_lazy();
        let gateway_state = gateway::GatewayState::new(channel);
        let router = gateway::create_router(gateway_state);

        let http_addr: SocketAddr = format!("{}:{}", config.server.host, http_port).parse()?;
        let listener = TcpListener::bind(http_addr).await?;
        tracing::info!("HTTP gateway listening on {http_addr}");

        // Run the gRPC server and HTTP Gateway concurrently, shutting both down on Ctrl+C.
        tokio::select! {
            result = grpc_server.serve(grpc_addr) => {
                if let Err(e) = result {
                    tracing::error!("gRPC server error: {e}");
                }
            }
            result = axum::serve(listener, router) => {
                if let Err(e) = result {
                    tracing::error!("HTTP gateway error: {e}");
                }
            }
            _ = shutdown_signal(engine.clone(), signals) => {}
        }
    } else {
        // Start only the gRPC server (legacy behavior).
        grpc_server
            .serve_with_shutdown(grpc_addr, shutdown_signal(engine.clone(), signals))
            .await?;
    }

    Ok(())
}

/// Opens the index at `data_dir` if the directory holds one.
///
/// Returns `Ok(None)` when `data_dir` has no index yet -- the server then
/// starts without one, and a client creates one later via the `CreateIndex`
/// RPC. Returns `Err` when an index exists (a `schema.toml` is present) but
/// fails to open -- a stale lock, an unreadable schema, a failed WAL replay,
/// etc. -- so the caller aborts startup instead of presenting a non-empty
/// directory as if it had no index (Issue #1480). Returns `Err` too when
/// whether `schema.toml` exists cannot be checked, which is neither
/// (Issue #1913).
async fn open_index_at_startup(
    data_dir: &Path,
    wal_policy: WalSyncPolicy,
    commit_policy: CommitPolicy,
    query_limits: QueryLimits,
) -> anyhow::Result<Option<laurus::Engine>> {
    // An index directory whose schema.toml cannot be checked fails the
    // startup, as an index that fails to open does (Issue #1913).
    let exists = context::index_exists(data_dir).map_err(|e| {
        tracing::error!(
            "Failed to check for an index at {}: {e}",
            data_dir.display()
        );
        anyhow::Error::new(e).context(format!(
            "cannot tell whether {} holds an index",
            data_dir.display()
        ))
    })?;
    if !exists {
        tracing::info!("No existing index found. Use CreateIndex RPC to create one.");
        return Ok(None);
    }

    match context::open_index(data_dir, wal_policy, commit_policy, query_limits).await {
        Ok(engine) => {
            tracing::info!("Opened existing index");
            Ok(Some(engine))
        }
        Err(e) => {
            tracing::error!(
                "Failed to open the existing index at {}: {e:#}",
                data_dir.display()
            );
            Err(e.context(format!(
                "Failed to open the existing index at {}",
                data_dir.display()
            )))
        }
    }
}

/// Shutdown signals this process listens for (Issue #1480).
///
/// `docker stop`, Kubernetes and systemd send SIGTERM, not SIGINT, to ask a
/// process to shut down. Without a handler for it, the OS default
/// disposition terminates the process immediately -- before Rust can
/// unwind the stack and release the engine lock -- so SIGTERM is handled
/// the same way as Ctrl+C (SIGINT) here.
struct ShutdownSignals {
    #[cfg(unix)]
    interrupt: tokio::signal::unix::Signal,
    #[cfg(unix)]
    terminate: tokio::signal::unix::Signal,
}

impl ShutdownSignals {
    /// Installs the handlers for every signal this process treats as a
    /// shutdown request.
    fn install() -> anyhow::Result<Self> {
        #[cfg(unix)]
        {
            use tokio::signal::unix::{SignalKind, signal};
            Ok(Self {
                interrupt: signal(SignalKind::interrupt())?,
                terminate: signal(SignalKind::terminate())?,
            })
        }
        #[cfg(not(unix))]
        {
            Ok(Self {})
        }
    }

    /// Waits for the next shutdown signal and returns its name for logging.
    ///
    /// Non-Unix platforms only receive Ctrl+C; there is no SIGTERM
    /// equivalent wired up here.
    async fn wait(&mut self) -> &'static str {
        #[cfg(unix)]
        {
            tokio::select! {
                _ = self.interrupt.recv() => "SIGINT",
                _ = self.terminate.recv() => "SIGTERM",
            }
        }
        #[cfg(not(unix))]
        {
            tokio::signal::ctrl_c()
                .await
                .expect("failed to install Ctrl+C handler");
            "Ctrl+C"
        }
    }
}

/// Waits for a shutdown signal and commits pending changes before exiting.
async fn shutdown_signal(
    engine: Arc<RwLock<Option<laurus::Engine>>>,
    mut signals: ShutdownSignals,
) {
    let signal_name = signals.wait().await;

    tracing::info!("{signal_name} received, committing pending changes...");

    let guard = engine.read().await;
    if let Some(engine) = guard.as_ref() {
        if let Some(reason) = engine.write_stop_reason() {
            // The engine refuses commits once writes stopped (Issue #1492);
            // its write-ahead log keeps every pending change for the replay.
            tracing::warn!(
                "Not committing on shutdown, writes are stopped: {reason}. The write-ahead log is replayed on the next start."
            );
        } else if let Err(e) = engine.commit().await {
            tracing::error!(
                "Failed to commit on shutdown: {e}. The write-ahead log keeps the pending writes and is replayed on the next start. If writing schema.toml failed, the schema change it was for is lost."
            );
        } else {
            tracing::info!("Committed successfully");
        }
    }

    tracing::info!("Server shutting down");
}

#[cfg(test)]
mod tests {
    use laurus::{CommitPolicy, Schema, WalSyncPolicy};

    use super::*;

    /// Issue #1480: a start against an empty directory must behave exactly
    /// as before -- no error, no index.
    #[tokio::test]
    async fn open_index_at_startup_returns_none_when_no_index_exists() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("idx");

        let engine = open_index_at_startup(
            &data_dir,
            WalSyncPolicy::default(),
            CommitPolicy::Manual,
            laurus::QueryLimits::default(),
        )
        .await
        .unwrap();

        assert!(engine.is_none());
    }

    /// Issue #1480: a start against a directory with a valid index must
    /// still open it.
    #[tokio::test]
    async fn open_index_at_startup_opens_an_existing_index() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("idx");
        context::create_index(
            &data_dir,
            &Schema::new(),
            WalSyncPolicy::default(),
            CommitPolicy::Manual,
            laurus::QueryLimits::default(),
        )
        .await
        .unwrap();

        let engine = open_index_at_startup(
            &data_dir,
            WalSyncPolicy::default(),
            CommitPolicy::Manual,
            laurus::QueryLimits::default(),
        )
        .await
        .unwrap();

        assert!(engine.is_some());
    }

    /// Issue #1965: the search service takes the configured time limit of a
    /// call, none for `0`.
    #[test]
    fn the_search_service_takes_the_time_limit() {
        let engine = Arc::new(RwLock::new(None));
        let mut config = Config::default();
        assert_eq!(
            search_service(&config, engine.clone()).search_timeout,
            Some(std::time::Duration::from_secs(30))
        );
        config.server.search_timeout_ms = 250;
        assert_eq!(
            search_service(&config, engine.clone()).search_timeout,
            Some(std::time::Duration::from_millis(250))
        );
        config.server.search_timeout_ms = 0;
        assert_eq!(search_service(&config, engine).search_timeout, None);
    }

    /// Issue #1965: the index opened at start-up takes the configured limits
    /// on one request, not the engine's defaults.
    #[tokio::test]
    async fn open_index_at_startup_takes_the_query_limits() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("idx");
        let schema = Schema::builder()
            .add_field(
                "body",
                laurus::FieldOption::Text(laurus::TextOption::default()),
            )
            .build();
        context::create_index(
            &data_dir,
            &schema,
            WalSyncPolicy::default(),
            CommitPolicy::Manual,
            laurus::QueryLimits::default(),
        )
        .await
        .unwrap();

        let limits = laurus::QueryLimits {
            max_clause_count: std::num::NonZeroUsize::new(2).unwrap(),
            ..laurus::QueryLimits::default()
        };
        let engine = open_index_at_startup(
            &data_dir,
            WalSyncPolicy::default(),
            CommitPolicy::Manual,
            limits,
        )
        .await
        .unwrap()
        .unwrap();

        let search = |query: &str| {
            laurus::SearchRequestBuilder::new()
                .lexical_query(laurus::LexicalSearchQuery::from(query))
                .limit(10)
                .build()
        };
        engine.search(search("body:a body:b")).await.unwrap();
        let err = engine
            .search(search("body:a body:b body:c"))
            .await
            .unwrap_err();
        assert!(
            matches!(err, laurus::LaurusError::InvalidArgument(_)),
            "{err:?}"
        );
        assert!(err.to_string().contains("max_clause_count (2)"), "{err}");
    }

    /// Issue #1665: a start while another process is creating the index
    /// (here, a claim taken in this process, which the lock excludes the
    /// same way) fails instead of opening the index under that create, whose
    /// rollback could then remove it.
    #[tokio::test]
    async fn open_index_at_startup_fails_while_another_process_creates_the_index() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("idx");
        let other = laurus::index_dir::IndexDirClaim::acquire_for_create(&data_dir).unwrap();
        drop(other.create_schema_and_store(&Schema::new()).unwrap());

        let result = open_index_at_startup(
            &data_dir,
            WalSyncPolicy::default(),
            CommitPolicy::Manual,
            laurus::QueryLimits::default(),
        )
        .await;
        drop(other);

        let Err(err) = result else {
            panic!("the start must not open an index another create holds");
        };
        assert!(
            format!("{err:#}").contains("being created or opened"),
            "got: {err:#}"
        );
    }

    /// Issue #1480: `schema.toml` existing but the engine failing to open
    /// (here, a stale `engine.lock` left by a crash) must surface as an
    /// `Err` naming both the real cause and the data directory, not the
    /// `No existing index found` message reserved for a directory without
    /// an index.
    #[tokio::test]
    async fn open_index_at_startup_fails_on_a_stale_lock_instead_of_reporting_no_index() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("idx");
        let engine = context::create_index(
            &data_dir,
            &Schema::new(),
            WalSyncPolicy::default(),
            CommitPolicy::Manual,
            laurus::QueryLimits::default(),
        )
        .await
        .unwrap();
        drop(engine); // Releases the real lock...

        // ...then place a stale one by hand, simulating a crash that left
        // `store/engine.lock` behind.
        std::fs::write(data_dir.join("store").join("engine.lock"), b"").unwrap();

        let err = open_index_at_startup(
            &data_dir,
            WalSyncPolicy::default(),
            CommitPolicy::Manual,
            laurus::QueryLimits::default(),
        )
        .await
        .map(|_engine| ())
        .unwrap_err();

        let message = format!("{err:#}");
        assert!(message.contains("already locked"), "got: {message}");
        assert!(
            message.contains(&data_dir.display().to_string()),
            "got: {message}"
        );
    }

    /// Issue #1700: a start against an index whose `schema.toml` was edited
    /// to hold a key the schema does not declare fails, naming the file
    /// itself (not only the data directory, which the startup error names
    /// anyway) and the key, instead of serving the index without what the
    /// key was meant to set.
    #[tokio::test]
    async fn open_index_at_startup_fails_on_an_unknown_key_in_schema_toml() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("idx");
        let engine = context::create_index(
            &data_dir,
            &Schema::new(),
            WalSyncPolicy::default(),
            CommitPolicy::Manual,
            laurus::QueryLimits::default(),
        )
        .await
        .unwrap();
        drop(engine);
        let schema_path = data_dir.join(laurus::index_dir::SCHEMA_FILE);
        std::fs::write(&schema_path, "[fields.body.Text]\nindexd = false\n").unwrap();

        let Err(err) = open_index_at_startup(
            &data_dir,
            WalSyncPolicy::default(),
            CommitPolicy::Manual,
            laurus::QueryLimits::default(),
        )
        .await
        else {
            panic!("the start must not open an index whose schema.toml has an unknown key");
        };

        let message = format!("{err:#}");
        assert!(
            message.contains(&format!("{}: invalid schema TOML:", schema_path.display()))
                && message.contains("unknown field `indexd`"),
            "got: {message}"
        );
    }

    /// Issue #1480: SIGTERM must resolve `shutdown_signal` the same way
    /// Ctrl+C does, reaching the commit and (once the last `Engine` handle
    /// is dropped, as happens when `run()` returns) the lock release --
    /// instead of the OS default disposition killing the process first.
    ///
    /// Unix only, as SIGTERM and its handler are (Issue #1698).
    #[cfg(unix)]
    #[tokio::test]
    async fn shutdown_signal_commits_and_releases_the_lock_on_sigterm() {
        use std::sync::Arc;
        use std::time::Duration;

        use laurus::{Document, TextOption};
        use tokio::sync::RwLock;

        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("idx");
        let schema = Schema::builder()
            .add_text_field("title", TextOption::default())
            .build();

        let engine = context::create_index(
            &data_dir,
            &schema,
            WalSyncPolicy::default(),
            CommitPolicy::Manual,
            laurus::QueryLimits::default(),
        )
        .await
        .unwrap();
        engine
            .add_document(
                "doc1",
                Document::builder().add_text("title", "hello").build(),
            )
            .await
            .unwrap();

        let engine = Arc::new(RwLock::new(Some(engine)));
        let signals = ShutdownSignals::install().unwrap();

        let shutdown = tokio::spawn(shutdown_signal(engine.clone(), signals));

        // Safe: raises SIGTERM against this process. `ShutdownSignals::install`
        // above already replaced the OS default disposition for it, so this
        // reaches `shutdown_signal` instead of killing the test binary.
        unsafe {
            libc::raise(libc::SIGTERM);
        }

        tokio::time::timeout(Duration::from_secs(5), shutdown)
            .await
            .expect("shutdown_signal must return once SIGTERM is delivered")
            .unwrap();

        // `run()` drops its only `Arc<RwLock<Option<Engine>>>` when it
        // returns; emulate that here so the engine's `Drop` -- which
        // releases the storage lock -- actually runs.
        *engine.write().await = None;

        let lock_path = data_dir.join("store").join("engine.lock");
        assert!(
            !lock_path.exists(),
            "engine.lock must be gone once the engine holding it is dropped"
        );

        let reopened = context::open_index(
            &data_dir,
            WalSyncPolicy::default(),
            CommitPolicy::Manual,
            laurus::QueryLimits::default(),
        )
        .await
        .unwrap();
        assert_eq!(
            reopened.stats().unwrap().document_count,
            1,
            "the document added before SIGTERM must have been committed on shutdown"
        );
    }

    /// Issue #1913: a start against a directory whose `schema.toml` cannot
    /// be checked fails, as for an index that fails to open, rather than
    /// starting as if the directory held no index.
    #[cfg(unix)]
    #[tokio::test]
    async fn an_index_directory_that_cannot_be_checked_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("idx");
        context::create_index(
            &data_dir,
            &Schema::new(),
            WalSyncPolicy::default(),
            CommitPolicy::Manual,
            laurus::QueryLimits::default(),
        )
        .await
        .unwrap();
        let schema = data_dir.join("schema.toml");
        std::fs::remove_file(&schema).unwrap();
        std::os::unix::fs::symlink(&schema, &schema).unwrap();

        assert!(context::index_exists(&data_dir).is_err());
        match open_index_at_startup(
            &data_dir,
            WalSyncPolicy::default(),
            CommitPolicy::Manual,
            laurus::QueryLimits::default(),
        )
        .await
        {
            Ok(engine) => panic!("started with an index: {}", engine.is_some()),
            Err(err) => assert!(format!("{err:#}").contains("schema.toml"), "{err:#}"),
        }
    }
}
