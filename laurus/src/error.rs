//! Error types for the Laurus library.
//!
//! This module provides comprehensive error handling for all Laurus operations.
//! All errors are represented by the [`LaurusError`] enum, which provides
//! detailed information about what went wrong.
//!
//! # Examples
//!
//! ```
//! use laurus::{LaurusError, Result};
//!
//! fn example_operation() -> Result<()> {
//!     // Return an error
//!     Err(LaurusError::invalid_argument("Invalid input"))
//! }
//!
//! match example_operation() {
//!     Ok(_) => println!("Success"),
//!     Err(e) => eprintln!("Error: {}", e),
//! }
//! ```

use std::io;

use thiserror::Error;

/// The main error type for Laurus operations.
///
/// This enum represents all possible errors that can occur in the Laurus library.
/// It uses the `thiserror` crate for automatic `Error` trait implementation and
/// provides convenient constructor methods for creating specific error types.
///
/// `Display` is the whole message: a variant that holds another error
/// ([`Io`](Self::Io), [`Json`](Self::Json), [`Anyhow`](Self::Anyhow),
/// [`BatchIngest`](Self::BatchIngest) and [`BatchSearch`](Self::BatchSearch))
/// includes it. So no variant returns it as its
/// [`source`](std::error::Error::source) as well, and an error printed with
/// its chain (`{:#}` or `{:?}` of an `anyhow::Error`) names it once (Issue
/// #1726). To get at the error a variant holds, match the variant.
#[derive(Error, Debug)]
pub enum LaurusError {
    /// I/O errors (file operations, network, etc.)
    #[error("I/O error: {0}")]
    Io(io::Error),

    /// Index-related errors
    #[error("Index error: {0}")]
    Index(String),

    /// Schema-related errors
    #[error("Schema error: {0}")]
    Schema(String),

    /// Analysis-related errors (tokenization, filtering, etc.)
    #[error("Analysis error: {0}")]
    Analysis(String),

    /// Query-related errors (parsing, invalid queries, etc.)
    #[error("Query error: {0}")]
    Query(String),

    /// Storage-related errors
    #[error("Storage error: {0}")]
    Storage(String),

    /// Field-related errors
    #[error("Field error: {0}")]
    Field(String),

    /// The caller passed an invalid argument (unknown field, wrong value
    /// type, out-of-range value, malformed input, ...). Bindings and
    /// laurus-server report it as a caller error, not an internal failure.
    #[error("Invalid argument: {0}")]
    InvalidArgument(String),

    /// Benchmark-related errors
    #[error("Benchmark error: {0}")]
    BenchmarkFailed(String),

    /// Thread join errors
    #[error("Thread join error: {0}")]
    ThreadJoinError(String),

    /// Operation cancelled, such as a search whose
    /// [`CancelFlag`](crate::CancelFlag) was raised (Issue #1965).
    #[error("Operation cancelled: {0}")]
    OperationCancelled(String),

    /// A search or a suggest ran past its time limit (Issue #1965): the
    /// limit of its [`Interrupt`](crate::Interrupt), or the lexical
    /// `timeout_ms`. The message names the limit.
    #[error("Deadline exceeded: {0}")]
    DeadlineExceeded(String),

    /// Invalid operation
    #[error("Invalid operation: {0}")]
    InvalidOperation(String),

    /// Resource exhausted
    #[error("Resource exhausted: {0}")]
    ResourceExhausted(String),

    /// Serialization error
    #[error("Serialization error: {0}")]
    SerializationError(String),

    /// Not implemented
    #[error("Not implemented: {0}")]
    NotImplemented(String),

    /// Incompatible on-disk format (wrong magic bytes, unsupported
    /// version, or unsupported quantization kind). Most commonly this
    /// is raised when a vector segment from before Issue #481 Stage 1
    /// (pre-quantization, no header) is opened against the new reader.
    #[error("Incompatible format: {0}")]
    IncompatibleFormat(String),

    /// The engine stopped accepting writes because an earlier write failed
    /// at or after its write-ahead-log append (Issue #1492).
    ///
    /// From that point the in-memory index may disagree with the WAL, so
    /// every later write, commit and schema change is refused with this
    /// error until the index is reopened. Reopening replays the WAL, which
    /// applies every write acknowledged since the last commit, and the
    /// failed write too if its record reached the WAL in full (a failed
    /// `put` whose record did not keeps its previous version, Issue #1522).
    /// Searches and lookups keep working meanwhile.
    /// The message names the original failure.
    #[error("Writes stopped: {0}")]
    WritesStopped(String),

    /// A batch ingestion call failed partway through (fail-fast semantics).
    ///
    /// Batch ingestion applies documents sequentially and stops at the first
    /// failure. The `applied` documents that preceded the failure remain in
    /// the WAL and NRT buffers — they resolve by `_id` at once, are
    /// searchable and durable after the next commit, and are replayed on
    /// crash recovery. There is no batch
    /// rollback; retrying the batch (or its suffix starting at
    /// `failed_index`) is idempotent under put semantics. With fail-fast
    /// sequential processing `applied == failed_index` always holds; both are
    /// carried so callers get the count without knowing that invariant.
    #[error(
        "batch ingest failed at doc {failed_index} (id '{failed_id}') after {applied} documents were applied: {source}"
    )]
    BatchIngest {
        /// Zero-based position of the failing document in the input batch.
        failed_index: usize,
        /// External id of the failing document.
        failed_id: String,
        /// Number of documents successfully applied before the failure.
        applied: usize,
        /// The underlying error that failed the document at `failed_index`.
        // `r#`, or thiserror would take it as the error's source.
        r#source: Box<LaurusError>,
    },

    /// A request of [`Engine::search_batch`](crate::Engine::search_batch)
    /// failed, which fails the whole batch (Issue #1553).
    ///
    /// The requests run concurrently, and the batch stops at the first one
    /// whose search returns an error; when several would fail, this is the
    /// first to do so, not necessarily the one with the lowest position.
    /// Front ends name the request in their own terms (laurus-server says
    /// `queries[i]`) and classify the error by its `source` field.
    #[error("search request {failed_index} failed: {source}")]
    BatchSearch {
        /// Zero-based position of the failing request in the batch.
        failed_index: usize,
        /// The error the request's search returned.
        // `r#`, or thiserror would take it as the error's source.
        r#source: Box<LaurusError>,
    },

    /// JSON serialization/deserialization errors
    #[error("JSON error: {0}")]
    Json(serde_json::Error),

    /// Generic error for other cases
    #[error("Error: {0}")]
    Other(String),

    /// Generic anyhow error, printed with all its causes
    #[error("Anyhow error: {0:#}")]
    Anyhow(anyhow::Error),
}

// Not `#[from]`, which would also make the error the variant's source.

impl From<io::Error> for LaurusError {
    fn from(err: io::Error) -> Self {
        LaurusError::Io(err)
    }
}

impl From<serde_json::Error> for LaurusError {
    fn from(err: serde_json::Error) -> Self {
        LaurusError::Json(err)
    }
}

impl From<anyhow::Error> for LaurusError {
    fn from(err: anyhow::Error) -> Self {
        LaurusError::Anyhow(err)
    }
}

/// Result type alias for operations that may fail with LaurusError.
pub type Result<T> = std::result::Result<T, LaurusError>;

impl LaurusError {
    /// Creates an [`Index`](Self::Index) variant with the given message.
    ///
    /// # Parameters
    ///
    /// - `msg` - A descriptive message about the index error.
    pub fn index<S: Into<String>>(msg: S) -> Self {
        LaurusError::Index(msg.into())
    }

    /// Creates a [`Schema`](Self::Schema) variant with the given message.
    ///
    /// # Parameters
    ///
    /// - `msg` - A descriptive message about the schema error.
    pub fn schema<S: Into<String>>(msg: S) -> Self {
        LaurusError::Schema(msg.into())
    }

    /// Creates an [`Analysis`](Self::Analysis) variant with the given message.
    ///
    /// # Parameters
    ///
    /// - `msg` - A descriptive message about the analysis error.
    pub fn analysis<S: Into<String>>(msg: S) -> Self {
        LaurusError::Analysis(msg.into())
    }

    /// Creates a [`Query`](Self::Query) variant with the given message.
    ///
    /// # Parameters
    ///
    /// - `msg` - A descriptive message about the query error.
    pub fn query<S: Into<String>>(msg: S) -> Self {
        LaurusError::Query(msg.into())
    }

    /// Creates a [`Query`](Self::Query) variant for parse errors.
    ///
    /// Parse errors are treated as query errors because they typically
    /// originate from malformed user query strings.
    ///
    /// # Parameters
    ///
    /// - `msg` - A descriptive message about the parse error.
    pub fn parse<S: Into<String>>(msg: S) -> Self {
        LaurusError::Query(msg.into()) // Parse errors are treated as query errors
    }

    /// Creates a [`Storage`](Self::Storage) variant with the given message.
    ///
    /// # Parameters
    ///
    /// - `msg` - A descriptive message about the storage error.
    pub fn storage<S: Into<String>>(msg: S) -> Self {
        LaurusError::Storage(msg.into())
    }

    /// Creates a [`WritesStopped`](Self::WritesStopped) variant with the
    /// given message.
    ///
    /// # Parameters
    ///
    /// - `msg` - Why the engine stopped accepting writes.
    pub fn writes_stopped<S: Into<String>>(msg: S) -> Self {
        LaurusError::WritesStopped(msg.into())
    }

    /// Creates a [`Field`](Self::Field) variant with the given message.
    ///
    /// # Parameters
    ///
    /// - `msg` - A descriptive message about the field error.
    pub fn field<S: Into<String>>(msg: S) -> Self {
        LaurusError::Field(msg.into())
    }

    /// Creates an [`Other`](Self::Other) variant with the given message.
    ///
    /// Use this for errors that do not fit into any specific category.
    ///
    /// # Parameters
    ///
    /// - `msg` - A descriptive error message.
    pub fn other<S: Into<String>>(msg: S) -> Self {
        LaurusError::Other(msg.into())
    }

    /// Creates an [`Other`](Self::Other) variant with a `"Timeout: "` prefixed message.
    ///
    /// # Parameters
    ///
    /// - `msg` - A descriptive message about the timeout condition.
    pub fn timeout<S: Into<String>>(msg: S) -> Self {
        LaurusError::Other(format!("Timeout: {}", msg.into()))
    }

    /// Creates an [`Other`](Self::Other) variant with an `"Invalid configuration: "` prefixed message.
    ///
    /// # Parameters
    ///
    /// - `msg` - A descriptive message about the configuration error.
    pub fn invalid_config<S: Into<String>>(msg: S) -> Self {
        LaurusError::Other(format!("Invalid configuration: {}", msg.into()))
    }

    /// Creates an [`InvalidArgument`](Self::InvalidArgument) variant with the given message.
    ///
    /// Use this only for mistakes the caller can fix by changing its input.
    /// Failures of the server's environment or of internal invariants
    /// belong in [`invalid_config`](Self::invalid_config) or
    /// [`internal`](Self::internal) instead.
    ///
    /// # Parameters
    ///
    /// - `msg` - A descriptive message about the invalid argument.
    pub fn invalid_argument<S: Into<String>>(msg: S) -> Self {
        LaurusError::InvalidArgument(msg.into())
    }

    /// Creates an [`Other`](Self::Other) variant with an `"Internal error: "` prefixed message.
    ///
    /// # Parameters
    ///
    /// - `msg` - A descriptive message about the internal error.
    pub fn internal<S: Into<String>>(msg: S) -> Self {
        LaurusError::Other(format!("Internal error: {}", msg.into()))
    }

    /// Creates an [`Other`](Self::Other) variant with a `"Not found: "` prefixed message.
    ///
    /// # Parameters
    ///
    /// - `msg` - A descriptive message about the missing resource.
    pub fn not_found<S: Into<String>>(msg: S) -> Self {
        LaurusError::Other(format!("Not found: {}", msg.into()))
    }

    /// Creates an [`OperationCancelled`](Self::OperationCancelled) variant with the given message.
    ///
    /// # Parameters
    ///
    /// - `msg` - A descriptive message about why the operation was cancelled.
    pub fn cancelled<S: Into<String>>(msg: S) -> Self {
        LaurusError::OperationCancelled(msg.into())
    }

    /// Creates a [`DeadlineExceeded`](Self::DeadlineExceeded) variant with the given message.
    ///
    /// # Parameters
    ///
    /// - `msg` - A message naming the time limit that was reached.
    pub fn deadline_exceeded<S: Into<String>>(msg: S) -> Self {
        LaurusError::DeadlineExceeded(msg.into())
    }

    /// Creates a [`NotImplemented`](Self::NotImplemented) variant with the given message.
    ///
    /// # Parameters
    ///
    /// - `msg` - A descriptive message about what is not yet implemented.
    pub fn not_implemented<S: Into<String>>(msg: S) -> Self {
        LaurusError::NotImplemented(msg.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_error_construction() {
        let error = LaurusError::index("Test index error");
        assert_eq!(error.to_string(), "Index error: Test index error");

        let error = LaurusError::schema("Test schema error");
        assert_eq!(error.to_string(), "Schema error: Test schema error");

        let error = LaurusError::analysis("Test analysis error");
        assert_eq!(error.to_string(), "Analysis error: Test analysis error");
    }

    #[test]
    fn invalid_argument_builds_its_own_variant() {
        let error = LaurusError::invalid_argument("dimension must be > 0");
        assert!(
            matches!(&error, LaurusError::InvalidArgument(m) if m == "dimension must be > 0"),
            "unexpected variant: {error:?}"
        );
        assert_eq!(error.to_string(), "Invalid argument: dimension must be > 0");
    }

    #[test]
    fn test_io_error_conversion() {
        let io_error = io::Error::new(io::ErrorKind::NotFound, "File not found");
        let iris_error = LaurusError::from(io_error);

        match iris_error {
            LaurusError::Io(_) => {} // Expected
            _ => panic!("Expected IO error variant"),
        }
    }

    #[test]
    fn test_json_and_anyhow_error_conversion() {
        let json_error = serde_json::from_str::<u32>("x").unwrap_err();
        let message = json_error.to_string();
        let error = LaurusError::from(json_error);
        assert!(
            matches!(&error, LaurusError::Json(e) if e.to_string() == message),
            "unexpected variant: {error:?}"
        );

        let error = LaurusError::from(anyhow::anyhow!("third-party failure"));
        assert!(
            matches!(&error, LaurusError::Anyhow(e) if e.to_string() == "third-party failure"),
            "unexpected variant: {error:?}"
        );
    }

    /// Issue #1726: a variant that holds another error names it once, alone
    /// and printed with its chain, since `Display` includes it and the
    /// variant does not return it as its source as well. `{:#}` and `{:?}`
    /// of an `anyhow::Error` (the CLI's `Caused by:`) used to name it twice.
    #[test]
    fn a_variant_names_the_error_it_holds_once() {
        const HELD: &str = "what went wrong";
        let held = || Box::new(LaurusError::invalid_argument(HELD));
        let json_error: serde_json::Error = serde::de::Error::custom(HELD);
        let errors = [
            ("Io", io::Error::other(HELD).into()),
            ("Json", json_error.into()),
            ("Anyhow", anyhow::anyhow!(HELD).into()),
            (
                "BatchIngest",
                LaurusError::BatchIngest {
                    failed_index: 1,
                    failed_id: "b".to_string(),
                    applied: 1,
                    source: held(),
                },
            ),
            (
                "BatchSearch",
                LaurusError::BatchSearch {
                    failed_index: 1,
                    source: held(),
                },
            ),
        ];

        let mut wrong = Vec::new();
        for (variant, error) in errors {
            if std::error::Error::source(&error).is_some() {
                wrong.push(format!("{variant} has a source"));
            }
            let mut printed = vec![error.to_string()];
            let error = anyhow::Error::new(error);
            printed.extend([format!("{error:#}"), format!("{error:?}")]);
            let error = error.context("a context");
            printed.extend([format!("{error:#}"), format!("{error:?}")]);
            for text in printed {
                let count = text.matches(HELD).count();
                if count != 1 {
                    wrong.push(format!("{variant} names it {count} times: {text}"));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1726: an `Anyhow` error prints all its causes, not only its
    /// outermost context, since most of what reports a `LaurusError` prints
    /// `Display` alone.
    #[test]
    fn an_anyhow_error_prints_all_its_causes() {
        let error = anyhow::Error::new(io::Error::other("the disk is full"))
            .context("idx/schema.toml")
            .context("Failed to write schema file");
        assert_eq!(
            LaurusError::from(error).to_string(),
            "Anyhow error: Failed to write schema file: idx/schema.toml: the disk is full"
        );
    }
}
