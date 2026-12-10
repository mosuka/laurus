//! Error-to-[`tonic::Status`] conversion utilities.
//!
//! Maps [`LaurusError`] and [`IndexDirError`] variants to appropriate gRPC
//! status codes (e.g. `INVALID_ARGUMENT`, `FAILED_PRECONDITION`,
//! `UNIMPLEMENTED`, `INTERNAL`) and provides a catch-all converter for
//! [`anyhow::Error`].

use laurus::LaurusError;
use laurus::index_dir::IndexDirError;
use tonic::Status;

/// Convert a LaurusError into a tonic Status.
pub fn to_status(err: LaurusError) -> Status {
    Status::new(code_for(&err), err.to_string())
}

/// Convert the error of [`laurus::Engine::search_batch`] into a tonic
/// Status that names the failing query as `queries[i]`, the name
/// `SearchBatch` gives a malformed query too (Issue #1553). The code is
/// that of the query's own error. Any other error converts as in
/// [`to_status`], and so does a batch past its time limit or cancelled
/// (Issue #1965): the limit is the whole batch's, and the query that
/// happened to see it first is not named.
pub fn batch_search_to_status(err: LaurusError) -> Status {
    match err {
        LaurusError::BatchSearch { source, .. }
            if matches!(
                *source,
                LaurusError::DeadlineExceeded(_) | LaurusError::OperationCancelled(_)
            ) =>
        {
            to_status(*source)
        }
        LaurusError::BatchSearch {
            failed_index,
            source,
        } => Status::new(
            code_for(&source),
            format!("queries[{failed_index}]: {source}"),
        ),
        other => to_status(other),
    }
}

/// Classify a [`LaurusError`] into a gRPC status code.
///
/// [`LaurusError::BatchIngest`] and [`LaurusError::BatchSearch`] are
/// classified by their **source** — a batch that failed on a caller mistake
/// (e.g. a schema violation at position k) surfaces as `INVALID_ARGUMENT`,
/// while a storage failure stays `INTERNAL`. The status *message* still
/// carries the batch context (`failed_index` and, for ingestion, `failed_id`
/// and `applied`) from the error's `Display`.
fn code_for(err: &LaurusError) -> tonic::Code {
    match err {
        LaurusError::Schema(_)
        | LaurusError::Query(_)
        | LaurusError::Field(_)
        | LaurusError::InvalidArgument(_)
        | LaurusError::SerializationError(_)
        | LaurusError::Json(_) => tonic::Code::InvalidArgument,
        LaurusError::NotImplemented(_) => tonic::Code::Unimplemented,
        // Retrying cannot succeed until the index is reopened (Issue #1492).
        LaurusError::WritesStopped(_) => tonic::Code::FailedPrecondition,
        // A search or a suggest past its time limit, or cancelled (Issue
        // #1965).
        LaurusError::DeadlineExceeded(_) => tonic::Code::DeadlineExceeded,
        LaurusError::OperationCancelled(_) => tonic::Code::Cancelled,
        LaurusError::BatchIngest { source, .. } | LaurusError::BatchSearch { source, .. } => {
            code_for(source)
        }
        _ => tonic::Code::Internal,
    }
}

/// Convert the error of `crate::context::create_index` into a tonic
/// Status.
///
/// An index that already exists, or that another call is creating or
/// opening, is `ALREADY_EXISTS`, and a `store/` left without `schema.toml`
/// is `FAILED_PRECONDITION` (Issue #1560, #1665). An error of the core, such
/// as a schema the engine cannot be built from, is classified as in
/// [`to_status`], so that a mistake of the caller's is `INVALID_ARGUMENT`
/// (Issue #1730). Anything else is `INTERNAL`.
pub fn index_dir_to_status(err: IndexDirError) -> Status {
    let code = match &err {
        IndexDirError::AlreadyExists { .. } => tonic::Code::AlreadyExists,
        IndexDirError::LeftoverStore { .. } => tonic::Code::FailedPrecondition,
        IndexDirError::Core(err) => code_for(err),
        IndexDirError::SchemaConflict { .. }
        | IndexDirError::LegacyFlatLayout { .. }
        | IndexDirError::InUse { .. }
        | IndexDirError::Io { .. }
        | IndexDirError::NotAnIndexDirectory { .. } => tonic::Code::Internal,
    };
    Status::new(code, err.to_string())
}

/// Convert an anyhow::Error into a tonic Status.
///
/// The message is the whole chain of causes (`{err:#}`), not only the
/// outermost context, so that a client sees why, e.g. which key of which
/// `schema.toml` could not be read (Issue #1700).
pub fn anyhow_to_status(err: anyhow::Error) -> Status {
    Status::internal(format!("{err:#}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_ingest_is_classified_by_its_source() {
        let caller_fault = LaurusError::BatchIngest {
            failed_index: 3,
            failed_id: "bad".into(),
            applied: 3,
            source: Box::new(LaurusError::schema("undeclared field")),
        };
        let status = to_status(caller_fault);
        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert!(
            status.message().contains("doc 3")
                && status.message().contains("'bad'")
                && status.message().contains("3 documents were applied"),
            "the status message must keep the batch context: {}",
            status.message()
        );

        let server_fault = LaurusError::BatchIngest {
            failed_index: 0,
            failed_id: "x".into(),
            applied: 0,
            source: Box::new(LaurusError::storage("disk on fire")),
        };
        assert_eq!(to_status(server_fault).code(), tonic::Code::Internal);
    }

    /// Issue #1253: `invalid_argument` reports a caller mistake, directly
    /// and as the source of a failed batch.
    #[test]
    fn invalid_argument_is_a_caller_error() {
        let status = to_status(LaurusError::invalid_argument("unknown field 'nope'"));
        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert_eq!(status.message(), "Invalid argument: unknown field 'nope'");

        let batch = LaurusError::BatchIngest {
            failed_index: 0,
            failed_id: "x".into(),
            applied: 0,
            source: Box::new(LaurusError::invalid_argument("bad value")),
        };
        assert_eq!(to_status(batch).code(), tonic::Code::InvalidArgument);
    }

    /// Issue #1492: once the engine stopped accepting writes, a write is
    /// refused until the index is reopened, directly and inside a batch, so
    /// it is `FAILED_PRECONDITION` rather than a retryable `INTERNAL`.
    #[test]
    fn writes_stopped_is_a_failed_precondition() {
        let stopped = || LaurusError::writes_stopped("a write failed after reaching the WAL");
        let status = to_status(stopped());
        assert_eq!(status.code(), tonic::Code::FailedPrecondition);
        assert_eq!(
            status.message(),
            "Writes stopped: a write failed after reaching the WAL"
        );

        let batch = LaurusError::BatchIngest {
            failed_index: 2,
            failed_id: "x".into(),
            applied: 2,
            source: Box::new(stopped()),
        };
        assert_eq!(to_status(batch).code(), tonic::Code::FailedPrecondition);
    }

    /// Issue #1553: a failed search batch names its query as `queries[i]`
    /// and is classified by the query's own error, by both converters.
    #[test]
    fn batch_search_names_the_query_and_is_classified_by_its_source() {
        let batch = |source: LaurusError| LaurusError::BatchSearch {
            failed_index: 3,
            source: Box::new(source),
        };

        let status = batch_search_to_status(batch(LaurusError::invalid_argument("bad value")));
        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert_eq!(status.message(), "queries[3]: Invalid argument: bad value");

        let status = batch_search_to_status(batch(LaurusError::storage("disk on fire")));
        assert_eq!(status.code(), tonic::Code::Internal);
        assert_eq!(status.message(), "queries[3]: Storage error: disk on fire");

        let status = to_status(batch(LaurusError::invalid_argument("bad value")));
        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert_eq!(
            status.message(),
            "search request 3 failed: Invalid argument: bad value"
        );

        // Any other error converts as `to_status` does.
        let status = batch_search_to_status(LaurusError::invalid_argument("bad value"));
        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert_eq!(status.message(), "Invalid argument: bad value");
    }

    /// Issue #1965: a search or a suggest past its time limit, or
    /// cancelled, alone or in a batch.
    #[test]
    fn a_time_limit_and_a_cancellation_have_their_codes() {
        let deadline = || LaurusError::deadline_exceeded("the request ran past a limit");
        assert_eq!(to_status(deadline()).code(), tonic::Code::DeadlineExceeded);
        assert_eq!(
            to_status(LaurusError::cancelled("the request was cancelled")).code(),
            tonic::Code::Cancelled
        );
        let batch = LaurusError::BatchSearch {
            failed_index: 0,
            source: Box::new(deadline()),
        };
        let status = batch_search_to_status(batch);
        assert_eq!(status.code(), tonic::Code::DeadlineExceeded);
        // The whole batch's limit: no query is named.
        assert_eq!(
            status.message(),
            "Deadline exceeded: the request ran past a limit"
        );
    }

    /// Issue #1730: an error of the core keeps the code `to_status` gives
    /// it, and the message of every variant is its `Display`.
    #[test]
    fn index_dir_errors_are_classified_by_variant() {
        use tonic::Code;

        let path = || std::path::PathBuf::from("idx");
        let io_error = || std::io::Error::other("the disk is full");
        let cases = [
            (
                IndexDirError::AlreadyExists { path: path() },
                Code::AlreadyExists,
            ),
            (
                IndexDirError::LeftoverStore { path: path() },
                Code::FailedPrecondition,
            ),
            (
                IndexDirError::Core(LaurusError::invalid_argument("bad value")),
                Code::InvalidArgument,
            ),
            (
                IndexDirError::Core(LaurusError::not_implemented("no such feature")),
                Code::Unimplemented,
            ),
            (
                IndexDirError::Core(LaurusError::analysis("no dictionary")),
                Code::Internal,
            ),
            (
                IndexDirError::Core(LaurusError::storage("disk on fire")),
                Code::Internal,
            ),
            (
                IndexDirError::Core(LaurusError::from(io_error())),
                Code::Internal,
            ),
            (
                IndexDirError::Io {
                    path: path(),
                    error: io_error(),
                },
                Code::Internal,
            ),
            (
                IndexDirError::SchemaConflict { path: path() },
                Code::Internal,
            ),
            (
                IndexDirError::LegacyFlatLayout { path: path() },
                Code::Internal,
            ),
            (IndexDirError::InUse { path: path() }, Code::Internal),
            (
                IndexDirError::NotAnIndexDirectory { path: path() },
                Code::Internal,
            ),
        ];
        for (err, code) in cases {
            let message = err.to_string();
            let status = index_dir_to_status(err);
            assert_eq!(status.code(), code, "{message}");
            assert_eq!(status.message(), message);
        }
    }
}
