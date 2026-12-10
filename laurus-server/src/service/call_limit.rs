//! The time limit and the cancellation of a search or suggest call (Issue
//! #1965).
//!
//! `run` runs the engine's work for a search call on a tokio task of its
//! own, and `run_blocking` the work of a suggest call, which does not
//! await, on a blocking thread. The work runs under an [`Interrupt`] with
//! the server's time limit ([`ServerConfig::search_timeout_ms`]) and a
//! [`CancelFlag`] that is raised when the call is dropped. The call answers
//! `DEADLINE_EXCEEDED` once its limit passes, and the work stops at its next
//! check and releases the read lock on the engine.
//!
//! A search awaits its embeddings on the task, holding no thread while it
//! waits, so that an embedder that runs its model with `spawn_blocking`
//! (ColBERT) does not wait for a blocking thread that searches hold. Its
//! synchronous part holds an async worker, as it did before the time
//! limit, until it ends or stops at the interrupt; the handler, on another
//! task, answers meanwhile.
//!
//! A client's deadline (`grpc-timeout`) is left to tonic, whose timeout
//! layer drops the call when it passes: the work stops the same way. tonic
//! answers it `CANCELLED` ("Timeout expired"), which a client seldom sees,
//! as gRPC clients count their deadline themselves and end the call first.
//!
//! [`ServerConfig::search_timeout_ms`]: crate::config::ServerConfig::search_timeout_ms

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use laurus::{CancelFlag, Engine, Interrupt, LaurusError};
use tokio::sync::{OwnedRwLockReadGuard, RwLock};
use tokio::time::Instant;
use tonic::Status;

use crate::convert::error;

/// The time limit of one call: when it passes, and what set it.
#[derive(Debug, Clone)]
pub(crate) struct CallLimit {
    /// When the call's time is up.
    deadline: Instant,
    /// What set the limit, as the error names it.
    name: String,
}

impl CallLimit {
    /// The server's time limit of `limit` for a call starting now, `None`
    /// without one, or with one too far off to keep.
    pub(crate) fn from_now(limit: Option<Duration>) -> Option<Self> {
        let limit = limit?;
        Some(Self {
            deadline: Instant::now().checked_add(limit)?,
            name: format!(
                "the server's time limit of {} ms; raise server.search_timeout_ms \
                 (--search-timeout-ms, LAURUS_SEARCH_TIMEOUT_MS), or set it to 0 for none",
                limit.as_millis()
            ),
        })
    }

    /// The status of a call past this limit, as the engine's
    /// [`LaurusError::DeadlineExceeded`] converts.
    fn exceeded(&self) -> Status {
        error::to_status(LaurusError::deadline_exceeded(format!(
            "the request ran past {}",
            self.name
        )))
    }
}

/// The open engine of `guard`.
///
/// # Errors
///
/// `FAILED_PRECONDITION` when no index is open.
#[allow(clippy::result_large_err)]
pub(crate) fn opened(guard: &Option<Engine>) -> Result<&Engine, Status> {
    guard
        .as_ref()
        .ok_or_else(|| Status::failed_precondition("No index is open"))
}

/// The interrupt of a call's work: the time left to `limit`'s deadline, if
/// any, and `flag`.
fn interrupt_for(limit: &Option<CallLimit>, flag: &CancelFlag) -> Interrupt {
    match limit {
        Some(limit) => Interrupt::after(
            limit.deadline.saturating_duration_since(Instant::now()),
            limit.name.clone(),
        ),
        None => Interrupt::never(),
    }
    .cancelled_by(flag)
}

/// `task`, ended with `DEADLINE_EXCEEDED` when `limit`'s deadline passes
/// first. A deadline already past ends it at its first poll.
async fn bounded<T>(
    limit: &Option<CallLimit>,
    task: impl Future<Output = Result<T, Status>>,
) -> Result<T, Status> {
    match limit {
        Some(limit) => tokio::time::timeout_at(limit.deadline, task)
            .await
            .unwrap_or_else(|_| Err(limit.exceeded())),
        None => task.await,
    }
}

/// The status of a task that panicked or was cancelled by the runtime.
fn task_failed(error: tokio::task::JoinError) -> Status {
    Status::internal(format!("the search task failed: {error}"))
}

/// Run `work`, a search, for a call under `limit`, and return what it
/// returns.
///
/// The read lock on the engine is taken, and `work` runs on a tokio task of
/// its own with the lock and an [`Interrupt`]: the time left to the
/// deadline, if any, and a [`CancelFlag`] raised when this future is dropped
/// or returns. When the deadline passes first, waiting for the lock
/// included, the call answers `DEADLINE_EXCEEDED` without waiting for the
/// work, and the work stops: awaiting (an embedding), it is dropped;
/// otherwise it sees the flag or the time limit at its next check. Either
/// way it releases the lock.
///
/// # Errors
///
/// `DEADLINE_EXCEEDED` past the deadline, `INTERNAL` when the task fails, or
/// what `work` returns.
pub(crate) async fn run<T, F, Fut>(
    engine: &Arc<RwLock<Option<Engine>>>,
    limit: Option<CallLimit>,
    work: F,
) -> Result<T, Status>
where
    T: Send + 'static,
    F: FnOnce(OwnedRwLockReadGuard<Option<Engine>>, Interrupt) -> Fut + Send + 'static,
    Fut: Future<Output = Result<T, Status>> + Send + 'static,
{
    let flag = CancelFlag::new();
    // Raised when this call ends or is dropped: its client cancelled it or
    // went away, or its deadline passed.
    let _raise = flag.raise_on_drop();
    // Dropped likewise, which ends the work while it awaits.
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let engine = Arc::clone(engine);
    let work_limit = limit.clone();
    let task = async move {
        let guard = engine.read_owned().await;
        let interrupt = interrupt_for(&work_limit, &flag);
        tokio::spawn(async move {
            tokio::select! {
                biased;
                _ = stopped => Err(Status::cancelled("the call was cancelled")),
                result = work(guard, interrupt) => result,
            }
        })
        .await
        .map_err(task_failed)?
    };
    let result = bounded(&limit, task).await;
    drop(stop);
    result
}

/// Run `work`, which does not await, for a call under `limit` on a blocking
/// thread, as [`run`] runs a search.
///
/// # Errors
///
/// As [`run`].
pub(crate) async fn run_blocking<T, F>(
    engine: &Arc<RwLock<Option<Engine>>>,
    limit: Option<CallLimit>,
    work: F,
) -> Result<T, Status>
where
    T: Send + 'static,
    F: FnOnce(OwnedRwLockReadGuard<Option<Engine>>, Interrupt) -> Result<T, Status>
        + Send
        + 'static,
{
    let flag = CancelFlag::new();
    // As in `run`: raised when this call ends or is dropped.
    let _raise = flag.raise_on_drop();
    let engine = Arc::clone(engine);
    let work_limit = limit.clone();
    let task = async move {
        let guard = engine.read_owned().await;
        let interrupt = interrupt_for(&work_limit, &flag);
        tokio::task::spawn_blocking(move || work(guard, interrupt))
            .await
            .map_err(task_failed)?
    };
    bounded(&limit, task).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_server_limit_runs_from_now_and_names_its_setting() {
        assert!(CallLimit::from_now(None).is_none());
        let before = Instant::now();
        let limit = CallLimit::from_now(Some(Duration::from_millis(500))).unwrap();
        assert!(limit.deadline >= before + Duration::from_millis(500));
        assert!(limit.deadline <= Instant::now() + Duration::from_millis(500));
        let status = limit.exceeded();
        assert_eq!(status.code(), tonic::Code::DeadlineExceeded);
        assert_eq!(
            status.message(),
            "Deadline exceeded: the request ran past the server's time limit of 500 ms; raise \
             server.search_timeout_ms (--search-timeout-ms, LAURUS_SEARCH_TIMEOUT_MS), or set \
             it to 0 for none"
        );
    }

    /// No engine, and a limit of `limit` from now.
    fn setup(limit: Option<Duration>) -> (Arc<RwLock<Option<Engine>>>, Option<CallLimit>) {
        let limit = limit.map(|limit| CallLimit {
            deadline: Instant::now() + limit,
            name: "the test's limit".to_string(),
        });
        (Arc::new(RwLock::new(None)), limit)
    }

    /// Whether the write lock is free within 5 seconds: the work released
    /// its read lock.
    async fn released(engine: &Arc<RwLock<Option<Engine>>>) -> bool {
        tokio::time::timeout(Duration::from_secs(5), engine.write())
            .await
            .is_ok()
    }

    /// The synchronous part of a search stops at its interrupt's flag,
    /// raised when the call is dropped.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_dropped_call_stops_its_synchronous_work() {
        let (engine, limit) = setup(None);
        let (started_tx, started) = std::sync::mpsc::channel();
        let (stopped_tx, stopped) = std::sync::mpsc::channel();
        let call = tokio::spawn({
            let engine = Arc::clone(&engine);
            async move {
                run(&engine, limit, move |guard, interrupt| async move {
                    // Held while the work runs, as a search holds it.
                    let _guard = guard;
                    started_tx.send(()).unwrap();
                    let begun = std::time::Instant::now();
                    while interrupt.check().is_ok() && begun.elapsed() < Duration::from_secs(5) {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    stopped_tx.send(interrupt.check().is_err()).unwrap();
                    Ok(())
                })
                .await
            }
        });
        tokio::task::spawn_blocking(move || started.recv().unwrap())
            .await
            .unwrap();
        call.abort();
        let saw_the_flag = tokio::task::spawn_blocking(move || stopped.recv().unwrap())
            .await
            .unwrap();
        assert!(saw_the_flag, "the work ran for 5 s without its flag");
        assert!(released(&engine).await);
    }

    /// A suggest, on its blocking thread, stops at its interrupt's flag,
    /// raised when the call is dropped.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_dropped_blocking_call_stops_its_work() {
        let (engine, limit) = setup(None);
        let (started_tx, started) = std::sync::mpsc::channel();
        let (stopped_tx, stopped) = std::sync::mpsc::channel();
        let call = tokio::spawn({
            let engine = Arc::clone(&engine);
            async move {
                run_blocking(&engine, limit, move |_guard, interrupt| {
                    started_tx.send(()).unwrap();
                    let begun = std::time::Instant::now();
                    while interrupt.check().is_ok() && begun.elapsed() < Duration::from_secs(5) {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    stopped_tx.send(interrupt.check().is_err()).unwrap();
                    Ok(())
                })
                .await
            }
        });
        tokio::task::spawn_blocking(move || started.recv().unwrap())
            .await
            .unwrap();
        call.abort();
        let saw_the_flag = tokio::task::spawn_blocking(move || stopped.recv().unwrap())
            .await
            .unwrap();
        assert!(saw_the_flag, "the work ran for 5 s without its flag");
        assert!(released(&engine).await);
    }

    /// Work that awaits is dropped when the call is.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_dropped_call_drops_its_awaiting_work() {
        let (engine, limit) = setup(None);
        let (started_tx, started) = tokio::sync::oneshot::channel();
        let call = tokio::spawn({
            let engine = Arc::clone(&engine);
            async move {
                run(&engine, limit, move |guard, _interrupt| async move {
                    // Held while the work awaits, as a search holds it.
                    let _guard = guard;
                    started_tx.send(()).unwrap();
                    std::future::pending::<Result<(), Status>>().await
                })
                .await
            }
        });
        started.await.unwrap();
        call.abort();
        assert!(released(&engine).await);
    }

    /// Past its deadline, a call answers `DEADLINE_EXCEEDED` without waiting
    /// for its work, which is dropped; one already past it answers without
    /// waiting for the lock.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_call_past_its_deadline_answers_and_drops_its_work() {
        let (engine, limit) = setup(Some(Duration::from_millis(100)));
        let status = tokio::time::timeout(
            Duration::from_secs(10),
            run(&engine, limit, |guard, _interrupt| async move {
                // Held while the work awaits, as a search holds it.
                let _guard = guard;
                std::future::pending::<Result<(), Status>>().await
            }),
        )
        .await
        .expect("the call outlived its deadline")
        .unwrap_err();
        assert_eq!(status.code(), tonic::Code::DeadlineExceeded, "{status:?}");
        assert_eq!(
            status.message(),
            "Deadline exceeded: the request ran past the test's limit"
        );
        assert!(released(&engine).await);

        let (engine, limit) = setup(Some(Duration::ZERO));
        let _writer = engine.write().await;
        let status = tokio::time::timeout(
            Duration::from_secs(5),
            run(&engine, limit, |_guard, _interrupt| async move { Ok(()) }),
        )
        .await
        .expect("waited for the lock")
        .unwrap_err();
        assert_eq!(status.code(), tonic::Code::DeadlineExceeded, "{status:?}");
    }
}
