//! The time limit and the cancellation of one search or suggest (Issue
//! #1965).
//!
//! An [`Interrupt`] is handed to [`Engine::search_with`],
//! [`Engine::search_batch_with`] or [`Engine::suggest_with`] beside the
//! request: a time limit, a [`CancelFlag`], both, or neither
//! ([`Interrupt::never`]). It belongs to the call rather than to the
//! request, as who waits and until when is not part of what is searched.
//!
//! The work checks it as it goes and stops with
//! [`LaurusError::DeadlineExceeded`] or [`LaurusError::OperationCancelled`]:
//!
//! - The engine checks it at the start, after each await (an embedding),
//!   and between its stages: each round of a grouped search, each rescored
//!   candidate, each hit it resolves or highlights, each token of a
//!   suggest.
//! - The lexical scan loops get it as an argument, as the lexical
//!   `timeout_ms` reached them (Issue #600), and check it every
//!   [`CHECK_INTERVAL`] documents.
//! - The loops behind the query traits, such as the walk over a field's
//!   terms that expands a wildcard or a fuzzy term or that a spelling
//!   suggestion takes, a filter's documents, and the vector searchers, read
//!   the thread's current interrupt. Every place that starts that work sets
//!   it with [`Interrupt::enter`], and so does every rayon job on those
//!   paths, so that a job a worker runs while it waits for another
//!   request's job reads its own.
//!
//! The clock is read only at a check, and on `wasm32`, where the clock
//! reports no time passing, only a zero time limit is ever reached there.
//!
//! [`Engine::search_with`]: crate::Engine::search_with
//! [`Engine::search_batch_with`]: crate::Engine::search_batch_with
//! [`Engine::suggest_with`]: crate::Engine::suggest_with

use std::cell::RefCell;
use std::marker::PhantomData;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::error::{LaurusError, Result};
use crate::util::time::Timer;

/// How many units of work (documents read, dictionary keys visited) a loop
/// does between two checks of its interrupt.
pub(crate) const CHECK_INTERVAL: u64 = 2048;

/// A flag that cancels the searches and suggests whose [`Interrupt`] holds
/// it, once raised.
///
/// Clones share the flag. Raising it is permanent: a search started with a
/// raised flag stops at its first check.
///
/// # Example
///
/// ```
/// use laurus::{CancelFlag, Interrupt};
///
/// let flag = CancelFlag::new();
/// let interrupt = Interrupt::never().cancelled_by(&flag);
/// // Hand `interrupt` to `Engine::search_with`, and from elsewhere:
/// flag.raise();
/// assert!(flag.is_raised());
/// # drop(interrupt);
/// ```
#[derive(Debug, Clone, Default)]
pub struct CancelFlag(Arc<AtomicBool>);

impl CancelFlag {
    /// A flag that is not raised.
    pub fn new() -> Self {
        Self::default()
    }

    /// Raise the flag: the work that holds it stops at its next check.
    pub fn raise(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    /// Whether the flag is raised.
    pub fn is_raised(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }

    /// A guard that raises the flag when it is dropped.
    ///
    /// A caller that awaits a search holds it, so that the search stops when
    /// the caller is dropped, as a server's handler is when its client goes
    /// away or its deadline passes.
    pub fn raise_on_drop(&self) -> RaiseOnDrop {
        RaiseOnDrop(self.clone())
    }
}

/// Raises its [`CancelFlag`] when dropped (see
/// [`CancelFlag::raise_on_drop`]).
#[must_use = "the flag is raised as soon as the guard is dropped"]
#[derive(Debug)]
pub struct RaiseOnDrop(CancelFlag);

impl Drop for RaiseOnDrop {
    fn drop(&mut self) {
        self.0.raise();
    }
}

/// When a search or a suggest stops: a time limit, a [`CancelFlag`], both,
/// or neither.
///
/// [`Engine::search`](crate::Engine::search) and its kin run with
/// [`Interrupt::never`]; [`Engine::search_with`](crate::Engine::search_with)
/// and its kin take one. A time limit runs from when the interrupt is made.
/// The work stops at the first check after the flag is raised or the limit
/// is reached, with [`LaurusError::OperationCancelled`] or
/// [`LaurusError::DeadlineExceeded`]; the flag is checked first.
///
/// # Example
///
/// ```
/// use std::time::Duration;
///
/// use laurus::{CancelFlag, Interrupt};
///
/// let flag = CancelFlag::new();
/// let interrupt = Interrupt::after(Duration::from_secs(5), "the caller's limit of 5 s")
///     .cancelled_by(&flag);
/// # drop(interrupt);
/// ```
#[derive(Debug, Clone, Default)]
pub struct Interrupt {
    /// The time limit, if any.
    limit: Option<TimeLimit>,
    /// The cancellation flag, if any.
    flag: Option<CancelFlag>,
}

/// A time limit: `budget` from `start`.
#[derive(Debug, Clone)]
struct TimeLimit {
    /// When the limit started.
    start: Timer,
    /// How long the work may run from `start`.
    budget: Duration,
    /// What set the limit, as [`LaurusError::DeadlineExceeded`] names it.
    name: Arc<str>,
}

impl TimeLimit {
    /// The time left before the limit.
    fn remaining(&self) -> Duration {
        self.budget.saturating_sub(self.start.elapsed())
    }

    /// Whether the limit is reached. Inclusive, so that a zero budget is
    /// reached even where the clock has not moved (Issue #1227).
    fn reached(&self) -> bool {
        self.start.elapsed() >= self.budget
    }
}

impl Interrupt {
    /// No time limit and no flag: the work runs to its end.
    pub const fn never() -> Self {
        Self {
            limit: None,
            flag: None,
        }
    }

    /// A time limit of `budget` from now, with no flag.
    ///
    /// # Arguments
    ///
    /// * `budget` - How long the work may run.
    /// * `name` - What set the limit, for the error, such as `"the caller's
    ///   limit of 5 s"`: the work stops with
    ///   [`LaurusError::DeadlineExceeded`]`("the request ran past <name>")`.
    pub fn after(budget: Duration, name: impl Into<String>) -> Self {
        Self {
            limit: Some(TimeLimit {
                start: Timer::now(),
                budget,
                name: Arc::from(name.into()),
            }),
            flag: None,
        }
    }

    /// This interrupt, stopping also once `flag` is raised.
    pub fn cancelled_by(mut self, flag: &CancelFlag) -> Self {
        self.flag = Some(flag.clone());
        self
    }

    /// Whether this interrupt has neither a time limit nor a flag.
    pub(crate) fn is_never(&self) -> bool {
        self.limit.is_none() && self.flag.is_none()
    }

    /// Return an error if the flag is raised or the time limit is reached.
    ///
    /// The engine calls it as its work goes; a caller can call it in work of
    /// its own that runs under the same interrupt.
    ///
    /// # Errors
    ///
    /// [`LaurusError::OperationCancelled`] when the flag is raised, else
    /// [`LaurusError::DeadlineExceeded`] naming the limit when it is reached.
    pub fn check(&self) -> Result<()> {
        if let Some(flag) = &self.flag
            && flag.is_raised()
        {
            return Err(LaurusError::OperationCancelled(
                "the request was cancelled".to_string(),
            ));
        }
        if let Some(limit) = &self.limit
            && limit.reached()
        {
            return Err(LaurusError::DeadlineExceeded(format!(
                "the request ran past {}",
                limit.name
            )));
        }
        Ok(())
    }

    /// [`Self::check`] at `site`, which tests can trip and observe.
    #[inline]
    pub(crate) fn check_at(&self, site: Site) -> Result<()> {
        #[cfg(test)]
        test_hooks::before_check(self, site);
        let result = self.check();
        #[cfg(test)]
        if result.is_err() {
            test_hooks::stopped(self, site);
        }
        #[cfg(not(test))]
        let _ = site;
        result
    }

    /// [`Self::check_at`] when `count`, a loop's running count of units of
    /// work, is a multiple of [`CHECK_INTERVAL`]: at the first unit, and
    /// every [`CHECK_INTERVAL`] after it.
    #[inline]
    pub(crate) fn check_every(&self, site: Site, count: u64) -> Result<()> {
        if count.is_multiple_of(CHECK_INTERVAL) {
            self.check_at(site)
        } else {
            Ok(())
        }
    }

    /// This interrupt with its time limit brought forward to `budget` from
    /// now, when that is sooner, as the lexical `timeout_ms` brings it.
    ///
    /// # Arguments
    ///
    /// * `budget` - The time the work may take from now.
    /// * `name` - What sets that limit, made only when it is the sooner.
    pub(crate) fn tightened(&self, budget: Duration, name: impl FnOnce() -> String) -> Self {
        let sooner = self
            .limit
            .as_ref()
            .is_none_or(|limit| budget < limit.remaining());
        if !sooner {
            return self.clone();
        }
        Self {
            limit: Some(TimeLimit {
                start: Timer::now(),
                budget,
                name: Arc::from(name()),
            }),
            flag: self.flag.clone(),
        }
    }

    /// Make this interrupt the thread's current one until the guard is
    /// dropped, when the one before it is restored.
    ///
    /// The guard is not `Send`, so that it is dropped on the thread it set:
    /// an async function sets it only around work that does not await.
    pub(crate) fn enter(&self) -> Entered {
        let previous = CURRENT.with(|current| current.replace(self.clone()));
        Entered {
            previous: Some(previous),
            _not_send: PhantomData,
        }
    }

    /// [`Self::enter`] with `interrupt`, or with [`Interrupt::never`] when it
    /// is `None`: a rayon job always sets the interrupt of the work it does,
    /// so that it never reads another request's.
    pub(crate) fn enter_or_never(interrupt: Option<&Interrupt>) -> Entered {
        match interrupt {
            Some(interrupt) => interrupt.enter(),
            None => Interrupt::never().enter(),
        }
    }

    /// The thread's current interrupt, [`Interrupt::never`] where none is
    /// set.
    pub(crate) fn current() -> Interrupt {
        CURRENT.with(|current| current.borrow().clone())
    }

    /// [`Self::check_at`] with the thread's current interrupt.
    pub(crate) fn check_current(site: Site) -> Result<()> {
        CURRENT.with(|current| current.borrow().check_at(site))
    }

    /// [`Self::check_every`] with the thread's current interrupt.
    #[inline]
    pub(crate) fn check_current_every(site: Site, count: u64) -> Result<()> {
        if count.is_multiple_of(CHECK_INTERVAL) {
            Self::check_current(site)
        } else {
            Ok(())
        }
    }

    /// [`Self::check_current`] once `unchecked`, the units of work done since
    /// the last check, reaches [`CHECK_INTERVAL`], resetting it then: for a
    /// loop whose steps each do many units, such as reading a posting list
    /// whole, which adds each step's units to `unchecked`.
    #[inline]
    pub(crate) fn check_current_after(site: Site, unchecked: &mut u64) -> Result<()> {
        if *unchecked >= CHECK_INTERVAL {
            *unchecked = 0;
            Self::check_current(site)
        } else {
            Ok(())
        }
    }
}

thread_local! {
    /// The interrupt of the work this thread is doing (see
    /// [`Interrupt::enter`]).
    static CURRENT: RefCell<Interrupt> = const { RefCell::new(Interrupt::never()) };
}

/// Restores the thread's previous interrupt when dropped (see
/// [`Interrupt::enter`]).
#[must_use = "the interrupt is unset as soon as the guard is dropped"]
pub(crate) struct Entered {
    /// The interrupt to restore.
    previous: Option<Interrupt>,
    /// Keeps the guard on the thread whose interrupt it set.
    _not_send: PhantomData<*const ()>,
}

impl Drop for Entered {
    fn drop(&mut self) {
        if let Some(previous) = self.previous.take() {
            // The thread may be exiting, its local already gone.
            let _ = CURRENT.try_with(|current| current.replace(previous));
        }
    }
}

/// Where an interrupt is checked, for the tests that trip a check and see
/// where the work stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Site {
    /// The start of a search or a suggest.
    Start,
    /// Right after a search awaits an embedding: the rescore query's, the
    /// DSL's vector clauses', a `DslWithVectors` payload's, or a vector
    /// payload's.
    Embedded,
    /// The documents of a filter, read into a set.
    Filter,
    /// The start of the walk over a field's terms that a multi-term query or
    /// a spelling suggestion takes.
    Terms,
    /// That walk, at every so many dictionary blocks it moves into, whether
    /// it visits their keys or passes over them.
    TermBlocks,
    /// A term whose posting list a multi-term query reads whole, once the
    /// lists read since the last check hold [`CHECK_INTERVAL`] documents, or
    /// before every term in a segment that builds the lists from its stored
    /// documents.
    Postings,
    /// A lexical scan loop, at each document read.
    Scan,
    /// Counting a lexical query's matches.
    Count,
    /// The search of one vector segment.
    VectorSegment,
    /// A brute-force vector scan, every so many candidates.
    VectorScan,
    /// An HNSW graph walk, at each node taken from the frontier.
    Hnsw,
    /// Each candidate a rescore scores.
    Rescore,
    /// Each round of a grouped search.
    GroupRound,
    /// The documents of a page of hits, before they are read.
    Resolve,
    /// Each hit highlighted.
    Highlight,
    /// Each token of a suggest.
    SuggestToken,
}

#[cfg(test)]
pub(crate) mod test_hooks {
    //! Trip a check at one site, and see the sites whose checks stopped the
    //! work, for the interrupts that hold a given flag.

    use std::sync::{Arc, Mutex, MutexGuard};

    use super::{CancelFlag, Interrupt, Site};

    /// One armed flag.
    struct Armed {
        /// The flag's address, which its clones share.
        flag: usize,
        /// The site whose first check raises the flag.
        site: Option<Site>,
        /// The sites whose checks returned an error, in order, each once.
        stops: Vec<Site>,
    }

    static ARMED: Mutex<Vec<Armed>> = Mutex::new(Vec::new());

    /// The armed flags, whether or not a test panicked holding them.
    fn armed() -> MutexGuard<'static, Vec<Armed>> {
        ARMED
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn address(flag: &CancelFlag) -> usize {
        Arc::as_ptr(&flag.0) as usize
    }

    /// Raise `flag` at the first check at `site` (or never, with `None`),
    /// and record the sites whose checks stop the work, until the returned
    /// handle is dropped.
    pub(crate) fn arm(flag: &CancelFlag, site: Option<Site>) -> ArmedFlag {
        armed().push(Armed {
            flag: address(flag),
            site,
            stops: Vec::new(),
        });
        ArmedFlag(address(flag))
    }

    /// Unarms its flag when dropped.
    pub(crate) struct ArmedFlag(usize);

    impl ArmedFlag {
        /// The sites whose checks returned an error so far, in order, each
        /// once.
        pub(crate) fn stops(&self) -> Vec<Site> {
            armed()
                .iter()
                .find(|armed| armed.flag == self.0)
                .map(|armed| armed.stops.clone())
                .unwrap_or_default()
        }
    }

    impl Drop for ArmedFlag {
        fn drop(&mut self) {
            armed().retain(|armed| armed.flag != self.0);
        }
    }

    pub(super) fn before_check(interrupt: &Interrupt, site: Site) {
        let Some(flag) = &interrupt.flag else {
            return;
        };
        let guard = armed();
        if guard
            .iter()
            .any(|armed| armed.flag == address(flag) && armed.site == Some(site))
        {
            flag.raise();
        }
    }

    pub(super) fn stopped(interrupt: &Interrupt, site: Site) {
        let Some(flag) = &interrupt.flag else {
            return;
        };
        let mut guard = armed();
        if let Some(armed) = guard.iter_mut().find(|armed| armed.flag == address(flag))
            && !armed.stops.contains(&site)
        {
            armed.stops.push(site);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn never_passes_and_is_never() {
        let interrupt = Interrupt::never();
        assert!(interrupt.is_never());
        interrupt.check().unwrap();
        assert!(!Interrupt::after(Duration::from_secs(60), "a limit").is_never());
        assert!(
            !Interrupt::never()
                .cancelled_by(&CancelFlag::new())
                .is_never()
        );
    }

    #[test]
    fn a_raised_flag_cancels() {
        let flag = CancelFlag::new();
        let interrupt = Interrupt::never().cancelled_by(&flag);
        interrupt.check().unwrap();
        flag.clone().raise();
        let err = interrupt.check().unwrap_err();
        assert!(
            matches!(&err, LaurusError::OperationCancelled(message) if message == "the request was cancelled"),
            "{err:?}"
        );
    }

    #[test]
    fn a_zero_limit_is_reached_and_named() {
        let err = Interrupt::after(Duration::ZERO, "the caller's limit of 0 ms")
            .check()
            .unwrap_err();
        assert!(
            matches!(&err, LaurusError::DeadlineExceeded(message)
                if message == "the request ran past the caller's limit of 0 ms"),
            "{err:?}"
        );
        Interrupt::after(Duration::from_secs(3600), "an hour")
            .check()
            .unwrap();
    }

    #[test]
    fn the_flag_is_checked_before_the_clock() {
        let flag = CancelFlag::new();
        flag.raise();
        let err = Interrupt::after(Duration::ZERO, "a limit")
            .cancelled_by(&flag)
            .check()
            .unwrap_err();
        assert!(matches!(err, LaurusError::OperationCancelled(_)), "{err:?}");
    }

    #[test]
    fn check_every_reads_the_first_unit_and_every_interval() {
        let spent = Interrupt::after(Duration::ZERO, "a limit");
        assert!(spent.check_every(Site::Scan, 0).is_err());
        assert!(spent.check_every(Site::Scan, 1).is_ok());
        assert!(spent.check_every(Site::Scan, CHECK_INTERVAL - 1).is_ok());
        assert!(spent.check_every(Site::Scan, CHECK_INTERVAL).is_err());
    }

    #[test]
    fn check_current_after_reads_once_the_work_reaches_the_interval_and_resets_it() {
        let _spent = Interrupt::after(Duration::ZERO, "a limit").enter();
        let mut unchecked = CHECK_INTERVAL - 1;
        assert!(Interrupt::check_current_after(Site::Postings, &mut unchecked).is_ok());
        assert_eq!(unchecked, CHECK_INTERVAL - 1, "below the interval, kept");
        unchecked += 1;
        assert!(Interrupt::check_current_after(Site::Postings, &mut unchecked).is_err());
        assert_eq!(unchecked, 0, "checked, reset");
        unchecked = 5 * CHECK_INTERVAL;
        assert!(Interrupt::check_current_after(Site::Postings, &mut unchecked).is_err());
        assert_eq!(unchecked, 0, "past the interval, reset");
    }

    #[test]
    fn tightened_keeps_the_sooner_limit_and_the_flag() {
        let flag = CancelFlag::new();
        let hour = Interrupt::after(Duration::from_secs(3600), "an hour").cancelled_by(&flag);
        // Sooner: the new limit, named by the new name.
        let err = hour
            .tightened(Duration::ZERO, || {
                "the lexical timeout_ms of 0 ms".to_string()
            })
            .check()
            .unwrap_err();
        assert!(
            matches!(&err, LaurusError::DeadlineExceeded(message)
                if message == "the request ran past the lexical timeout_ms of 0 ms"),
            "{err:?}"
        );
        // Later: the old limit stays, and the name is not made.
        let spent = Interrupt::after(Duration::ZERO, "the server's limit");
        let err = spent
            .tightened(Duration::from_secs(3600), || unreachable!())
            .check()
            .unwrap_err();
        assert!(
            matches!(&err, LaurusError::DeadlineExceeded(message) if message.ends_with("the server's limit")),
            "{err:?}"
        );
        // No limit before: the new one.
        assert!(
            Interrupt::never()
                .tightened(Duration::ZERO, || "a limit".to_string())
                .check()
                .is_err()
        );
        // The flag is kept.
        let tightened = hour.tightened(Duration::from_secs(60), || "a minute".to_string());
        flag.raise();
        assert!(matches!(
            tightened.check(),
            Err(LaurusError::OperationCancelled(_))
        ));
    }

    #[test]
    fn enter_sets_the_current_interrupt_and_restores_the_one_before() {
        Interrupt::check_current(Site::Terms).unwrap();
        let outer = Interrupt::after(Duration::ZERO, "the outer limit");
        {
            let _outer = outer.enter();
            assert!(Interrupt::check_current(Site::Terms).is_err());
            {
                let _inner = Interrupt::never().enter();
                Interrupt::check_current(Site::Terms).unwrap();
            }
            assert!(Interrupt::check_current(Site::Terms).is_err());
            {
                let _none = Interrupt::enter_or_never(None);
                Interrupt::check_current(Site::Terms).unwrap();
            }
            {
                let _some = Interrupt::enter_or_never(Some(&outer));
                assert!(Interrupt::current().check().is_err());
            }
        }
        Interrupt::check_current(Site::Terms).unwrap();
    }

    #[test]
    fn enter_restores_the_interrupt_before_after_a_panic() {
        let result = std::panic::catch_unwind(|| {
            let _entered = Interrupt::after(Duration::ZERO, "a limit").enter();
            panic!("in the work");
        });
        assert!(result.is_err());
        Interrupt::check_current(Site::Terms).unwrap();
    }

    #[test]
    fn raise_on_drop_raises_the_flag() {
        let flag = CancelFlag::new();
        {
            let _raise = flag.raise_on_drop();
            assert!(!flag.is_raised());
        }
        assert!(flag.is_raised());
    }

    #[test]
    fn an_armed_site_raises_the_flag_and_is_recorded() {
        let flag = CancelFlag::new();
        let armed = test_hooks::arm(&flag, Some(Site::Terms));
        let interrupt = Interrupt::never().cancelled_by(&flag);
        interrupt.check_at(Site::Scan).unwrap();
        assert!(interrupt.check_at(Site::Terms).is_err());
        assert!(interrupt.check_at(Site::Scan).is_err());
        assert!(interrupt.check_at(Site::Terms).is_err());
        assert_eq!(armed.stops(), [Site::Terms, Site::Scan]);
    }
}
