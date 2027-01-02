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
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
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
    /// A sooner time limit for a search that allows partial results, set by
    /// [`Self::partial_results_after`] (Issue #1980).
    partial_limit: Option<TimeLimit>,
    /// The record of where a search that allows partial results was cut
    /// (Issue #1980); `None` for any other work.
    cuts: Option<Cuts>,
}

/// The record a search that allows partial results keeps of its first cut,
/// shared by every interrupt derived from its own (Issue #1980).
#[derive(Debug, Clone)]
struct Cuts {
    /// The first check that reached the time limit.
    first: Arc<OnceLock<Cut>>,
    /// Whether a loop under this interrupt keeps what it collected when the
    /// time limit is reached, rather than failing: `false` under
    /// [`Interrupt::strict`].
    keep: bool,
}

/// Where a search that allows partial results reached its time limit
/// (Issue #1980).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Cut {
    /// The site of the check, if it had one.
    pub(crate) site: Option<Site>,
    /// The time limit's message, as [`LaurusError::DeadlineExceeded`]
    /// carries it.
    pub(crate) message: String,
}

impl Cut {
    /// The reason a partial response gives: the limit and the stage cut,
    /// such as `"the request ran past the lexical timeout_ms of 50 ms while
    /// scanning postings"`.
    pub(crate) fn reason(&self) -> String {
        match self.site {
            Some(site) => format!("{} {}", self.message, site.stage()),
            None => self.message.clone(),
        }
    }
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
            partial_limit: None,
            cuts: None,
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
            ..Self::never()
        }
    }

    /// This interrupt, stopping also once `flag` is raised.
    pub fn cancelled_by(mut self, flag: &CancelFlag) -> Self {
        self.flag = Some(flag.clone());
        self
    }

    /// This interrupt, with a sooner time limit of `budget` from now for a
    /// search that allows partial results
    /// ([`SearchRequest::allow_partial_results`](crate::SearchRequest::allow_partial_results)),
    /// so that the search stops in time to return what it collected before
    /// the caller's own limit (Issue #1980). Any other work ignores it.
    ///
    /// # Arguments
    ///
    /// * `budget` - How long a search that allows partial results may run.
    /// * `name` - What set the limit, as the response's reason names it,
    ///   such as `"90% of the server's time limit of 30000 ms"`.
    pub fn partial_results_after(mut self, budget: Duration, name: impl Into<String>) -> Self {
        self.partial_limit = Some(TimeLimit {
            start: Timer::now(),
            budget,
            name: Arc::from(name.into()),
        });
        self
    }

    /// The interrupt of a search that allows partial results (Issue #1980):
    /// the sooner of this interrupt's limit and its partial limit, the same
    /// flag, and a record of the first cut, in which loops keep what they
    /// collected when the limit is reached. The record is this interrupt's
    /// own when it has one, so that a search run inside another, such as a
    /// spelling correction's, marks the one it runs in; a fresh one
    /// otherwise.
    pub(crate) fn for_partial_results(&self) -> Self {
        let limit = match (&self.limit, &self.partial_limit) {
            (Some(limit), Some(partial)) if partial.remaining() < limit.remaining() => {
                Some(partial.clone())
            }
            (Some(limit), _) => Some(limit.clone()),
            (None, partial) => partial.clone(),
        };
        Self {
            limit,
            flag: self.flag.clone(),
            partial_limit: None,
            cuts: Some(Cuts {
                first: self
                    .cuts
                    .as_ref()
                    .map_or_else(Arc::default, |cuts| Arc::clone(&cuts.first)),
                keep: true,
            }),
        }
    }

    /// This interrupt, recording a cut in the same record but failing at
    /// it rather than keeping: for work whose partial result would be
    /// wrong, such as a Boolean query's `MUST_NOT` clause, whose caller
    /// then takes no hits from it (Issue #1980). Any other interrupt is
    /// returned as it is.
    pub(crate) fn strict(&self) -> Self {
        let mut strict = self.clone();
        if let Some(cuts) = &mut strict.cuts {
            cuts.keep = false;
        }
        strict
    }

    /// This interrupt without its time limits: the flag, and the record of
    /// the cut, only. A search that allows partial results reads its page's
    /// documents under it, as the page is bounded (Issue #1980).
    pub(crate) fn flag_only(&self) -> Self {
        Self {
            limit: None,
            flag: self.flag.clone(),
            partial_limit: None,
            cuts: self.cuts.clone(),
        }
    }

    /// Whether a loop under this interrupt keeps what it collected when its
    /// time limit is reached (Issue #1980).
    pub(crate) fn accepts_partial_results(&self) -> bool {
        self.cuts.as_ref().is_some_and(|cuts| cuts.keep)
    }

    /// Where the search was cut, if it allows partial results and was.
    pub(crate) fn cut(&self) -> Option<&Cut> {
        self.cuts.as_ref().and_then(|cuts| cuts.first.get())
    }

    /// `Ok` when `err` is a reached time limit and this interrupt keeps
    /// what was collected, so that the loop that met it can stop with its
    /// hits; `err` otherwise (Issue #1980).
    ///
    /// # Errors
    ///
    /// `err`, unless it is kept.
    #[cold]
    #[inline(never)]
    pub(crate) fn keep_at_cut(&self, err: LaurusError) -> Result<()> {
        if self.accepts_partial_results() && matches!(err, LaurusError::DeadlineExceeded(_)) {
            Ok(())
        } else {
            Err(err)
        }
    }

    /// Whether the thread's current interrupt keeps what was collected at
    /// its time limit (Issue #1980).
    pub(crate) fn current_accepts_partial_results() -> bool {
        CURRENT.with(|current| current.borrow().accepts_partial_results())
    }

    /// [`Self::keep_at_cut`] with the thread's current interrupt.
    ///
    /// # Errors
    ///
    /// `err`, unless it is kept.
    #[cold]
    #[inline(never)]
    pub(crate) fn keep_current_at_cut(err: LaurusError) -> Result<()> {
        CURRENT.with(|current| current.borrow().keep_at_cut(err))
    }

    /// `result`, with a reached time limit taken as no result, when this
    /// interrupt keeps what was collected: for the boundary above work run
    /// under [`Self::strict`] (Issue #1980).
    ///
    /// # Errors
    ///
    /// The error of `result`, unless it is a reached time limit kept.
    pub(crate) fn absorb_cut<T: Default>(&self, result: Result<T>) -> Result<T> {
        match result {
            Err(LaurusError::DeadlineExceeded(_)) if self.accepts_partial_results() => {
                Ok(T::default())
            }
            other => other,
        }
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
        self.check_site(None, false)
    }

    /// [`Self::check`] at `site`, which tests can trip and observe.
    #[inline]
    pub(crate) fn check_at(&self, site: Site) -> Result<()> {
        #[cfg(test)]
        let expired = test_hooks::before_check(self, site);
        #[cfg(not(test))]
        let expired = false;
        let result = self.check_site(Some(site), expired);
        #[cfg(test)]
        if result.is_err() {
            test_hooks::stopped(self, site);
        }
        result
    }

    /// The body of [`Self::check`] and [`Self::check_at`]: the flag first,
    /// then the time limit, reached also when a test made it `expired`.
    #[inline]
    fn check_site(&self, site: Option<Site>, expired: bool) -> Result<()> {
        if let Some(flag) = &self.flag
            && flag.is_raised()
        {
            return Err(LaurusError::OperationCancelled(
                "the request was cancelled".to_string(),
            ));
        }
        if let Some(limit) = &self.limit
            && (expired || limit.reached())
        {
            return Err(self.reached(limit, site));
        }
        Ok(())
    }

    /// The error of a reached time limit, recorded as the first cut of a
    /// search that allows partial results (Issue #1980). Out of line, so
    /// that a check that passes does no more than before.
    #[cold]
    #[inline(never)]
    fn reached(&self, limit: &TimeLimit, site: Option<Site>) -> LaurusError {
        let message = format!("the request ran past {}", limit.name);
        if let Some(cuts) = &self.cuts {
            cuts.first.get_or_init(|| Cut {
                site,
                message: message.clone(),
            });
        }
        LaurusError::DeadlineExceeded(message)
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
        let mut tightened = self.clone();
        if sooner {
            // The record of a cut and the partial limit go with it
            // (Issue #1980).
            tightened.limit = Some(TimeLimit {
                start: Timer::now(),
                budget,
                name: Arc::from(name()),
            });
        }
        tightened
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
    /// The documents nearest to a center, as a nearest query looks for them:
    /// once the points read since the last check, in the order of their
    /// distance, are [`CHECK_INTERVAL`], and at every so many documents
    /// matched or measured (Issue #2142).
    Nearest,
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

impl Site {
    /// What the work was doing at this site, as a partial response's reason
    /// says it (Issue #1980).
    pub(crate) fn stage(self) -> &'static str {
        match self {
            Site::Start => "before the search started",
            Site::Embedded => "while embedding the query",
            Site::Filter => "while reading the filter's documents",
            Site::Terms | Site::TermBlocks => "while expanding the query's terms",
            Site::Postings => "while reading the postings of the query's terms",
            Site::Nearest => "while looking for the nearest documents",
            Site::Scan => "while scanning postings",
            Site::Count => "while counting matches",
            Site::VectorSegment => "while searching vector segments",
            Site::VectorScan => "while scanning vectors",
            Site::Hnsw => "while walking the HNSW graph",
            Site::Rescore => "while rescoring",
            Site::GroupRound => "before widening the groups",
            Site::Resolve => "before reading the page's documents",
            Site::Highlight => "while highlighting",
            Site::SuggestToken => "while suggesting",
        }
    }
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
        /// The site and the count of its checks from which the interrupt's
        /// time limit is reached, and whether it is then reached at every
        /// site or at that site only (Issue #1980).
        expire: Option<(Site, usize, bool)>,
        /// The checks at the `expire` site so far.
        seen: usize,
        /// Whether the time limit is reached: from the `expire` check on, at
        /// every site, as real time would be.
        expired: bool,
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
            expire: None,
            seen: 0,
            expired: false,
            stops: Vec::new(),
        });
        ArmedFlag(address(flag))
    }

    /// Make the time limit of the interrupts that hold `flag` reached from
    /// the `nth` check at `site` (1 for the first) on, at that check and at
    /// every check after it, whatever its site, without raising `flag`; and
    /// record the sites whose checks stop the work, until the returned
    /// handle is dropped (Issue #1980). The interrupts need a time limit,
    /// whose name the error and the cut carry.
    pub(crate) fn expire(flag: &CancelFlag, site: Site, nth: usize) -> ArmedFlag {
        expire_where(flag, site, nth, true)
    }

    /// [`expire`], with the time limit reached at `site`'s checks only, so
    /// that a test can cut one part of a search while another runs to its
    /// end, as a part slower than the rest would be.
    pub(crate) fn expire_only(flag: &CancelFlag, site: Site, nth: usize) -> ArmedFlag {
        expire_where(flag, site, nth, false)
    }

    fn expire_where(flag: &CancelFlag, site: Site, nth: usize, everywhere: bool) -> ArmedFlag {
        armed().push(Armed {
            flag: address(flag),
            site: None,
            expire: Some((site, nth, everywhere)),
            seen: 0,
            expired: false,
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

    /// Raise the flag armed at `site`, and tell whether the time limit
    /// expired by [`expire`] is reached.
    pub(super) fn before_check(interrupt: &Interrupt, site: Site) -> bool {
        let Some(flag) = &interrupt.flag else {
            return false;
        };
        let mut guard = armed();
        if guard
            .iter()
            .any(|armed| armed.flag == address(flag) && armed.site == Some(site))
        {
            flag.raise();
        }
        let mut expired = false;
        for armed in guard.iter_mut().filter(|armed| armed.flag == address(flag)) {
            let Some((at, nth, everywhere)) = armed.expire else {
                continue;
            };
            if !armed.expired && at == site {
                armed.seen += 1;
                armed.expired = armed.seen >= nth;
            }
            expired |= armed.expired && (everywhere || at == site);
        }
        expired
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

    /// Issue #1980: the expire hook reaches the time limit at the nth check
    /// at its site and at every check after it, without raising the flag.
    #[test]
    fn an_expired_site_reaches_the_limit_from_its_nth_check_on() {
        let flag = CancelFlag::new();
        let interrupt =
            Interrupt::after(Duration::from_secs(3600), "the test's limit").cancelled_by(&flag);
        let armed = test_hooks::expire(&flag, Site::Scan, 2);
        interrupt.check_at(Site::Terms).unwrap();
        interrupt.check_at(Site::Scan).unwrap();
        let err = interrupt.check_at(Site::Scan).unwrap_err();
        assert!(
            matches!(&err, LaurusError::DeadlineExceeded(message)
                if message == "the request ran past the test's limit"),
            "{err:?}"
        );
        assert!(
            interrupt.check_at(Site::Terms).is_err(),
            "every later check"
        );
        assert!(!flag.is_raised());
        assert_eq!(armed.stops(), [Site::Scan, Site::Terms]);
    }

    /// Issue #1980: a search that allows partial results records its first
    /// cut once, with its site, in a record its strict and tightened copies
    /// share; it keeps what it collected at a reached limit, while a strict
    /// copy fails; a raised flag is never kept nor recorded.
    #[test]
    fn a_cut_is_recorded_once_and_kept_only_in_keep_mode() {
        let flag = CancelFlag::new();
        let interrupt = Interrupt::after(Duration::ZERO, "a zero limit")
            .cancelled_by(&flag)
            .for_partial_results();
        assert!(interrupt.accepts_partial_results());
        assert!(interrupt.cut().is_none());
        let strict = interrupt.strict();
        assert!(!strict.accepts_partial_results());
        let tightened = interrupt.tightened(Duration::from_secs(1), || "unused".to_string());

        let err = strict.check_at(Site::Postings).unwrap_err();
        assert!(matches!(err, LaurusError::DeadlineExceeded(_)));
        assert!(strict.keep_at_cut(err).is_err(), "strict fails");
        let err = interrupt.check_at(Site::Scan).unwrap_err();
        interrupt.keep_at_cut(err).unwrap();
        let cut = tightened.cut().expect("the record is shared");
        assert_eq!(cut.site, Some(Site::Postings), "the first cut only");
        assert_eq!(
            cut.reason(),
            "the request ran past a zero limit while reading the postings of the query's terms"
        );

        // A reached limit from strict work is taken as no result above it.
        let absorbed: Result<Vec<u64>> =
            interrupt.absorb_cut(Err(LaurusError::deadline_exceeded("x")));
        assert_eq!(absorbed.unwrap(), Vec::<u64>::new());
        let not_absorbed: Result<Vec<u64>> =
            strict.absorb_cut(Err(LaurusError::deadline_exceeded("x")));
        assert!(not_absorbed.is_err());

        // The flag is checked first, and is neither kept nor recorded.
        let fresh = Interrupt::never().cancelled_by(&flag).for_partial_results();
        flag.raise();
        let err = fresh.check_at(Site::Scan).unwrap_err();
        assert!(matches!(err, LaurusError::OperationCancelled(_)));
        assert!(fresh.keep_at_cut(err).is_err());
        assert!(fresh.cut().is_none());
        let absorbed: Result<Vec<u64>> = fresh.absorb_cut(Err(LaurusError::cancelled("gone")));
        assert!(absorbed.is_err());
    }

    /// Issue #1980: an interrupt that does not allow partial results keeps
    /// nothing, records nothing and absorbs nothing.
    #[test]
    fn an_interrupt_without_partial_results_keeps_nothing() {
        let interrupt = Interrupt::after(Duration::ZERO, "a zero limit");
        assert!(!interrupt.accepts_partial_results());
        let err = interrupt.check_at(Site::Scan).unwrap_err();
        assert!(interrupt.keep_at_cut(err).is_err());
        assert!(interrupt.cut().is_none());
        let absorbed: Result<Vec<u64>> =
            interrupt.absorb_cut(Err(LaurusError::deadline_exceeded("x")));
        assert!(absorbed.is_err());
    }

    /// Issue #1980: a search that allows partial results stops at the
    /// sooner of its limit and its partial limit, named by that one; the
    /// partial limit alone is ignored by any other work; and the page is
    /// read under the flag only.
    #[test]
    fn a_partial_limit_applies_only_to_a_search_that_allows_partial_results() {
        let interrupt = Interrupt::after(Duration::from_secs(3600), "the server's time limit")
            .partial_results_after(Duration::ZERO, "90% of the server's time limit");
        interrupt.check().unwrap();
        let err = interrupt.for_partial_results().check().unwrap_err();
        assert!(
            matches!(&err, LaurusError::DeadlineExceeded(message)
                if message == "the request ran past 90% of the server's time limit"),
            "{err:?}"
        );

        let later = Interrupt::after(Duration::ZERO, "the server's time limit")
            .partial_results_after(Duration::from_secs(3600), "90%");
        let err = later.for_partial_results().check().unwrap_err();
        assert!(
            matches!(&err, LaurusError::DeadlineExceeded(message)
                if message == "the request ran past the server's time limit"),
            "{err:?}"
        );

        let flag = CancelFlag::new();
        let partial = Interrupt::after(Duration::ZERO, "a zero limit")
            .cancelled_by(&flag)
            .for_partial_results();
        let page = partial.flag_only();
        page.check().unwrap();
        flag.raise();
        assert!(page.check().is_err(), "the flag still stops it");
    }

    /// Issue #1980: a search that allows partial results run inside
    /// another shares its record, so that its cut marks the outer search;
    /// two searches started from one interrupt each get their own.
    #[test]
    fn a_nested_search_shares_the_record_of_the_one_it_runs_in() {
        let caller = Interrupt::after(Duration::ZERO, "a zero limit");
        let outer = caller.for_partial_results();
        let inner = outer.for_partial_results();
        let err = inner.check_at(Site::Scan).unwrap_err();
        inner.keep_at_cut(err).unwrap();
        assert_eq!(outer.cut().and_then(|cut| cut.site), Some(Site::Scan));

        let sibling = caller.for_partial_results();
        assert!(sibling.cut().is_none(), "a search of its own");
    }
}
