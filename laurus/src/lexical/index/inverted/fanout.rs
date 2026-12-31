//! The fan-out of one search over the segments of an index (Issue #2043).
//!
//! [`run`] searches every segment of a [`SegmentJobs`], in parallel where the
//! rayon pool has threads to spare. It keeps three rules, which a parallel
//! iterator over the segments does not:
//!
//! - **The calling thread works too.** Threads claim the segments in order
//!   from one counter, the caller from the start. The search ends without a
//!   single helper, and the caller waits only for the helpers that have
//!   started, never for one still queued in the pool. Handing every segment
//!   to the pool instead costs a cheap search more than its work: the time to
//!   wake a worker, and then the time to wake the caller.
//! - **A search asks for the helpers that are free.** The pool's threads,
//!   less one for the caller's own, are shared out among the fan-outs running
//!   ([`most_helpers`]). With more searches than threads, each runs on its
//!   caller alone. A search looks again after each segment, and the helpers it
//!   has stay until no segment is left. They wake each other, so that the
//!   caller does not spend its time waking them all.
//! - **Nothing outlives the search.** A helper that starts once the search is
//!   over finds no jobs, and [`run`] returns only after every helper that took
//!   them gave them back. The jobs hold the segments' readers: a helper left
//!   in the queue would keep the files of a segment open that a merge has
//!   replaced, which Windows then refuses to delete.
//!
//! Lucene's `TaskExecutor` has the caller claim tasks along with its workers
//! too.
//!
//! A batch of documents is analyzed by the same rules (Issue #2053), with a
//! document in the place of a segment, and at most half of the pool
//! ([`SegmentJobs::helper_limit`]). The caller never runs another task
//! while it waits, which matters there: rayon's own calls may start one on a
//! worker that is inside a runtime's `block_on`, and it cannot enter a second.

#[cfg(not(target_arch = "wasm32"))]
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering, fence};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Arc, Weak, mpsc};

#[cfg(not(target_arch = "wasm32"))]
use parking_lot::{Condvar, Mutex};

#[cfg(not(target_arch = "wasm32"))]
use crate::error::LaurusError;
use crate::error::Result;

/// One search of every segment, for [`run`].
///
/// It owns what it needs (`'static`), as a helper may start at any time, even
/// once the search is over.
pub(crate) trait SegmentJobs: Send + Sync + 'static {
    /// What one thread gathers from the segments it searches.
    type Part: Send + 'static;

    /// The number of segments.
    fn len(&self) -> usize;

    /// A part with nothing gathered yet.
    fn new_part(&self) -> Self::Part;

    /// The most helpers to ask for, whatever the pool can spare: every one of
    /// them, unless the work is one that others should not wait behind.
    #[cfg(not(target_arch = "wasm32"))]
    fn helper_limit(&self) -> usize {
        usize::MAX
    }

    /// Search one segment, adding what it finds to the thread's part.
    ///
    /// # Arguments
    ///
    /// * `segment` - The segment's position, below [`Self::len`].
    /// * `part` - What the thread gathered from other segments, in any order.
    ///
    /// # Errors
    ///
    /// The error that ends the whole search.
    fn search(&self, segment: usize, part: &mut Self::Part) -> Result<()>;
}

/// A value on cache lines of its own (Issue #2128).
///
/// Every search writes to the count of the running fan-outs, which takes the
/// line it is on from the other cores. The linker may put a value beside it
/// that every search reads, such as the seed of the hash maps, and each write
/// then makes the other cores fetch that value again: an `AND` took 3 to 6%
/// longer. 128 bytes, as x86-64 fetches lines in pairs, and Apple's lines have
/// that size.
#[cfg(not(target_arch = "wasm32"))]
#[repr(align(128))]
struct OwnCacheLine<T>(T);

/// Search every segment of `jobs`, on this thread and on the helpers the
/// rayon pool has to spare (see the module's documentation).
///
/// # Arguments
///
/// * `jobs` - The search. It is dropped by the time this returns.
///
/// # Returns
///
/// The parts of the threads that searched a segment, in no given order. Each
/// segment is in exactly one of them.
///
/// # Errors
///
/// The error of the first segment, in their order, that failed. The segments
/// no thread had claimed by then are not searched.
///
/// # Panics
///
/// When the search of a segment panicked, on whichever thread.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn run<J: SegmentJobs>(jobs: J) -> Result<Vec<J::Part>> {
    /// The fan-outs running in the process.
    static RUNNING: OwnCacheLine<AtomicUsize> = OwnCacheLine(AtomicUsize::new(0));
    #[cfg(test)]
    let running = test_hooks::current_count().unwrap_or(&RUNNING.0);
    #[cfg(not(test))]
    let running = &RUNNING.0;
    run_among(jobs, running)
}

/// [`run`] where there are no threads: the caller searches every segment.
#[cfg(target_arch = "wasm32")]
pub(crate) fn run<J: SegmentJobs>(jobs: J) -> Result<Vec<J::Part>> {
    let mut part = jobs.new_part();
    for segment in 0..jobs.len() {
        jobs.search(segment, &mut part)?;
    }
    Ok(vec![part])
}

/// [`run`], sharing the pool with the fan-outs `running` counts.
#[cfg(not(target_arch = "wasm32"))]
fn run_among<J: SegmentJobs>(jobs: J, running: &'static AtomicUsize) -> Result<Vec<J::Part>> {
    let _running = Running::enter(running);
    let jobs = Arc::new(jobs);
    let (sender, brought_back) = mpsc::channel();
    let shared = Arc::new(Shared {
        jobs: Arc::downgrade(&jobs),
        segments: jobs.len(),
        helper_limit: jobs.helper_limit(),
        next: AtomicUsize::new(0),
        asked: AtomicUsize::new(0),
        running,
        sender,
        caller_sleeps: AtomicBool::new(false),
        sleep: Mutex::new(()),
        given_back: Condvar::new(),
    });

    // A panic here must not leave before the helpers do.
    let mine = catch_unwind(AssertUnwindSafe(|| {
        Shared::ask_two(&shared);
        Shared::drain(&shared, &jobs)
    }));
    if mine.is_err() {
        shared.stop();
    }
    drop(shared.take_back(jobs));

    let mine = mine.unwrap_or_else(|panic| resume_unwind(panic));
    let mut parts = Vec::new();
    let mut first_error: Option<SegmentError> = None;
    // Every helper that took the jobs sent what it has before giving them
    // back, so nothing is still to come.
    for drained in std::iter::once(Ok(mine)).chain(brought_back.try_iter()) {
        let Drained { part, error } = drained.unwrap_or_else(|panic| resume_unwind(panic));
        parts.extend(part);
        // The segments are claimed in order and every claimed one is
        // searched, so the first error among them is the one a search of the
        // segments one after the other would meet.
        if let Some(error) = error
            && first_error.as_ref().is_none_or(|first| error.0 < first.0)
        {
            first_error = Some(error);
        }
    }
    match first_error {
        Some((_, error)) => Err(error),
        None => Ok(parts),
    }
}

/// The most helpers a fan-out may ask for: its share, among the fan-outs
/// running, of the pool's threads less one, as its caller computes too, and no
/// more than the segments beside the one its caller searches.
#[cfg(not(target_arch = "wasm32"))]
fn most_helpers(threads: usize, running: usize, segments: usize) -> usize {
    (threads.saturating_sub(1) / running.max(1)).min(segments.saturating_sub(1))
}

/// Counts a fan-out as running until dropped.
#[cfg(not(target_arch = "wasm32"))]
struct Running(&'static AtomicUsize);

#[cfg(not(target_arch = "wasm32"))]
impl Running {
    fn enter(running: &'static AtomicUsize) -> Self {
        running.fetch_add(1, Ordering::Relaxed);
        Running(running)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for Running {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// A segment's error, with the segment's position.
#[cfg(not(target_arch = "wasm32"))]
type SegmentError = (usize, LaurusError);

/// What one thread brings back.
#[cfg(not(target_arch = "wasm32"))]
struct Drained<P> {
    /// `None` when it searched no segment.
    part: Option<P>,
    /// The error that stopped it.
    error: Option<SegmentError>,
}

/// What the caller and the helpers of one fan-out share.
///
/// Up to a helper per thread of the pool comes and goes within microseconds,
/// so they take no lock on the way: threads queueing for one took longer than
/// a cheap search.
#[cfg(not(target_arch = "wasm32"))]
struct Shared<J: SegmentJobs> {
    /// The search, which the caller owns. A helper holds it only while it
    /// works, so that one still queued keeps no reader open.
    jobs: Weak<J>,
    /// The number of segments.
    segments: usize,
    /// See [`SegmentJobs::helper_limit`].
    helper_limit: usize,
    /// The next segment to claim; at or past `segments`, none is left.
    next: AtomicUsize,
    /// The helpers asked of the pool so far.
    asked: AtomicUsize,
    /// The fan-outs running.
    running: &'static AtomicUsize,
    /// What each helper brings back, or its panic.
    sender: mpsc::Sender<std::thread::Result<Drained<J::Part>>>,
    /// Whether the caller sleeps, or is about to, until the jobs are its
    /// alone.
    caller_sleeps: AtomicBool,
    /// Held to go to sleep on `given_back`, and to signal it.
    sleep: Mutex<()>,
    given_back: Condvar,
}

#[cfg(not(target_arch = "wasm32"))]
impl<J: SegmentJobs> Shared<J> {
    /// How many times the caller looks whether the last helpers have given
    /// the jobs back before it sleeps. They are at the end of one segment
    /// each, which often takes less than putting a thread to sleep and waking
    /// it.
    const SPINS: usize = 2_000;

    /// Whether a segment is left to claim.
    fn has_segments_left(&self) -> bool {
        self.next.load(Ordering::Relaxed) < self.segments
    }

    /// Let no thread claim another segment.
    fn stop(&self) {
        self.next.fetch_max(self.segments, Ordering::Relaxed);
    }

    /// Ask the pool for one more helper, unless no segment is left to claim or
    /// the fan-out has its share of the pool already.
    fn ask(shared: &Arc<Self>) {
        if !shared.has_segments_left() {
            return;
        }
        let most = most_helpers(
            rayon::current_num_threads(),
            shared.running.load(Ordering::Relaxed),
            shared.segments,
        )
        .min(shared.helper_limit);
        let mut asked = shared.asked.load(Ordering::Relaxed);
        loop {
            if asked >= most {
                return;
            }
            match shared.asked.compare_exchange_weak(
                asked,
                asked + 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(now) => asked = now,
            }
        }
        let helper = Arc::clone(shared);
        rayon::spawn(move || Self::help(&helper));
    }

    /// Ask for two helpers: each does the same as it starts, so that `n` of
    /// them are up after about `log2 n` wake-ups in a row.
    ///
    /// A thread asks before it claims a segment: waking a worker is a system
    /// call, which a claimed segment, and the caller in the end, would wait
    /// for.
    fn ask_two(shared: &Arc<Self>) {
        Self::ask(shared);
        Self::ask(shared);
    }

    /// Search segments until none is left to claim, or one fails. One more
    /// helper is asked for after each, for when other fan-outs have ended and
    /// left this one a larger share.
    fn drain(shared: &Arc<Self>, jobs: &J) -> Drained<J::Part> {
        let mut part = None;
        loop {
            let segment = shared.next.fetch_add(1, Ordering::Relaxed);
            if segment >= shared.segments {
                return Drained { part, error: None };
            }
            let found = jobs.search(segment, part.get_or_insert_with(|| jobs.new_part()));
            if let Err(error) = found {
                shared.stop();
                return Drained {
                    part,
                    error: Some((segment, error)),
                };
            }
            Self::ask(shared);
        }
    }

    /// A helper: take the jobs, unless the search is over, and work on them.
    fn help(shared: &Arc<Self>) {
        // Without the jobs yet, as the caller waits for whoever has them.
        Self::ask_two(shared);
        if !shared.has_segments_left() {
            return;
        }
        let Some(jobs) = shared.jobs.upgrade() else {
            return;
        };
        // rayon aborts the process when a spawned job panics.
        let drained = catch_unwind(AssertUnwindSafe(|| Self::drain(shared, &jobs)));
        if drained.is_err() {
            shared.stop();
        }
        if !matches!(
            drained,
            Ok(Drained {
                part: None,
                error: None
            })
        ) {
            // The caller holds the other end until the jobs are its alone.
            let _ = shared.sender.send(drained);
        }
        drop(jobs);
        // Pairs with the fence in `take_back`: either the caller sees the jobs
        // given back, or this sees that it sleeps.
        fence(Ordering::SeqCst);
        if shared.caller_sleeps.load(Ordering::Relaxed) {
            let _asleep = shared.sleep.lock();
            shared.given_back.notify_one();
        }
    }

    /// Wait until no helper holds the jobs, and take them out of their `Arc`,
    /// after which no helper can take them.
    fn take_back(&self, mut jobs: Arc<J>) -> J {
        for _ in 0..Self::SPINS {
            // Only a read: a failed `try_unwrap` would take the count's cache
            // line from the helpers.
            if Arc::strong_count(&jobs) == 1 {
                break;
            }
            std::hint::spin_loop();
        }
        match Arc::try_unwrap(jobs) {
            Ok(jobs) => return jobs,
            Err(shared) => jobs = shared,
        }
        let mut asleep = self.sleep.lock();
        self.caller_sleeps.store(true, Ordering::Relaxed);
        fence(Ordering::SeqCst);
        loop {
            match Arc::try_unwrap(jobs) {
                Ok(jobs) => return jobs,
                Err(shared) => jobs = shared,
            }
            self.given_back.wait(&mut asleep);
        }
    }
}

/// Test-only: a count of running fan-outs for one test.
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) mod test_hooks {
    use std::cell::Cell;
    use std::sync::atomic::AtomicUsize;

    thread_local! {
        static OWN_COUNT: Cell<Option<&'static AtomicUsize>> = const { Cell::new(None) };
    }

    /// A count of running fan-outs of the test's own, never freed, as a
    /// helper may read it at any time.
    pub(crate) fn own_count() -> &'static AtomicUsize {
        Box::leak(Box::new(AtomicUsize::new(0)))
    }

    /// Run `f`, whose fan-outs called on this thread share the pool with each
    /// other only (Issue #2114). A test that waits for a helper needs this,
    /// and a pool of its own: with the fan-outs of the other tests counted
    /// too, its share of the pool may be no helper at all.
    pub(crate) fn with_own_count<T>(f: impl FnOnce() -> T) -> T {
        /// Puts the count before back, also when `f` panics.
        struct Restore(Option<&'static AtomicUsize>);
        impl Drop for Restore {
            fn drop(&mut self) {
                OWN_COUNT.set(self.0);
            }
        }
        let _restore = Restore(OWN_COUNT.replace(Some(own_count())));
        f()
    }

    /// The count of [`with_own_count`], when this thread is in it.
    pub(super) fn current_count() -> Option<&'static AtomicUsize> {
        OWN_COUNT.get()
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::test_hooks::own_count;
    use super::*;

    use std::collections::HashSet;
    use std::sync::OnceLock;
    use std::thread::ThreadId;
    use std::time::{Duration, Instant};

    /// How long a test waits for what must happen before it fails.
    const PATIENCE: Duration = Duration::from_secs(30);

    /// Jobs that run a closure on each segment, and whose part lists the
    /// segments a thread searched.
    struct Fake<F> {
        segments: usize,
        helper_limit: usize,
        search: F,
        /// Dropped with the jobs.
        _alive: Arc<()>,
    }

    impl<F: Fn(usize) -> Result<()> + Send + Sync + 'static> SegmentJobs for Fake<F> {
        type Part = Vec<usize>;

        fn len(&self) -> usize {
            self.segments
        }

        fn new_part(&self) -> Vec<usize> {
            Vec::new()
        }

        fn helper_limit(&self) -> usize {
            self.helper_limit
        }

        fn search(&self, segment: usize, part: &mut Vec<usize>) -> Result<()> {
            (self.search)(segment)?;
            part.push(segment);
            Ok(())
        }
    }

    /// The jobs, and a handle that tells whether they are still held.
    fn fake<F>(segments: usize, search: F) -> (Fake<F>, Weak<()>) {
        let alive = Arc::new(());
        let held = Arc::downgrade(&alive);
        let jobs = Fake {
            segments,
            helper_limit: usize::MAX,
            search,
            _alive: alive,
        };
        (jobs, held)
    }

    fn pool(threads: usize) -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    }

    /// The thread a fan-out is called on, which its jobs can tell from the
    /// helpers' threads.
    #[derive(Clone, Default)]
    struct Caller(Arc<OnceLock<ThreadId>>);

    impl Caller {
        /// Call the fan-out on a thread of `pool`.
        fn run<J: SegmentJobs>(
            &self,
            pool: &rayon::ThreadPool,
            jobs: J,
            running: &'static AtomicUsize,
        ) -> Result<Vec<J::Part>> {
            pool.install(|| {
                self.0.set(std::thread::current().id()).unwrap();
                run_among(jobs, running)
            })
        }

        fn is_this_thread(&self) -> bool {
            self.0.get() == Some(&std::thread::current().id())
        }
    }

    /// Wait until `done`, or fail.
    fn wait_until(what: &str, done: impl Fn() -> bool) {
        let started = Instant::now();
        while !done() {
            assert!(started.elapsed() < PATIENCE, "{what} did not happen");
            std::thread::yield_now();
        }
    }

    fn sorted(parts: Vec<Vec<usize>>) -> Vec<usize> {
        let mut all: Vec<usize> = parts.into_iter().flatten().collect();
        all.sort_unstable();
        all
    }

    #[test]
    fn every_segment_is_searched_once() {
        for threads in [1, 2, 8] {
            let pool = pool(threads);
            for segments in [0, 1, 2, 3, 100] {
                for round in 0..50 {
                    let label = format!("{threads} threads, {segments} segments, round {round}");
                    let running = own_count();
                    let (jobs, held) = fake(segments, |_| Ok(()));
                    let parts = pool.install(|| run_among(jobs, running)).unwrap();
                    assert!(parts.iter().all(|part| !part.is_empty()), "{label}");
                    assert_eq!(sorted(parts), (0..segments).collect::<Vec<_>>(), "{label}");
                    assert!(held.upgrade().is_none(), "{label}: the jobs are held");
                    assert_eq!(running.load(Ordering::Relaxed), 0, "{label}");
                }
            }
        }
    }

    /// Called from a thread outside the pool, as an engine's searches are, the
    /// calling thread searches too, along with helpers of the global pool. Each side waits in its
    /// first segment for the other's: at most three helpers come for four
    /// segments, so the caller has one to claim.
    #[test]
    fn the_caller_and_the_helpers_search() {
        let caller = std::thread::current().id();
        let (called, helped) = (AtomicBool::new(false), AtomicBool::new(false));
        let (jobs, _) = fake(4, move |_| {
            let (own, other) = if std::thread::current().id() == caller {
                (&called, &helped)
            } else {
                (&helped, &called)
            };
            own.store(true, Ordering::Release);
            wait_until("the other side's search", || other.load(Ordering::Acquire));
            Ok(())
        });
        if rayon::current_num_threads() < 2 {
            return;
        }
        let parts = run_among(jobs, own_count()).unwrap();
        assert!(parts.len() >= 2, "{parts:?}");
        assert_eq!(sorted(parts), [0, 1, 2, 3]);
    }

    /// With every other thread of the pool busy, a search returns without a
    /// helper having started, and nothing in the pool's queue holds its jobs.
    /// The helpers that start later search nothing.
    #[test]
    fn a_search_neither_waits_for_queued_helpers_nor_leaves_them_its_jobs() {
        let pool = Arc::new(pool(3));
        let (release, blocked) = (
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicUsize::new(0)),
        );
        for _ in 0..2 {
            let (release, blocked) = (release.clone(), blocked.clone());
            pool.spawn(move || {
                blocked.fetch_add(1, Ordering::Release);
                // No panic, which would end the process.
                let started = Instant::now();
                while !release.load(Ordering::Acquire) && started.elapsed() < 3 * PATIENCE {
                    std::thread::yield_now();
                }
            });
        }
        wait_until("the pool's being busy", || {
            blocked.load(Ordering::Acquire) == 2
        });

        let searched = Arc::new(AtomicUsize::new(0));
        let (jobs, held) = fake(10, {
            let searched = searched.clone();
            move |_| {
                searched.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
        });
        let (sender, receiver) = mpsc::channel();
        let searching = pool.clone();
        std::thread::spawn(move || {
            let parts = searching.install(|| run_among(jobs, own_count()));
            let _ = sender.send(parts);
        });
        let parts = receiver.recv_timeout(PATIENCE);
        let still_held = held.upgrade().is_some();
        release.store(true, Ordering::Release);

        let parts = parts.expect("the search waits for helpers that have not started");
        assert_eq!(parts.unwrap(), [(0..10).collect::<Vec<_>>()]);
        assert!(!still_held, "a queued helper holds the jobs");
        // Each thread runs what its queue holds before a broadcast.
        pool.broadcast(|_| ());
        assert_eq!(searched.load(Ordering::Relaxed), 10);
    }

    /// The caller waits for a segment a helper claimed, and has its result.
    #[test]
    fn a_search_waits_for_the_segments_its_helpers_claimed() {
        let done = Arc::new(AtomicUsize::new(0));
        let (jobs, held) = fake(20, {
            let done = done.clone();
            move |segment| {
                if segment == 0 {
                    // Past the end of every other segment, and of the spins.
                    wait_until("the other segments' end", || {
                        done.load(Ordering::Acquire) == 19
                    });
                    std::thread::sleep(Duration::from_millis(20));
                }
                done.fetch_add(1, Ordering::Release);
                Ok(())
            }
        });
        let parts = pool(4).install(|| run_among(jobs, own_count())).unwrap();
        assert_eq!(sorted(parts), (0..20).collect::<Vec<_>>());
        assert!(held.upgrade().is_none());

        // The same with a helper in the slow segment, whichever it is.
        let caller = Caller::default();
        let done = Arc::new(AtomicBool::new(false));
        let (jobs, held) = fake(20, {
            let (caller, done) = (caller.clone(), done.clone());
            let slow = AtomicBool::new(false);
            move |_| {
                if caller.is_this_thread() {
                    wait_until("a helper's claim", || slow.load(Ordering::Acquire));
                } else if !slow.swap(true, Ordering::AcqRel) {
                    std::thread::sleep(Duration::from_millis(50));
                    done.store(true, Ordering::Release);
                }
                Ok(())
            }
        });
        let parts = caller.run(&pool(4), jobs, own_count()).unwrap();
        assert!(
            done.load(Ordering::Acquire),
            "the slow helper was not awaited"
        );
        assert_eq!(sorted(parts), (0..20).collect::<Vec<_>>());
        assert!(held.upgrade().is_none());
    }

    /// The caller sleeps once it has looked long enough, and wakes whichever
    /// helper is the last to leave: one that searched, or one that came too
    /// late to find a segment. Many short rounds, as a lost wake-up hangs one.
    #[test]
    fn a_sleeping_caller_wakes_when_the_last_helper_leaves() {
        let pool = pool(8);
        let (sender, receiver) = mpsc::channel();
        std::thread::spawn(move || {
            for round in 0..2_000_u64 {
                let caller = Caller::default();
                let (jobs, held) = fake(9, {
                    let caller = caller.clone();
                    move |_| {
                        if !caller.is_this_thread() {
                            // Around the end of the caller's spinning.
                            std::thread::sleep(Duration::from_micros(round % 100));
                        }
                        Ok(())
                    }
                });
                let parts = caller.run(&pool, jobs, own_count()).unwrap();
                assert_eq!(sorted(parts), (0..9).collect::<Vec<_>>(), "round {round}");
                assert!(held.upgrade().is_none(), "round {round}");
            }
            let _ = sender.send(());
        });
        receiver
            .recv_timeout(PATIENCE)
            .expect("a caller did not wake");
    }

    /// After an error, no thread claims another segment: the rest, which would
    /// all succeed, is not searched.
    #[test]
    fn an_error_ends_the_search() {
        let searched = Arc::new(AtomicUsize::new(0));
        let (jobs, held) = fake(1_000, {
            let searched = searched.clone();
            let failed = AtomicBool::new(false);
            move |segment| {
                searched.fetch_add(1, Ordering::Relaxed);
                if segment == 5 {
                    failed.store(true, Ordering::Release);
                    return Err(LaurusError::index("segment 5"));
                }
                if segment > 5 {
                    wait_until("the error", || failed.load(Ordering::Acquire));
                    // Time enough for the failing thread to stop the others.
                    std::thread::sleep(Duration::from_millis(1));
                }
                Ok(())
            }
        });
        let error = pool(8)
            .install(|| run_among(jobs, own_count()))
            .unwrap_err();
        assert!(error.to_string().contains("segment 5"), "{error}");
        let searched = searched.load(Ordering::Relaxed);
        assert!(searched < 500, "{searched} segments were searched");
        assert!(held.upgrade().is_none());
    }

    /// The error returned is the first segment's that failed, whichever
    /// thread met it.
    #[test]
    fn the_first_segments_error_is_returned() {
        let pool = pool(8);
        for round in 0..200 {
            let running = own_count();
            let searched = Arc::new(AtomicUsize::new(0));
            let (jobs, held) = fake(1_000, {
                let searched = searched.clone();
                move |segment| {
                    searched.fetch_add(1, Ordering::Relaxed);
                    if segment >= 5 {
                        return Err(LaurusError::index(format!("segment {segment}")));
                    }
                    Ok(())
                }
            });
            let error = pool.install(|| run_among(jobs, running)).unwrap_err();
            assert!(
                error.to_string().contains("segment 5"),
                "round {round}: {error}"
            );
            // Five segments, and one failure of each thread at most.
            let searched = searched.load(Ordering::Relaxed);
            assert!((6..=5 + 8).contains(&searched), "round {round}: {searched}");
            assert!(held.upgrade().is_none(), "round {round}");
            assert_eq!(running.load(Ordering::Relaxed), 0, "round {round}");
        }
    }

    /// A panic reaches the caller, on whichever thread it happened, once the
    /// helpers have left, and the next search is as before.
    #[test]
    fn a_panic_reaches_the_caller() {
        let pool = pool(4);
        for on_caller in [true, false] {
            let label = format!("on the caller {on_caller}");
            let (caller, running) = (Caller::default(), own_count());
            let (jobs, held) = fake(100, {
                let caller = caller.clone();
                let panicking = AtomicBool::new(false);
                move |segment| {
                    if caller.is_this_thread() == on_caller {
                        panicking.store(true, Ordering::Release);
                        panic!("segment {segment} panics");
                    }
                    // The other side leaves it a segment to panic on.
                    wait_until("the panic", || panicking.load(Ordering::Acquire));
                    Ok(())
                }
            });
            let panic = catch_unwind(AssertUnwindSafe(|| caller.run(&pool, jobs, running)));
            let panic = panic.unwrap_err();
            let message = panic.downcast_ref::<String>().unwrap();
            assert!(message.ends_with("panics"), "{label}: {message}");
            assert!(held.upgrade().is_none(), "{label}");
            assert_eq!(running.load(Ordering::Relaxed), 0, "{label}");

            let (jobs, _) = fake(100, |_| Ok(()));
            let parts = pool.install(|| run_among(jobs, running)).unwrap();
            assert_eq!(sorted(parts), (0..100).collect::<Vec<_>>());
        }
    }

    #[test]
    fn a_fan_out_gets_its_share_of_the_pool() {
        for (threads, running, segments, expected) in [
            // Alone: every other thread, but no more than the other segments.
            (32, 1, 100, 31),
            (32, 1, 10, 9),
            (32, 1, 2, 1),
            (32, 1, 1, 0),
            (32, 1, 0, 0),
            // Shared, down to none.
            (32, 5, 100, 6),
            (32, 17, 100, 1),
            (32, 32, 100, 0),
            (32, 100, 100, 0),
            // A pool of one thread keeps the search on one.
            (1, 1, 100, 0),
            // A count read before the caller's own is in it.
            (32, 0, 100, 31),
        ] {
            assert_eq!(
                most_helpers(threads, running, segments),
                expected,
                "{threads} threads, {running} running, {segments} segments"
            );
        }

        // Among as many fan-outs as the pool has threads, no helper comes, and
        // among half as many, one. Alone, more do: each thread waits in its first segment until as
        // many as expected have come.
        let pool = pool(8);
        let threads_among = |others: usize, helper_limit: usize, expected: usize| {
            let running = own_count();
            running.store(others, Ordering::Relaxed);
            let (mut jobs, _) = fake(200, {
                let seen = Mutex::new(HashSet::new());
                move |_| {
                    if seen.lock().insert(std::thread::current().id()) {
                        wait_until("the helpers' coming", || seen.lock().len() >= expected);
                    }
                    Ok(())
                }
            });
            jobs.helper_limit = helper_limit;
            let parts = pool.install(|| run_among(jobs, running)).unwrap();
            assert_eq!(running.load(Ordering::Relaxed), others);
            parts.len()
        };
        assert_eq!(threads_among(7, usize::MAX, 1), 1);
        assert_eq!(threads_among(3, usize::MAX, 2), 2);
        assert!(threads_among(0, usize::MAX, 4) >= 4);
        // Alone, but limited by the jobs themselves.
        assert_eq!(threads_among(0, 2, 3), 3);
    }

    #[test]
    fn a_count_that_every_search_writes_shares_no_cache_line() {
        assert_eq!(align_of::<OwnCacheLine<AtomicUsize>>(), 128);
        assert_eq!(size_of::<OwnCacheLine<AtomicUsize>>(), 128);
    }
}
