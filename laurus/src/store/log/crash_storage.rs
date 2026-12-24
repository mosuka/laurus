//! A storage that crashes: what a test finds in it is what had been made
//! durable (Issue #2062), with the helpers of the tests that use it.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex, RwLock};

use crate::data::{DataValue, Document};
use crate::error::{LaurusError, Result};
use crate::storage::memory::MemoryStorage;
use crate::storage::{FileMetadata, PendingSync, Storage, StorageInput, StorageOutput};

/// The name the engine gives its WAL.
pub(crate) const WAL: &str = "engine.wal";

pub(crate) fn memory() -> Arc<dyn Storage> {
    Arc::new(MemoryStorage::new(Default::default()))
}

/// What a [`CrashStorage`] and its outputs share.
#[derive(Debug, Default)]
struct Shared {
    /// Taken to write by [`CrashStorage::crash`], and to read by whatever
    /// changes a file, so that a crash hits all files at one moment.
    moment: RwLock<()>,
    /// How many bytes of the WAL survive a crash.
    durable: Mutex<u64>,
    /// How many more syncs of the WAL may finish; `None` for all.
    allowed: Mutex<Option<usize>>,
    changed: Condvar,
    /// Syncs of the WAL begun, apart from its lock.
    begun: AtomicUsize,
    failing: AtomicBool,
    panicking: AtomicBool,
    /// Whether the WAL's output can only sync in place.
    in_place: AtomicBool,
    /// The file whose next replacement by a rename is followed by a crash.
    crash_after: Mutex<Option<String>>,
    /// What that crash left.
    left: Mutex<Option<Arc<dyn Storage>>>,
}

/// A memory storage whose WAL survives a crash only as far as it was synced,
/// and whose syncs of the WAL a test can hold back and make fail. The other
/// files survive with everything flushed to them.
#[derive(Debug)]
pub(crate) struct CrashStorage {
    inner: Arc<dyn Storage>,
    shared: Arc<Shared>,
}

impl CrashStorage {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: memory(),
            shared: Arc::default(),
        })
    }

    /// Let no more syncs of the WAL finish until [`Self::allow`] does, or the
    /// guard is dropped, as when a check of the test fails: the threads of the
    /// test would wait for ever otherwise.
    pub(crate) fn hold(&self) -> impl Drop + '_ {
        struct Held<'a>(&'a CrashStorage);
        impl Drop for Held<'_> {
            fn drop(&mut self) {
                self.0.allow_all();
            }
        }
        self.allow(0);
        Held(self)
    }

    /// Let only `syncs` more syncs of the WAL finish.
    pub(crate) fn allow(&self, syncs: usize) {
        *self.shared.allowed.lock() = Some(syncs);
        self.shared.changed.notify_all();
    }

    pub(crate) fn allow_all(&self) {
        *self.shared.allowed.lock() = None;
        self.shared.changed.notify_all();
    }

    /// How many syncs of the WAL, apart from its lock, have begun.
    pub(crate) fn begun(&self) -> usize {
        self.shared.begun.load(Ordering::SeqCst)
    }

    pub(crate) fn fail_syncs(&self, failing: bool) {
        self.shared.failing.store(failing, Ordering::SeqCst);
    }

    pub(crate) fn panic_in_syncs(&self, panicking: bool) {
        self.shared.panicking.store(panicking, Ordering::SeqCst);
    }

    /// Have the WAL's output sync in place only.
    pub(crate) fn sync_in_place(&self) {
        self.shared.in_place.store(true, Ordering::SeqCst);
    }

    /// Keep what a crash leaves right after the next rename to `name`, before
    /// the call that renamed it goes on, for [`Self::left`].
    pub(crate) fn crash_after_replacing(&self, name: &str) {
        *self.shared.crash_after.lock() = Some(name.to_string());
    }

    /// What the crash after a rename left, once it happened.
    pub(crate) fn left(&self) -> Option<Arc<dyn Storage>> {
        self.shared.left.lock().clone()
    }

    /// What a crash at this moment leaves.
    pub(crate) fn crash(&self) -> Arc<dyn Storage> {
        let left = memory();
        let _moment = self.shared.moment.write();
        for name in self.inner.list_files().unwrap() {
            let mut bytes = Vec::new();
            let mut input = self.inner.open_input(&name).unwrap();
            std::io::Read::read_to_end(&mut input, &mut bytes).unwrap();
            if name == WAL {
                bytes.truncate(*self.shared.durable.lock() as usize);
            }
            let mut output = left.create_output(&name).unwrap();
            std::io::Write::write_all(&mut output, &bytes).unwrap();
            output.close().unwrap();
        }
        left
    }

    fn wrap(&self, name: &str, inner: Box<dyn StorageOutput>, len: u64) -> Box<dyn StorageOutput> {
        Box::new(CrashOutput {
            inner,
            shared: Arc::clone(&self.shared),
            wal: name == WAL,
            len,
        })
    }
}

impl Storage for CrashStorage {
    fn open_input(&self, name: &str) -> Result<Box<dyn StorageInput>> {
        self.inner.open_input(name)
    }
    fn create_output(&self, name: &str) -> Result<Box<dyn StorageOutput>> {
        let _moment = self.shared.moment.read();
        if name == WAL {
            *self.shared.durable.lock() = 0;
        }
        Ok(self.wrap(name, self.inner.create_output(name)?, 0))
    }
    fn create_output_append(&self, name: &str) -> Result<Box<dyn StorageOutput>> {
        let _moment = self.shared.moment.read();
        let len = self.inner.file_size(name).unwrap_or(0);
        Ok(self.wrap(name, self.inner.create_output_append(name)?, len))
    }
    fn file_exists(&self, name: &str) -> bool {
        self.inner.file_exists(name)
    }
    fn delete_file(&self, name: &str) -> Result<()> {
        let _moment = self.shared.moment.read();
        self.inner.delete_file(name)
    }
    fn list_files(&self) -> Result<Vec<String>> {
        self.inner.list_files()
    }
    fn file_size(&self, name: &str) -> Result<u64> {
        self.inner.file_size(name)
    }
    fn metadata(&self, name: &str) -> Result<FileMetadata> {
        self.inner.metadata(name)
    }
    fn rename_file(&self, old_name: &str, new_name: &str) -> Result<()> {
        let moment = self.shared.moment.read();
        self.inner.rename_file(old_name, new_name)?;
        if new_name == WAL {
            // Synced under its temporary name.
            *self.shared.durable.lock() = self.inner.file_size(WAL)?;
        }
        drop(moment);
        let mut crash_after = self.shared.crash_after.lock();
        if crash_after.as_deref() == Some(new_name) {
            *crash_after = None;
            *self.shared.left.lock() = Some(self.crash());
        }
        Ok(())
    }
    fn create_temp_output(&self, prefix: &str) -> Result<(String, Box<dyn StorageOutput>)> {
        let _moment = self.shared.moment.read();
        let (name, out) = self.inner.create_temp_output(prefix)?;
        let out = self.wrap(&name, out, 0);
        Ok((name, out))
    }
    fn sync(&self) -> Result<()> {
        Ok(())
    }
    fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

#[derive(Debug)]
struct CrashOutput {
    inner: Box<dyn StorageOutput>,
    shared: Arc<Shared>,
    wal: bool,
    len: u64,
}

impl std::io::Write for CrashOutput {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let _moment = self.shared.moment.read();
        let written = self.inner.write(buf)?;
        self.len += written as u64;
        Ok(written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        let _moment = self.shared.moment.read();
        self.inner.flush()
    }
}

impl std::io::Seek for CrashOutput {
    fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
        self.inner.seek(pos)
    }
}

impl StorageOutput for CrashOutput {
    fn flush_and_sync(&mut self) -> Result<()> {
        let _moment = self.shared.moment.read();
        if self.wal && self.shared.failing.load(Ordering::SeqCst) {
            return Err(LaurusError::storage("injected sync failure"));
        }
        self.inner.flush_and_sync()?;
        if self.wal {
            *self.shared.durable.lock() = self.len;
        }
        Ok(())
    }

    fn start_sync(&mut self) -> Result<Option<PendingSync>> {
        if !self.wal || self.shared.in_place.load(Ordering::SeqCst) {
            return Ok(None);
        }
        {
            let _moment = self.shared.moment.read();
            self.inner.flush_and_sync()?;
        }
        let (shared, len) = (Arc::clone(&self.shared), self.len);
        Ok(Some(PendingSync::new(move || {
            shared.begun.fetch_add(1, Ordering::SeqCst);
            let mut allowed = shared.allowed.lock();
            // Not for ever, so that a test whose own thread waits for the sync,
            // which it must not, fails rather than hangs.
            let until = Instant::now() + Duration::from_secs(20);
            while *allowed == Some(0) && !shared.changed.wait_until(&mut allowed, until).timed_out()
            {
            }
            if let Some(allowed) = allowed.as_mut() {
                *allowed = allowed.saturating_sub(1);
            }
            drop(allowed);
            assert!(!shared.panicking.load(Ordering::SeqCst), "injected panic");
            if shared.failing.load(Ordering::SeqCst) {
                return Err(LaurusError::storage("injected sync failure"));
            }
            let _moment = shared.moment.read();
            let mut durable = shared.durable.lock();
            *durable = len.max(*durable);
            Ok(())
        })))
    }

    fn position(&self) -> Result<u64> {
        self.inner.position()
    }

    fn close(&mut self) -> Result<()> {
        let _moment = self.shared.moment.read();
        self.inner.close()
    }
}

/// Wait for `done`, at most ten seconds.
pub(crate) fn wait_until(what: &str, done: impl Fn() -> bool) {
    let started = Instant::now();
    while !done() {
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "timed out: {what}"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}

pub(crate) fn doc(text: &str) -> Document {
    Document::builder()
        .add_field("title", DataValue::Text(text.to_string()))
        .build()
}

pub(crate) fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
}

pub(crate) fn run<T>(future: impl Future<Output = T>) -> T {
    let within = async { tokio::time::timeout(Duration::from_secs(60), future).await };
    runtime().block_on(within).expect("must not wait for ever")
}
