//! File-based storage implementation.
//!
//! This module provides disk-based persistent storage with support for both
//! traditional file I/O and memory-mapped files (mmap).
//!
//! # Features
//!
//! - **Traditional I/O**: Buffered reads/writes with configurable buffer size
//! - **Memory-mapped I/O**: High-performance reads using mmap with caching
//! - **File locking**: Concurrent access control
//! - **Flexible configuration**: Buffer size, sync writes, temp directory, etc.
//!
//! # Memory-Mapped Mode
//!
//! When `FileStorageConfig.use_mmap` is enabled:
//! - Files are mapped into memory for reading
//! - Mapped files are cached for reuse
//! - File modifications are detected and cache is invalidated
//! - Supports prefaulting and huge pages for performance
//!
//! # Test hooks
//!
//! [`ListTrace`] records the directories that the listings of a
//! [`FileStorage`] read on the current thread, so tests (including those of
//! the engine) can check that a listing reads only the directories that can
//! hold what it lists (Issue #1799). It is `#[doc(hidden)]` and not part of
//! the supported API.
//!
//! # Example
//!
//! ```
//! use laurus::storage::file::{FileStorage, FileStorageConfig};
//! use laurus::storage::Storage;
//! use std::io::Write;
//! use tempfile::TempDir;
//!
//! # fn main() -> laurus::Result<()> {
//! // Create storage with mmap enabled
//! let temp_dir = TempDir::new().unwrap();
//! let mut config = FileStorageConfig::new(temp_dir.path());
//! config.use_mmap = true;
//! let storage = FileStorage::new(temp_dir.path(), config)?;
//!
//! // Write a file
//! let mut output = storage.create_output("test.dat")?;
//! output.write_all(b"Hello, world!")?;
//! output.close()?;
//!
//! // Read using mmap
//! let mut input = storage.open_input("test.dat")?;
//! let mut buffer = Vec::new();
//! input.read_to_end(&mut buffer)?;
//! # Ok(())
//! # }
//! ```

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Cursor, ErrorKind, Read, Seek, SeekFrom, Write};
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock};
use std::time::SystemTime;

use memmap2::{Mmap, MmapOptions};

use crate::error::{LaurusError, Result};
use crate::storage::{
    LockManager, PendingSync, Storage, StorageError, StorageInput, StorageLock, StorageOutput,
    durable,
};

/// Configuration specific to file-based storage.
///
/// This configuration includes the storage path and various options for
/// file I/O, memory-mapping, and locking behavior.
///
/// # Memory-Mapped Files (mmap)
///
/// When `use_mmap` is enabled, FileStorage uses memory-mapped I/O for reading files,
/// which can significantly improve performance for large files by:
/// - Avoiding system call overhead
/// - Leveraging the OS page cache
/// - Enabling zero-copy reads
///
/// Additional mmap options:
/// - `mmap_cache_size`: Number of mmap files to keep cached
/// - `mmap_enable_prefault`: Pre-populate page tables for faster initial access
/// - `mmap_enable_hugepages`: Use huge pages if available (Linux)
///
/// # Example
///
/// ```
/// use laurus::storage::file::FileStorageConfig;
///
/// // Basic file storage
/// let config = FileStorageConfig::new("/data/index");
///
/// // High-performance configuration with mmap
/// let mut config = FileStorageConfig::new("/data/index");
/// config.use_mmap = true;
/// config.mmap_enable_prefault = true;
/// config.buffer_size = 131072; // 128KB for non-mmap operations
/// ```
#[derive(Debug, Clone)]
pub struct FileStorageConfig {
    /// Path to the storage directory.
    pub path: std::path::PathBuf,

    /// Whether to use memory-mapped files for reading.
    /// When true, files are read using mmap instead of traditional
    /// I/O. **Default `true` on every platform** as of Issue #504
    /// (Linux/macOS) and Issue #508 (Windows); set the
    /// `LAURUS_NO_MMAP=1` environment variable when constructing a
    /// `FileStorageConfig` via [`Self::new`] to opt out.
    pub use_mmap: bool,

    /// Buffer size for traditional I/O operations (bytes).
    /// Default: 65536 (64KB). Used when `use_mmap` is false.
    pub buffer_size: usize,

    /// Whether to sync writes immediately to disk.
    /// When true, calls fsync after each write for durability.
    pub sync_writes: bool,

    /// Whether to use file locking for concurrency control.
    pub use_locking: bool,

    /// Temporary directory for temp files.
    /// If None, uses the storage directory.
    pub temp_dir: Option<String>,

    /// Maximum number of memory-mapped files to cache.
    /// Only used when `use_mmap` is true. Default: 100.
    pub mmap_cache_size: usize,

    /// Enable prefaulting for memory-mapped files.
    /// Pre-populates page tables for faster initial access.
    /// Only used when `use_mmap` is true.
    pub mmap_enable_prefault: bool,

    /// Enable huge pages for memory-mapped files if available.
    /// Can improve TLB performance for large files (Linux only).
    /// Only used when `use_mmap` is true.
    ///
    /// **Note**: This field is currently a placeholder and is not yet used
    /// by the `get_mmap()` implementation. Setting it has no effect at this time.
    pub mmap_enable_hugepages: bool,
}

impl FileStorageConfig {
    /// Create a new FileStorageConfig with the given path and default settings.
    ///
    /// # Default Settings
    ///
    /// - `use_mmap`: **`true` on every platform** (Linux / macOS /
    ///   other Unix per Issue #504; Windows per Issue #508 once the
    ///   cache eviction in [`FileStorage::create_output`] /
    ///   [`FileStorage::delete_file`] landed). mmap-backed reads are the
    ///   default so the lexical posting decoder can take the
    ///   zero-copy path through `StorageInput::as_slice`. Set the
    ///   `LAURUS_NO_MMAP=1` environment variable to opt out (debug /
    ///   fallback for hosts where mmap misbehaves).
    /// - `buffer_size`: 65536 (64KB)
    /// - `sync_writes`: false
    /// - `use_locking`: true
    /// - `mmap_cache_size`: 100
    /// - `mmap_enable_prefault`: false
    /// - `mmap_enable_hugepages`: false
    pub fn new<P: AsRef<std::path::Path>>(path: P) -> Self {
        // mmap is on unless `LAURUS_NO_MMAP=1` on every platform
        // (Issue #504, #508); the per-OS policy lives in
        // `super::platform` so this call site stays platform-agnostic.
        FileStorageConfig {
            path: path.as_ref().to_path_buf(),
            use_mmap: super::platform::default_use_mmap(),
            buffer_size: 65536,
            sync_writes: false,
            use_locking: true,
            temp_dir: None,
            mmap_cache_size: 100,
            mmap_enable_prefault: false,
            mmap_enable_hugepages: false,
        }
    }
}

/// Metadata information for cached files.
#[derive(Debug, Clone)]
struct MmapFileMetadata {
    size: u64,
    modified: u64,
}

/// A file-based storage implementation.
///
/// FileStorage provides persistent disk-based storage with two read modes:
///
/// 1. **Traditional I/O** (default): Uses buffered file reads with `BufReader`
/// 2. **Memory-mapped I/O**: Uses mmap for zero-copy reads when `config.use_mmap` is true
///
/// The mmap mode includes caching and automatic invalidation on file changes,
/// making it suitable for read-heavy workloads with large files.
///
/// # Durability
///
/// A file's contents are synced when its output is closed. A file's name
/// survives a crash once the directory that holds it is synced, which
/// [`Storage::sync`] does for every directory whose entries changed since
/// the last successful sync: a file created there, renamed into or out of
/// it, or deleted from it, or a directory created in it (Issue #1696). A
/// directory with no such change is not synced again, since syncing it
/// would make nothing more durable. This relies on every change to the
/// directories under the root going through one `FileStorage`, which the
/// engine shares between its components; the first sync after
/// [`FileStorage::new`] syncs every directory, for what an earlier process
/// left unsynced, except one below the root that it cannot list for lack of
/// permission and that holds nothing this storage changed (Issue #1920).
#[derive(Debug)]
pub struct FileStorage {
    /// The root directory for storage.
    directory: PathBuf,
    /// Storage configuration.
    config: FileStorageConfig,
    /// Lock manager for coordinating access.
    lock_manager: Arc<FileLockManager>,
    /// Whether the storage is closed.
    closed: bool,
    /// Cache of memory-mapped files (only used when use_mmap is true).
    mmap_cache: Arc<RwLock<HashMap<String, Arc<Mmap>>>>,
    /// Cache of file metadata for mmap files.
    mmap_metadata_cache: Arc<RwLock<HashMap<String, MmapFileMetadata>>>,
    /// The directories the next sync must make durable (Issue #1696).
    pending_dirs: Mutex<PendingDirs>,
    /// Held for the whole of a sync. A sync takes the pending directories
    /// when it starts, so a sync that finds a directory clean knows that the
    /// sync which took it has finished syncing it.
    sync_lock: Mutex<()>,
}

/// The directories whose entries changed since the last successful sync of
/// a [`FileStorage`] (Issue #1696).
#[derive(Debug)]
struct PendingDirs {
    /// Sync every directory under the root, set until the first sync after
    /// [`FileStorage::new`] succeeds.
    walk_all: bool,
    /// The directories to sync.
    dirs: BTreeSet<PathBuf>,
}

thread_local! {
    static LIST_TRACE: RefCell<Option<Vec<PathBuf>>> = const { RefCell::new(None) };
}

/// Records the directories that the listings of a [`FileStorage`] read on
/// the current thread while it is alive, for tests (Issue #1799).
///
/// Only listings on the thread that started the trace are recorded, so a
/// test sees its own listings and none of the tests running beside it. Code
/// under test that moves the work to another thread (`spawn_blocking`,
/// rayon) is not seen, so a test that checks a directory was not read also
/// checks that one it expects was. A directory is recorded before it is
/// read, even when reading it fails.
#[doc(hidden)]
#[derive(Debug)]
pub struct ListTrace {
    // Thread-bound: the recorder lives in a thread-local.
    _not_send: PhantomData<*const ()>,
}

impl ListTrace {
    /// Start recording on the current thread.
    ///
    /// # Panics
    ///
    /// Panics if a trace is already recording on this thread.
    pub fn start() -> Self {
        LIST_TRACE.with(|trace| {
            let mut trace = trace.borrow_mut();
            assert!(
                trace.is_none(),
                "a ListTrace is already recording on this thread"
            );
            *trace = Some(Vec::new());
        });
        Self {
            _not_send: PhantomData,
        }
    }

    /// The directories read so far, in order.
    pub fn dirs(&self) -> Vec<PathBuf> {
        LIST_TRACE.with(|trace| trace.borrow().clone().unwrap_or_default())
    }
}

impl Drop for ListTrace {
    fn drop(&mut self) {
        let _ = LIST_TRACE.try_with(|trace| *trace.borrow_mut() = None);
    }
}

/// Record `dir` if a [`ListTrace`] is recording on this thread.
fn record_listed_dir(dir: &Path) {
    let _ = LIST_TRACE.try_with(|trace| {
        if let Some(dirs) = trace.borrow_mut().as_mut() {
            dirs.push(dir.to_path_buf());
        }
    });
}

/// Whether the names of the files under the directory `name` can start with
/// `prefix`, though `name` itself does not: `prefix` goes on past `name`
/// into that directory, as `vector/emb` does past `vector`.
fn is_ancestor_of_prefix(name: &str, prefix: &str) -> bool {
    prefix.len() > name.len() && prefix.starts_with(name) && prefix.as_bytes()[name.len()] == b'/'
}

/// What an entry of a directory is to a walk of the directories.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EntryKind {
    /// A directory, or a symbolic link to one.
    Dir,
    /// A regular file, or a symbolic link to one.
    File,
    /// Anything else: a socket, a FIFO, a dangling link.
    Other,
}

/// The kind of a directory entry, as `Path::is_dir` and `Path::is_file`
/// tell it, following a symbolic link, but with no `stat` for an entry
/// that is not a link (Issue #1799).
///
/// The type comes from the directory listing: on Linux the `d_type` that
/// `readdir` returns, on Windows the attributes the enumeration returns,
/// and the standard library calls `lstat` only where the file system gives
/// no type. Only for a symbolic link (on Windows, a junction too) is the
/// target looked up, as `Path::is_dir` and `Path::is_file` do.
///
/// It differs from those two only for entries a working index directory
/// does not hold: in a directory that can be read but not searched, a
/// file's entry is a file here and nothing to them; a file deleted after
/// the listing is still a file here, or `Other` where the file system gives
/// no type in the listing; and on Windows, a reparse point that is neither
/// a symbolic link nor a junction is a file here.
///
/// # Errors
///
/// Returns the error of reading the entry's type, or of looking up the
/// target of a symbolic link other than a dangling one, which is
/// [`EntryKind::Other`] (Issue #1914): a link that cannot be followed, such
/// as one to itself, may stand for a file.
fn entry_kind(entry: &std::fs::DirEntry) -> std::io::Result<EntryKind> {
    let file_type = match entry.file_type() {
        Ok(file_type) => file_type,
        // Removed since the listing, where the file system gives no type
        // and the standard library looks the entry up.
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(EntryKind::Other),
        Err(e) => return Err(e),
    };
    let file_type = if file_type.is_symlink() {
        match std::fs::metadata(entry.path()) {
            Ok(metadata) => metadata.file_type(),
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(EntryKind::Other),
            Err(e) => return Err(e),
        }
    } else {
        file_type
    };
    Ok(if file_type.is_dir() {
        EntryKind::Dir
    } else if file_type.is_file() {
        EntryKind::File
    } else {
        EntryKind::Other
    })
}

impl FileStorage {
    /// Create a new file storage in the given directory.
    ///
    /// A missing directory is created together with any missing parent, and
    /// each directory created is made durable by syncing the directory that
    /// holds it (on Unix; Issue #1587), so a crash after this returns does not
    /// lose the storage root and, with it, what [`Storage::sync`] made
    /// durable inside it. Opening an existing directory syncs nothing.
    ///
    /// # Errors
    ///
    /// Returns an error if a directory cannot be checked (Issue #1907),
    /// created or synced, or if `directory` exists but is not a directory.
    pub fn new<P: AsRef<Path>>(directory: P, config: FileStorageConfig) -> Result<Self> {
        let directory = directory.as_ref().to_path_buf();

        // Create directory if it doesn't exist. One that cannot be checked
        // is an error, rather than a directory to create (Issue #1907).
        let exists = directory.try_exists().map_err(|e| {
            LaurusError::storage(format!(
                "Failed to check directory {}: {e}",
                directory.display()
            ))
        })?;
        if !exists {
            durable::create_dir_all(&directory)
                .map_err(|e| LaurusError::storage(format!("Failed to create directory: {e}")))?;
        }

        // Verify it's a directory
        if !directory.is_dir() {
            return Err(LaurusError::storage(format!(
                "Path is not a directory: {}",
                directory.display()
            )));
        }

        let lock_manager = Arc::new(FileLockManager::new(directory.clone()));

        Ok(FileStorage {
            directory,
            config,
            lock_manager,
            closed: false,
            mmap_cache: Arc::new(RwLock::new(HashMap::new())),
            mmap_metadata_cache: Arc::new(RwLock::new(HashMap::new())),
            pending_dirs: Mutex::new(PendingDirs {
                walk_all: true,
                dirs: BTreeSet::new(),
            }),
            sync_lock: Mutex::new(()),
        })
    }

    /// Get the full path for a file name.
    fn file_path(&self, name: &str) -> PathBuf {
        self.directory.join(name)
    }

    /// The names of the files under the root that start with `prefix`,
    /// sorted: what [`Storage::list_files`] and
    /// [`Storage::list_files_with_prefix`] return (Issue #1799).
    ///
    /// The walk builds each name from the names of the entries on disk only,
    /// as the name of the directory that holds the entry, a `/`, and the
    /// entry's name with `\` turned into `/`, so the names are relative to
    /// the root and use `/` on every platform. It looks at an entry only if
    /// its name starts with `prefix`, or if it may be a directory whose
    /// files' names start with `prefix` (see [`is_ancestor_of_prefix`]), and
    /// skips every other entry without a `stat`. So it reads the root, the
    /// directories on the way to `prefix`, and the directories under it,
    /// and returns exactly the names of a walk of every directory that
    /// start with `prefix`, whatever `prefix` holds. The entry it looks at
    /// is a directory or a file as the directory listing tells it (see
    /// [`entry_kind`]), so only a symbolic link costs a `stat`.
    ///
    /// An entry whose name is not UTF-8, which cannot be a name laurus
    /// writes, and an entry that is neither a file nor a directory, such as
    /// a dangling link, a socket or a FIFO, are skipped. A directory removed
    /// while the walk runs is skipped too.
    ///
    /// # Errors
    ///
    /// Returns an error, naming the path, for a directory the walk reads
    /// and cannot list, an entry it cannot read, and a symbolic link whose
    /// target it cannot look up (Issue #1914). Leaving those out answered
    /// that their files are not there, and a store opened as empty, or
    /// wrote over, what it could not see.
    fn walk(&self, prefix: &str) -> Result<Vec<String>> {
        let list_error = |path: &Path, e: std::io::Error| -> LaurusError {
            StorageError::IoError(format!("Failed to list {}: {e}", path.display())).into()
        };
        let mut files = Vec::new();
        // A directory to read, and its name relative to the root ("" for
        // the root itself).
        let mut queue = vec![(self.directory.clone(), String::new())];

        while let Some((dir, dir_name)) = queue.pop() {
            record_listed_dir(&dir);
            let entries = match std::fs::read_dir(&dir) {
                Ok(entries) => entries,
                // Removed since the directory that holds it was read.
                Err(e) if e.kind() == ErrorKind::NotFound => continue,
                Err(e) => return Err(list_error(&dir, e)),
            };

            for entry in entries {
                let entry = entry.map_err(|e| list_error(&dir, e))?;
                let file_name = entry.file_name();
                let Some(entry_name) = file_name.to_str() else {
                    continue;
                };
                // Normalize path separators to forward slashes for
                // cross-platform consistency. PrefixedStorage and other
                // consumers expect '/' separators regardless of OS.
                let entry_name = entry_name.replace('\\', "/");
                let name = if dir_name.is_empty() {
                    entry_name
                } else {
                    format!("{dir_name}/{entry_name}")
                };

                let matches = name.starts_with(prefix);
                if !matches && !is_ancestor_of_prefix(&name, prefix) {
                    continue;
                }
                match entry_kind(&entry).map_err(|e| list_error(&entry.path(), e))? {
                    EntryKind::Dir => queue.push((entry.path(), name)),
                    EntryKind::File if matches => files.push(name),
                    EntryKind::File | EntryKind::Other => {}
                }
            }
        }

        files.sort();
        Ok(files)
    }

    /// Check if the storage is closed.
    fn check_closed(&self) -> Result<()> {
        if self.closed {
            Err(StorageError::StorageClosed.into())
        } else {
            Ok(())
        }
    }

    /// The directories the next sync must make durable. A panic while the
    /// lock was held leaves a set that is still sound, so a poisoned lock is
    /// taken over.
    fn pending(&self) -> MutexGuard<'_, PendingDirs> {
        self.pending_dirs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Remember that the entries of the directory holding `path` changed,
    /// so the next sync makes the change durable (Issue #1696).
    ///
    /// Called after the change succeeded: a sync that took the pending
    /// directories in between did not cover it, and the next one does.
    fn mark_changed(&self, path: &Path) {
        self.pending()
            .dirs
            .insert(durable::parent_dir(path).to_path_buf());
    }

    /// Create the directory that holds `path` and any missing parent, and
    /// remember each directory created and the directory that holds it.
    ///
    /// The directories are created, and remembered, while the pending
    /// directories are locked, so a thread that finds a directory already
    /// there also finds its creation remembered, and a sync it runs makes
    /// that creation durable too.
    ///
    /// A directory on the way that cannot be checked is an error, rather
    /// than one to create (Issue #1907). After the creation, one that cannot
    /// be checked is remembered as created: a sync of a directory that was
    /// there costs only the sync, while forgetting a created one would leave
    /// its entry not durable.
    fn create_parent_dirs(&self, path: &Path) -> Result<()> {
        let Some(parent) = path.parent() else {
            return Ok(());
        };
        let check_error = |dir: &Path, e: std::io::Error| {
            LaurusError::storage(format!("Failed to check directory {dir:?}: {e}"))
        };
        let mut pending = self.pending();
        if parent.try_exists().map_err(|e| check_error(parent, e))? {
            return Ok(());
        }
        let mut missing: Vec<PathBuf> = Vec::new();
        for dir in parent.ancestors() {
            if dir.try_exists().map_err(|e| check_error(dir, e))? {
                break;
            }
            missing.push(dir.to_path_buf());
        }
        let created = std::fs::create_dir_all(parent);
        // Remember what was created even when a deeper directory failed.
        for dir in missing
            .iter()
            .filter(|dir| !matches!(dir.try_exists(), Ok(false)))
        {
            pending.dirs.insert(dir.clone());
            pending.dirs.insert(durable::parent_dir(dir).to_path_buf());
        }
        created.map_err(|e| {
            LaurusError::storage(format!("Failed to create directory {:?}: {}", parent, e))
        })
    }

    /// Open `path` with `options`, creating it, and any missing directory
    /// that holds it, only when it does not exist yet. Truncating or
    /// appending to an existing file leaves the directory's entries as they
    /// are, so only a file created here is remembered for the next sync.
    fn open_for_output(&self, path: &Path, options: &mut OpenOptions) -> Result<File> {
        match options.open(path) {
            Ok(file) => return Ok(file),
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => return Err(StorageError::IoError(e.to_string()).into()),
        }
        self.create_parent_dirs(path)?;
        let file = options
            .create(true)
            .open(path)
            .map_err(|e| StorageError::IoError(e.to_string()))?;
        self.mark_changed(path);
        Ok(file)
    }

    /// Recursively sync a directory and its subdirectories, children before
    /// parents: the walk of the first sync after [`FileStorage::new`], for
    /// what an earlier process left unsynced (Issue #1696).
    ///
    /// Syncing a directory flushes its entries (file creation, rename,
    /// delete) to disk: on Unix by opening it and calling `sync_all()`, and on
    /// Windows by opening it with `FILE_FLAG_BACKUP_SEMANTICS` and flushing it,
    /// which Windows documents to persist the entries on NTFS (Issue #1667).
    /// The file contents are made durable by the `sync_all()` in
    /// `FileOutput::close()`.
    ///
    /// A missing directory has nothing to sync. One that cannot be listed
    /// for another reason is an error, rather than one left unsynced (Issue
    /// #1907), and so are an entry that cannot be read, and the type of an
    /// entry that cannot be read for another reason than permission, other
    /// than a symbolic link's target: a link that cannot be followed, such
    /// as one to itself, is not a directory here. An entry whose type is
    /// hidden for lack of permission is walked as one that may be a
    /// directory.
    ///
    /// The one exception is a directory below the root, `is_root` being
    /// false, that cannot be listed for lack of permission, including one in
    /// a directory that can be listed but not searched, and has no directory
    /// of `pending`, those this storage changed, at or under it (Issue
    /// #1920). The walk does not go into it: it syncs the directory itself
    /// if it can, which only Windows allows, where flushing a directory
    /// needs other rights than listing it, and otherwise leaves it out. A
    /// warning names it either way. Nothing this storage wrote is in it, so
    /// a foreign directory such as a mount point's `lost+found` no longer
    /// fails every sync. One of the index's own fails the store's listing
    /// when the store opens (Issue #1914), and a change in it makes it
    /// pending, so it fails here. A failed sync of a directory that can be
    /// listed is never left out: the sweep of an open relies on the first
    /// sync to make durable every directory a store could list (Issue
    /// #1812).
    fn sync_directory_recursive(
        dir: &Path,
        is_root: bool,
        pending: &BTreeSet<PathBuf>,
    ) -> Result<()> {
        let list_error = |path: &Path, e: std::io::Error| -> LaurusError {
            StorageError::IoError(format!("Failed to list {}: {e}", path.display())).into()
        };

        let entries = match std::fs::read_dir(dir) {
            Ok(entries) => entries,
            // Missing, or removed since the directory that holds it was read.
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
            Err(e)
                if e.kind() == ErrorKind::PermissionDenied
                    && !is_root
                    && !pending.iter().any(|changed| changed.starts_with(dir)) =>
            {
                // On Windows, flushing a directory needs other rights than
                // listing it, so one that cannot be listed may still be
                // synced. On Unix both need the same open.
                match durable::sync_dir(dir) {
                    Ok(()) => log::warn!(
                        "{} cannot be listed ({e}): the first sync of the storage syncs it, \
                         but leaves out the directories in it",
                        dir.display()
                    ),
                    Err(synced) if synced.kind() == ErrorKind::PermissionDenied => log::warn!(
                        "{} cannot be listed ({e}) or synced ({synced}) and holds nothing \
                         this storage changed, so the first sync of the storage leaves it out",
                        dir.display()
                    ),
                    Err(synced) => {
                        return Err(LaurusError::storage(format!(
                            "Failed to sync directory {:?}: {}",
                            dir, synced
                        )));
                    }
                }
                return Ok(());
            }
            Err(e) => return Err(list_error(dir, e)),
        };

        // Sync subdirectories first (depth-first).
        for entry in entries {
            let entry = entry.map_err(|e| list_error(dir, e))?;
            // Taken from the listing, with no `stat` of every file (Issue
            // #1799).
            match entry_kind(&entry) {
                Ok(EntryKind::Dir) => {
                    Self::sync_directory_recursive(&entry.path(), false, pending)?
                }
                Ok(EntryKind::File | EntryKind::Other) => {}
                // A type hidden for lack of permission, as a symbolic link's
                // target in a directory that cannot be searched, or any
                // entry of such a directory where the file system gives no
                // type in the listing: the entry is walked as one that may
                // be a directory, and its listing then fails for lack of
                // permission too, under the rule above.
                Err(e) if e.kind() == ErrorKind::PermissionDenied => {
                    Self::sync_directory_recursive(&entry.path(), false, pending)?
                }
                Err(_) if entry.file_type().is_ok_and(|kind| kind.is_symlink()) => {}
                Err(e) => return Err(list_error(&entry.path(), e)),
            }
        }

        // Sync the directory itself.
        durable::sync_dir(dir).map_err(|e| {
            LaurusError::storage(format!("Failed to sync directory {:?}: {}", dir, e))
        })?;

        Ok(())
    }

    /// Drop any cached memory map (and its metadata entry) for `name`
    /// before the file is truncated, deleted or replaced.
    ///
    /// # Why this exists
    ///
    /// On Windows the OS refuses to truncate a memory-mapped file
    /// (`ERROR_USER_MAPPED_FILE`, os error 1224). Without this eviction,
    /// [`Self::create_output`] would fail whenever this `FileStorage`
    /// still owns a cached `Arc<Mmap>` for the target file (Issue #508).
    ///
    /// On every OS, evicting the entry before a truncate, a delete or a
    /// rename also keeps subsequent reads from being handed a mapping
    /// that no longer matches the file's content.
    ///
    /// # Lifetime contract
    ///
    /// Any `Arc<Mmap>` clones previously handed out via
    /// [`Self::open_input`] stay alive through the `Arc` refcount; this
    /// method only drops *the cache's* clone. A reader may keep such an
    /// input for its lifetime: the vector readers under `Lazy` loading
    /// read their segment's rows in place from it, and a merge, or a purge
    /// of the field, deletes the segment's files while they live (Issue
    /// #1488). So:
    ///
    /// - Deleting a mapped file, and renaming another file onto its name,
    ///   are relied on to succeed while an input maps it, and the input
    ///   keeps reading the old bytes until it is dropped. On Windows they
    ///   do on NTFS, whose deletion and renaming follow POSIX semantics:
    ///   the name is gone at once. Filesystems without those semantics,
    ///   such as FAT, exFAT and network shares, are not verified.
    /// - Truncating a mapped file in place fails on Windows, so no code
    ///   path truncates a file a reader can map: such a file is written
    ///   under a staging name and renamed into place, and the names of
    ///   segment files are not reused, except to write again a segment whose
    ///   write failed, which no reader holds.
    fn evict_mmap(&self, name: &str) {
        self.mmap_cache.write().unwrap().remove(name);
        self.mmap_metadata_cache.write().unwrap().remove(name);
    }

    /// Get or create a memory map for a file.
    fn get_mmap(&self, name: &str) -> Result<Arc<Mmap>> {
        let file_path = self.file_path(name);

        // Check cache first
        {
            let cache = self.mmap_cache.read().unwrap();
            if let Some(mmap) = cache.get(name) {
                // Verify the file hasn't changed
                if self.is_mmap_file_unchanged(name, &file_path)? {
                    return Ok(Arc::clone(mmap));
                }
            }
        }

        // Create new memory map
        let file = File::open(&file_path).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                StorageError::FileNotFound(name.to_string())
            } else {
                StorageError::IoError(format!("Failed to open file {name}: {e}"))
            }
        })?;

        let mut mmap_opts = MmapOptions::new();
        if self.config.mmap_enable_prefault {
            mmap_opts.populate();
        }

        let mmap = unsafe {
            mmap_opts
                .map(&file)
                .map_err(|e| LaurusError::storage(format!("Failed to mmap file {name}: {e}")))?
        };

        let mmap_arc = Arc::new(mmap);

        // Update cache
        {
            let mut cache = self.mmap_cache.write().unwrap();
            cache.insert(name.to_string(), Arc::clone(&mmap_arc));
        }

        // Update metadata cache
        self.update_mmap_metadata_cache(name, &file_path)?;

        Ok(mmap_arc)
    }

    /// Check if a memory-mapped file has been modified since last cached.
    fn is_mmap_file_unchanged(&self, name: &str, path: &Path) -> Result<bool> {
        let metadata_cache = self.mmap_metadata_cache.read().unwrap();

        if let Some(cached_meta) = metadata_cache.get(name) {
            let current_meta = std::fs::metadata(path)
                .map_err(|e| LaurusError::storage(format!("Failed to get metadata: {e}")))?;

            let current_size = current_meta.len();
            let current_modified = current_meta
                .modified()
                .unwrap_or(SystemTime::UNIX_EPOCH)
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();

            return Ok(cached_meta.size == current_size && cached_meta.modified == current_modified);
        }

        Ok(false)
    }

    /// Update metadata cache for a memory-mapped file.
    fn update_mmap_metadata_cache(&self, name: &str, path: &Path) -> Result<()> {
        let metadata = std::fs::metadata(path)
            .map_err(|e| LaurusError::storage(format!("Failed to get metadata: {e}")))?;

        let size = metadata.len();
        let modified = metadata
            .modified()
            .unwrap_or(SystemTime::UNIX_EPOCH)
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();

        let mut cache = self.mmap_metadata_cache.write().unwrap();
        cache.insert(name.to_string(), MmapFileMetadata { size, modified });

        Ok(())
    }
}

impl Storage for FileStorage {
    fn loading_mode(&self) -> crate::storage::LoadingMode {
        if self.config.use_mmap {
            crate::storage::LoadingMode::Lazy
        } else {
            crate::storage::LoadingMode::Eager
        }
    }

    fn open_input(&self, name: &str) -> Result<Box<dyn StorageInput>> {
        self.check_closed()?;

        if self.config.use_mmap {
            // Use memory-mapped file
            let mmap = self.get_mmap(name)?;
            Ok(Box::new(MmapInput::new(mmap)))
        } else {
            // Use traditional file I/O
            let path = self.file_path(name);
            let file = File::open(&path).map_err(|e| {
                if e.kind() == std::io::ErrorKind::NotFound {
                    StorageError::FileNotFound(name.to_string())
                } else {
                    StorageError::IoError(e.to_string())
                }
            })?;

            Ok(Box::new(FileInput::new(file, self.config.buffer_size)?))
        }
    }

    /// Create a fresh output for `name`, truncating any existing file.
    ///
    /// # Concurrency
    ///
    /// On Windows the OS refuses to truncate a memory-mapped file
    /// (`ERROR_USER_MAPPED_FILE`, os error 1224). This method evicts the
    /// storage's own mmap cache entry for `name` before the truncate
    /// (Issue #508), but a `StorageInput` previously returned by
    /// [`Self::open_input`] for the same name keeps its mapping, and the
    /// truncate then fails. A file that a reader may keep mapped is
    /// therefore written under a staging name and renamed into place
    /// (Issue #1488). See `Self::evict_mmap` for the full lifetime
    /// contract.
    fn create_output(&self, name: &str) -> Result<Box<dyn StorageOutput>> {
        self.check_closed()?;

        // Release the Windows file lock before opening with truncate.
        // No-op on Unix; correctness-critical on Windows (Issue #508).
        self.evict_mmap(name);

        let path = self.file_path(name);
        let file = self.open_for_output(&path, OpenOptions::new().write(true).truncate(true))?;

        Ok(Box::new(FileOutput::new(
            file,
            self.config.buffer_size,
            self.config.sync_writes,
        )?))
    }

    /// Open `name` for append, creating it if necessary.
    ///
    /// # Concurrency
    ///
    /// Append-mode targets (WAL, log files) are not memory-mapped in
    /// the current codebase, so the cache eviction below is purely
    /// defensive. If a future change starts mmap'ing one of these
    /// files, the Windows lifecycle contract documented on
    /// `Self::evict_mmap` already applies (Issue #508).
    fn create_output_append(&self, name: &str) -> Result<Box<dyn StorageOutput>> {
        self.check_closed()?;

        // Defensive: keep symmetry with `create_output` / `delete_file`
        // so a future caller cannot reintroduce the Windows lock bug
        // by mmap'ing an append-mode target.
        self.evict_mmap(name);

        let path = self.file_path(name);
        let file = self.open_for_output(&path, OpenOptions::new().append(true))?;

        Ok(Box::new(FileOutput::new(
            file,
            self.config.buffer_size,
            self.config.sync_writes,
        )?))
    }

    fn file_exists(&self, name: &str) -> bool {
        if self.closed {
            return false;
        }

        self.file_path(name).exists()
    }

    /// Whether `name` exists, from [`Path::try_exists`]: an error, rather
    /// than `false`, when its metadata cannot be read, as for a file in a
    /// directory without search permission or a symlink loop (Issue #1907).
    /// A dangling symlink is `Ok(false)`, as [`Self::open_input`] reports it
    /// not found.
    ///
    /// A path that cannot name a file is `Ok(false)` too: one with a
    /// component that is a file, one the file system cannot represent (too
    /// long, or with a character it refuses), and one with a NUL byte. No
    /// file can be there, and asking for one with such a name, as a query
    /// on a field whose name makes such a path does, is not a failure.
    fn try_file_exists(&self, name: &str) -> Result<bool> {
        self.check_closed()?;
        match self.file_path(name).try_exists() {
            Ok(exists) => Ok(exists),
            Err(e)
                if matches!(
                    e.kind(),
                    ErrorKind::NotADirectory | ErrorKind::InvalidFilename | ErrorKind::InvalidInput
                ) =>
            {
                Ok(false)
            }
            Err(e) => Err(StorageError::IoError(format!(
                "Failed to check whether file {name} exists: {e}"
            ))
            .into()),
        }
    }

    /// Delete `name` from the storage directory.
    ///
    /// # Concurrency
    ///
    /// The storage's own cached `Arc<Mmap>` for `name` is evicted first
    /// (Issue #508), so that no later read is handed a mapping of the
    /// deleted file. A `StorageInput` returned earlier by
    /// [`Self::open_input`] may still map the file, as a vector reader
    /// under `Lazy` loading does while a merge deletes its segment: the
    /// deletion is relied on to succeed anyway, as it does on Windows
    /// NTFS, and the input keeps reading the old bytes until it is dropped
    /// (Issue #1488). See `Self::evict_mmap` for the full lifetime
    /// contract.
    ///
    /// A missing file is not an error. The file is removed without asking
    /// first whether it exists, and only `NotFound` counts as missing
    /// (Issue #1907): `Path::exists` answers `false` for a file whose
    /// metadata cannot be read, which left such a file in place and
    /// returned `Ok`.
    fn delete_file(&self, name: &str) -> Result<()> {
        self.check_closed()?;

        // Drop the cache's mapping before unlinking (Issue #508), so that
        // a later read does not get the deleted file's mapping.
        self.evict_mmap(name);

        let path = self.file_path(name);
        match std::fs::remove_file(&path) {
            Ok(()) => self.mark_changed(&path),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(StorageError::IoError(format!("Failed to delete file: {e}")).into());
            }
        }

        Ok(())
    }

    fn list_files(&self) -> Result<Vec<String>> {
        self.check_closed()?;
        self.walk("")
    }

    /// List the files whose name starts with `prefix`, reading only the
    /// root, the directories on the way to `prefix` and the directories
    /// under it (Issue #1799), so that a store's listing through a
    /// [`PrefixedStorage`](crate::storage::prefixed::PrefixedStorage) does
    /// not read the other stores' files.
    fn list_files_with_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        self.check_closed()?;
        self.walk(prefix)
    }

    fn file_size(&self, name: &str) -> Result<u64> {
        self.check_closed()?;

        let path = self.file_path(name);
        let metadata = path.metadata().map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                StorageError::FileNotFound(name.to_string())
            } else {
                StorageError::IoError(e.to_string())
            }
        })?;

        Ok(metadata.len())
    }

    fn metadata(&self, name: &str) -> Result<crate::storage::FileMetadata> {
        self.check_closed()?;

        let path = self.file_path(name);
        let metadata = path.metadata().map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                StorageError::FileNotFound(name.to_string())
            } else {
                StorageError::IoError(e.to_string())
            }
        })?;

        let modified = metadata
            .modified()
            .unwrap_or(SystemTime::UNIX_EPOCH)
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();

        let created = metadata
            .created()
            .unwrap_or(SystemTime::UNIX_EPOCH)
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();

        Ok(crate::storage::FileMetadata {
            size: metadata.len(),
            modified,
            created,
            readonly: metadata.permissions().readonly(),
        })
    }

    fn rename_file(&self, old_name: &str, new_name: &str) -> Result<()> {
        self.check_closed()?;

        // Evict both names' mappings (#1031). The destination's cached bytes
        // are pre-rename content that `is_mmap_file_unchanged`'s size +
        // whole-second-mtime probe cannot tell apart from the new file, so
        // without this every later `open_input` serves stale data. The
        // source's mapping would point at a path that no longer exists.
        // `create_output` and `delete_file` evict the same way (Issue #508).
        // An input that maps the destination keeps reading its old bytes:
        // on Windows NTFS the rename succeeds anyway (Issue #1488).
        self.evict_mmap(old_name);
        self.evict_mmap(new_name);

        let old_path = self.file_path(old_name);
        let new_path = self.file_path(new_name);

        std::fs::rename(&old_path, &new_path)
            .map_err(|e| StorageError::IoError(format!("Failed to rename file: {e}")))?;
        self.mark_changed(&old_path);
        self.mark_changed(&new_path);

        Ok(())
    }

    fn create_temp_output(&self, prefix: &str) -> Result<(String, Box<dyn StorageOutput>)> {
        self.check_closed()?;

        let mut counter = 0;
        let mut temp_name;

        loop {
            temp_name = format!("{prefix}_{counter}.tmp");
            // A name that cannot be checked is skipped, as a taken one is
            // (Issue #1907): a file may be there, such as one deleted on
            // Windows while another handle still holds it open.
            if matches!(self.try_file_exists(&temp_name), Ok(false)) {
                break;
            }
            counter += 1;

            if counter > 10000 {
                return Err(
                    StorageError::IoError("Could not create temporary file".to_string()).into(),
                );
            }
        }

        let output = self.create_output(&temp_name)?;
        Ok((temp_name, output))
    }

    /// Make durable the entries of every directory that changed since the
    /// last successful sync (Issue #1696).
    ///
    /// The names of the files created, renamed or removed under the root
    /// survive a crash once this returns. The directories are synced
    /// children before parents, as the full walk of the first sync after
    /// [`FileStorage::new`] does. That walk leaves out a directory below the
    /// root that it cannot list for lack of permission and that holds no
    /// changed directory, such as a mount point's `lost+found` (Issue
    /// #1920). A directory whose sync fails is synced again by the next
    /// sync, and a directory that no longer exists is skipped.
    fn sync(&self) -> Result<()> {
        self.check_closed()?;

        let _serialized = self
            .sync_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let (walk_all, dirs) = {
            let mut pending = self.pending();
            (
                std::mem::take(&mut pending.walk_all),
                std::mem::take(&mut pending.dirs),
            )
        };

        if walk_all {
            // The walk covers every pending directory too: it leaves out none
            // of them, nor any directory that holds one.
            if let Err(e) = Self::sync_directory_recursive(&self.directory, true, &dirs) {
                let mut pending = self.pending();
                pending.walk_all = true;
                pending.dirs.extend(dirs);
                return Err(e);
            }
            return Ok(());
        }

        // Deepest first, so a created directory's entries are durable before
        // its own entry in the directory that holds it.
        let mut dirs: Vec<PathBuf> = dirs.into_iter().collect();
        dirs.sort_by(|a, b| {
            b.components()
                .count()
                .cmp(&a.components().count())
                .then_with(|| a.cmp(b))
        });
        for (i, dir) in dirs.iter().enumerate() {
            // A directory removed since has nothing to sync. One that cannot
            // be checked fails the sync, as one that cannot be synced does,
            // rather than being left unsynced (Issue #1907).
            let synced = match dir.try_exists() {
                Ok(false) => continue,
                Ok(true) => durable::sync_dir(dir),
                Err(e) => Err(e),
            };
            if let Err(e) = synced {
                self.pending().dirs.extend(dirs[i..].iter().cloned());
                return Err(LaurusError::storage(format!(
                    "Failed to sync directory {:?}: {}",
                    dir, e
                )));
            }
        }

        Ok(())
    }

    fn close(&mut self) -> Result<()> {
        self.closed = true;
        self.lock_manager.release_all()?;
        Ok(())
    }

    fn lock_manager(&self) -> Option<Arc<dyn LockManager>> {
        Some(self.lock_manager.clone())
    }
}

/// A file input implementation.
#[derive(Debug)]
pub struct FileInput {
    reader: BufReader<File>,
    size: u64,
}

impl FileInput {
    fn new(file: File, buffer_size: usize) -> Result<Self> {
        let metadata = file
            .metadata()
            .map_err(|e| LaurusError::storage(format!("Failed to get file metadata: {e}")))?;

        let size = metadata.len();
        let reader = BufReader::with_capacity(buffer_size, file);

        Ok(FileInput { reader, size })
    }
}

impl Read for FileInput {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.reader.read(buf)
    }
}

impl Seek for FileInput {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.reader.seek(pos)
    }
}

impl StorageInput for FileInput {
    fn size(&self) -> Result<u64> {
        Ok(self.size)
    }

    fn clone_input(&self) -> Result<Box<dyn StorageInput>> {
        // For file inputs, we can't easily clone the underlying file
        // This would require reopening the file, which we'll implement later
        Err(LaurusError::storage("Clone not supported for file inputs"))
    }

    fn close(&mut self) -> Result<()> {
        // BufReader doesn't have an explicit close method
        // The file will be closed when the BufReader is dropped
        Ok(())
    }
}

/// A memory-mapped file input implementation.
#[derive(Debug)]
pub struct MmapInput {
    mmap: Arc<Mmap>,
    #[allow(dead_code)]
    cursor: Cursor<Vec<u8>>,
    position: u64,
}

impl MmapInput {
    fn new(mmap: Arc<Mmap>) -> Self {
        MmapInput {
            mmap,
            cursor: Cursor::new(Vec::new()),
            position: 0,
        }
    }
}

impl Read for MmapInput {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let available = (self.mmap.len() as u64).saturating_sub(self.position) as usize;
        let to_read = buf.len().min(available);

        if to_read == 0 {
            return Ok(0);
        }

        let start = self.position as usize;
        let end = start + to_read;
        buf[..to_read].copy_from_slice(&self.mmap[start..end]);
        self.position += to_read as u64;

        Ok(to_read)
    }
}

impl Seek for MmapInput {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        let new_pos = match pos {
            SeekFrom::Start(offset) => offset as i64,
            SeekFrom::End(offset) => self.mmap.len() as i64 + offset,
            SeekFrom::Current(offset) => self.position as i64 + offset,
        };

        if new_pos < 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "Invalid seek to a negative position",
            ));
        }

        self.position = new_pos as u64;
        Ok(self.position)
    }
}

impl StorageInput for MmapInput {
    fn size(&self) -> Result<u64> {
        Ok(self.mmap.len() as u64)
    }

    fn clone_input(&self) -> Result<Box<dyn StorageInput>> {
        Ok(Box::new(MmapInput {
            mmap: Arc::clone(&self.mmap),
            cursor: Cursor::new(Vec::new()),
            position: 0,
        }))
    }

    fn close(&mut self) -> Result<()> {
        // Memory map will be automatically unmapped when dropped
        Ok(())
    }

    /// Borrow the mmap region from the current read position to the end
    /// of the file. The slice is valid for the lifetime of `&self`; the
    /// underlying `Arc<Mmap>` keeps the page mapping alive as long as
    /// this `MmapInput` exists. Callers can advance through `seek`
    /// independently of any slices they continue to hold.
    fn as_slice(&self) -> Option<&[u8]> {
        let start = (self.position as usize).min(self.mmap.len());
        Some(&self.mmap[start..])
    }
}

/// A file output implementation.
///
/// Uses `Option<BufWriter<File>>` so that `close()` can explicitly release
/// the file handle via `take()` + `into_inner()`. This is critical on Windows
/// where file handles must be fully released before other processes (or the
/// same process) can read or delete the file.
#[derive(Debug)]
pub struct FileOutput {
    writer: Option<BufWriter<File>>,
    sync_writes: bool,
    position: u64,
    /// How many writes this handle took, counted from 1, so that a handle
    /// without any still syncs on close, matching the historical behavior.
    writes: u64,
    /// What [`Self::writes`] was at the last successful `sync_all()`, or 0
    /// before the first. Lets [`StorageOutput::close`] skip a redundant
    /// `sync_all()` when a sync already made everything durable and nothing
    /// was written afterward (Issue #877). Shared with the [`PendingSync`]s
    /// of this handle, which run without it (Issue #2062).
    synced: Arc<AtomicU64>,
    /// Test-only: number of real `sync_all()` (fsync) calls issued by this
    /// handle itself, not by its [`PendingSync`]s. Lets tests assert the exact
    /// fsync count instead of inferring it from timing or `strace`.
    #[cfg(test)]
    sync_count: usize,
}

impl FileOutput {
    fn new(file: File, buffer_size: usize, sync_writes: bool) -> Result<Self> {
        let writer = BufWriter::with_capacity(buffer_size, file);

        Ok(FileOutput {
            writer: Some(writer),
            sync_writes,
            position: 0,
            writes: 1,
            synced: Arc::new(AtomicU64::new(0)),
            #[cfg(test)]
            sync_count: 0,
        })
    }
}

impl Write for FileOutput {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let writer = self
            .writer
            .as_mut()
            .ok_or_else(|| std::io::Error::other("FileOutput already closed"))?;
        let bytes_written = writer.write(buf)?;
        self.position += bytes_written as u64;
        // Any successful write, buffered or not, means the file is no longer
        // fully represented by the last `sync_all()` (Issue #877).
        self.writes += 1;

        if self.sync_writes {
            // Re-borrow since position assignment ended the previous borrow.
            self.writer.as_mut().unwrap().flush()?;
        }

        Ok(bytes_written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.writer
            .as_mut()
            .ok_or_else(|| std::io::Error::other("FileOutput already closed"))?
            .flush()
    }
}

impl Seek for FileOutput {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        let new_pos = self
            .writer
            .as_mut()
            .ok_or_else(|| std::io::Error::other("FileOutput already closed"))?
            .seek(pos)?;
        self.position = new_pos;
        Ok(new_pos)
    }
}

impl StorageOutput for FileOutput {
    fn flush_and_sync(&mut self) -> Result<()> {
        let writer = self
            .writer
            .as_mut()
            .ok_or_else(|| LaurusError::storage("FileOutput already closed".to_string()))?;

        writer
            .flush()
            .map_err(|e| LaurusError::storage(format!("Failed to flush: {e}")))?;

        writer
            .get_ref()
            .sync_all()
            .map_err(|e| LaurusError::storage(format!("Failed to sync: {e}")))?;
        self.synced.store(self.writes, Ordering::Release);
        #[cfg(test)]
        {
            self.sync_count += 1;
        }

        Ok(())
    }

    /// The sync runs on a duplicate of the file handle; without one, as when
    /// the process has too many files open, the caller syncs in place.
    fn start_sync(&mut self) -> Result<Option<PendingSync>> {
        let writer = self
            .writer
            .as_mut()
            .ok_or_else(|| LaurusError::storage("FileOutput already closed".to_string()))?;
        writer
            .flush()
            .map_err(|e| LaurusError::storage(format!("Failed to flush: {e}")))?;
        let Ok(file) = writer.get_ref().try_clone() else {
            return Ok(None);
        };
        let (writes, synced) = (self.writes, Arc::clone(&self.synced));
        Ok(Some(PendingSync::new(move || {
            file.sync_all()
                .map_err(|e| LaurusError::storage(format!("Failed to sync: {e}")))?;
            synced.fetch_max(writes, Ordering::Release);
            Ok(())
        })))
    }

    fn position(&self) -> Result<u64> {
        Ok(self.position)
    }

    fn close(&mut self) -> Result<()> {
        if let Some(writer) = self.writer.take() {
            // Flush buffered data and get the underlying File handle. Needed
            // even if nothing was written since the last sync: the buffer is
            // already empty then and this is a no-op, but the handle must
            // still be extracted to sync/drop it.
            let file = writer
                .into_inner()
                .map_err(|e| LaurusError::storage(format!("Failed to flush on close: {e}")))?;

            // Sync all data and metadata to disk — unless a sync already
            // made everything durable and nothing was written since
            // (Issue #877: avoids a second redundant `fsync` per file for
            // every caller that flushes before closing, e.g. `StructWriter`).
            if self.synced.load(Ordering::Acquire) != self.writes {
                file.sync_all()
                    .map_err(|e| LaurusError::storage(format!("Failed to sync on close: {e}")))?;
                #[cfg(test)]
                {
                    self.sync_count += 1;
                }
            }

            // `file` is dropped here, explicitly releasing the OS file handle.
        }
        Ok(())
    }
}

/// A file-based lock manager.
#[derive(Debug)]
pub struct FileLockManager {
    directory: PathBuf,
    locks: Arc<Mutex<HashMap<String, Arc<Mutex<FileLock>>>>>,
}

impl FileLockManager {
    fn new(directory: PathBuf) -> Self {
        FileLockManager {
            directory,
            locks: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    fn lock_path(&self, name: &str) -> PathBuf {
        self.directory.join(format!("{name}.lock"))
    }
}

impl LockManager for FileLockManager {
    fn acquire_lock(&self, name: &str) -> Result<Box<dyn StorageLock>> {
        let lock_path = self.lock_path(name);

        // Try to create the lock file
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
            .map_err(|e| {
                if e.kind() == std::io::ErrorKind::AlreadyExists {
                    StorageError::LockFailed(name.to_string())
                } else {
                    StorageError::IoError(e.to_string())
                }
            })?;

        let lock = Arc::new(Mutex::new(FileLock::new(name.to_string(), lock_path, file)));

        // Store the lock
        {
            let mut locks = self.locks.lock().unwrap();
            locks.insert(name.to_string(), lock.clone());
        }

        Ok(Box::new(FileLockWrapper {
            lock,
            name: name.to_string(),
            manager_locks: self.locks.clone(),
        }))
    }

    fn try_acquire_lock(&self, name: &str) -> Result<Option<Box<dyn StorageLock>>> {
        match self.acquire_lock(name) {
            Ok(lock) => Ok(Some(lock)),
            Err(e) => {
                if let LaurusError::Storage(ref msg) = e
                    && msg.contains("Failed to acquire lock")
                {
                    return Ok(None);
                }
                Err(e)
            }
        }
    }

    fn lock_exists(&self, name: &str) -> bool {
        let locks = self.locks.lock().unwrap();
        locks.contains_key(name)
    }

    fn release_all(&self) -> Result<()> {
        let mut locks = self.locks.lock().unwrap();

        for (_, lock) in locks.drain() {
            let mut file_lock = lock.lock().unwrap();
            file_lock.release()?;
        }

        Ok(())
    }
}

/// A file-based lock implementation.
#[derive(Debug)]
struct FileLock {
    #[allow(dead_code)]
    name: String,
    path: PathBuf,
    _file: File,
    released: bool,
}

impl FileLock {
    fn new(name: String, path: PathBuf, file: File) -> Self {
        FileLock {
            name,
            path,
            _file: file,
            released: false,
        }
    }

    fn release(&mut self) -> Result<()> {
        if !self.released {
            std::fs::remove_file(&self.path)
                .map_err(|e| LaurusError::storage(format!("Failed to release lock: {e}")))?;
            self.released = true;
        }
        Ok(())
    }
}

/// A wrapper around FileLock that implements StorageLock.
#[derive(Debug)]
struct FileLockWrapper {
    lock: Arc<Mutex<FileLock>>,
    /// This lock's name, and a handle to the owning [`FileLockManager`]'s
    /// `locks` map, so `release()` can remove its own entry (Issue #1086)
    /// instead of leaving [`LockManager::lock_exists`] reporting `true`
    /// for a lock nothing holds any more.
    name: String,
    manager_locks: Arc<Mutex<HashMap<String, Arc<Mutex<FileLock>>>>>,
}

impl StorageLock for FileLockWrapper {
    /// Returns a fixed identifier `"file_lock"` rather than the actual lock name.
    ///
    /// Because the real name is stored behind a `Mutex`, returning a borrowed
    /// reference to it is not possible with the current `&str` return type.
    fn name(&self) -> &str {
        "file_lock"
    }

    fn release(&mut self) -> Result<()> {
        let result = {
            let mut lock = self.lock.lock().unwrap();
            lock.release()
        };
        // Drop the manager's bookkeeping entry regardless of whether the
        // filesystem removal succeeded -- once the caller has asked to
        // release, `lock_exists` must stop claiming this name is held.
        self.manager_locks.lock().unwrap().remove(&self.name);
        result
    }

    fn is_valid(&self) -> bool {
        let lock = self.lock.lock().unwrap();
        !lock.released
    }
}

impl Drop for FileLockWrapper {
    /// Releases the lock automatically once every handle holding it is
    /// dropped (Issue #1086), e.g. when the `Engine` field storing it goes
    /// out of scope. Mirrors `MemoryOutput`'s "best-effort cleanup on
    /// drop" pattern elsewhere in this module -- a failure here (e.g. the
    /// lock file was already removed out of band) has nowhere to
    /// propagate to.
    fn drop(&mut self) {
        let _ = self.release();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::TempDir;

    fn create_test_storage() -> (TempDir, FileStorage) {
        let temp_dir = TempDir::new().unwrap();
        let config = FileStorageConfig::new(temp_dir.path());
        let storage = FileStorage::new(temp_dir.path(), config).unwrap();
        (temp_dir, storage)
    }

    #[test]
    fn test_file_storage_creation() {
        let (_temp_dir, storage) = create_test_storage();
        assert!(!storage.closed);
    }

    /// Issue #1587: a storage root created by `new`, and each missing parent,
    /// is synced into the directory that holds it, top-down.
    #[test]
    fn new_syncs_the_parent_of_each_directory_it_creates() {
        let temp_dir = TempDir::new().unwrap();
        let root = temp_dir.path().join("a").join("b").join("store");

        let trace = durable::SyncTrace::start();
        FileStorage::new(&root, FileStorageConfig::new(&root)).unwrap();

        assert!(root.is_dir());
        assert_eq!(
            trace.events(),
            vec![
                durable::SyncEvent::Dir(temp_dir.path().to_path_buf()),
                durable::SyncEvent::Dir(temp_dir.path().join("a")),
                durable::SyncEvent::Dir(temp_dir.path().join("a").join("b")),
            ]
        );
    }

    /// Issue #1587: opening an existing storage root syncs nothing.
    #[test]
    fn new_over_an_existing_directory_syncs_nothing() {
        let temp_dir = TempDir::new().unwrap();

        let trace = durable::SyncTrace::start();
        FileStorage::new(temp_dir.path(), FileStorageConfig::new(temp_dir.path())).unwrap();

        assert_eq!(trace.events(), Vec::new());
    }

    /// Write `bytes` to `name` through `storage`.
    fn write_file(storage: &FileStorage, name: &str, bytes: &[u8]) {
        let mut output = storage.create_output(name).unwrap();
        output.write_all(bytes).unwrap();
        output.close().unwrap();
    }

    /// The directories `trace` saw synced, relative to `root` (`.` for it).
    fn synced_dirs(trace: &durable::SyncTrace, root: &Path) -> Vec<String> {
        trace
            .events()
            .iter()
            .filter_map(|event| match event {
                durable::SyncEvent::Dir(dir) => {
                    let relative = dir.strip_prefix(root).unwrap();
                    Some(if relative.as_os_str().is_empty() {
                        ".".to_string()
                    } else {
                        relative.to_string_lossy().replace('\\', "/")
                    })
                }
                _ => None,
            })
            .collect()
    }

    /// A storage over a root that holds `sub/`, past its first sync.
    fn synced_storage() -> (TempDir, FileStorage) {
        let temp_dir = TempDir::new().unwrap();
        std::fs::create_dir(temp_dir.path().join("sub")).unwrap();
        let storage =
            FileStorage::new(temp_dir.path(), FileStorageConfig::new(temp_dir.path())).unwrap();
        storage.sync().unwrap();
        (temp_dir, storage)
    }

    /// Issue #1696: the first sync after `new` syncs every directory, for
    /// what an earlier process left unsynced, and a sync with no change
    /// since the last one syncs nothing.
    #[test]
    fn the_first_sync_walks_every_directory_and_a_sync_with_no_change_none() {
        let temp_dir = TempDir::new().unwrap();
        std::fs::create_dir_all(temp_dir.path().join("sub").join("deep")).unwrap();
        let storage =
            FileStorage::new(temp_dir.path(), FileStorageConfig::new(temp_dir.path())).unwrap();

        let trace = durable::SyncTrace::start();
        storage.sync().unwrap();
        assert_eq!(
            synced_dirs(&trace, temp_dir.path()),
            ["sub/deep", "sub", "."]
        );

        storage.sync().unwrap();
        assert_eq!(synced_dirs(&trace, temp_dir.path()).len(), 3);
    }

    /// Issue #1696: creating a file syncs its directory; truncating or
    /// appending to one that exists changes no entry and syncs nothing.
    #[test]
    fn a_new_file_syncs_its_directory_and_rewriting_one_syncs_nothing() {
        let (temp_dir, storage) = synced_storage();
        let trace = durable::SyncTrace::start();

        write_file(&storage, "sub/a", b"one");
        storage.sync().unwrap();
        assert_eq!(synced_dirs(&trace, temp_dir.path()), ["sub"]);

        write_file(&storage, "sub/a", b"two");
        let mut output = storage.create_output_append("sub/a").unwrap();
        output.write_all(b"three").unwrap();
        output.close().unwrap();
        storage.sync().unwrap();
        assert_eq!(synced_dirs(&trace, temp_dir.path()), ["sub"]);

        let mut output = storage.create_output_append("log").unwrap();
        output.write_all(b"entry").unwrap();
        output.close().unwrap();
        storage.sync().unwrap();
        assert_eq!(synced_dirs(&trace, temp_dir.path()), ["sub", "."]);
        assert_eq!(
            std::fs::read(temp_dir.path().join("sub/a")).unwrap(),
            b"twothree"
        );
    }

    /// Issue #1696: a rename syncs the directories of both names, a delete
    /// the directory of the file, and a delete of a missing file nothing.
    #[test]
    fn a_rename_syncs_both_directories_and_a_delete_its_own() {
        let (temp_dir, storage) = synced_storage();
        write_file(&storage, "a", b"a");
        write_file(&storage, "sub/b", b"b");
        storage.sync().unwrap();
        let trace = durable::SyncTrace::start();

        storage.rename_file("a", "sub/a").unwrap();
        storage.sync().unwrap();
        assert_eq!(synced_dirs(&trace, temp_dir.path()), ["sub", "."]);

        storage.delete_file("sub/b").unwrap();
        storage.delete_file("sub/missing").unwrap();
        storage.sync().unwrap();
        assert_eq!(synced_dirs(&trace, temp_dir.path()), ["sub", ".", "sub"]);

        storage.delete_file("missing").unwrap();
        storage.sync().unwrap();
        assert_eq!(synced_dirs(&trace, temp_dir.path()).len(), 3);
    }

    /// Issue #1696: a file in missing directories syncs each directory
    /// created and the directory that holds it, deepest first.
    #[test]
    fn creating_missing_directories_syncs_them_and_their_parents_deepest_first() {
        let (temp_dir, storage) = synced_storage();
        let trace = durable::SyncTrace::start();

        write_file(&storage, "x/y/f", b"f");
        storage.sync().unwrap();

        assert_eq!(synced_dirs(&trace, temp_dir.path()), ["x/y", "x", "."]);
    }

    /// Issue #1696: a directory whose sync failed is synced again by the
    /// next sync, and so is everything when the first walk failed.
    #[test]
    fn a_failed_directory_sync_is_retried_by_the_next_sync() {
        let temp_dir = TempDir::new().unwrap();
        std::fs::create_dir(temp_dir.path().join("sub")).unwrap();
        let storage =
            FileStorage::new(temp_dir.path(), FileStorageConfig::new(temp_dir.path())).unwrap();

        let trace = durable::SyncTrace::start();
        trace.fail_dir_sync(temp_dir.path());
        storage.sync().unwrap_err();
        drop(trace);
        let trace = durable::SyncTrace::start();
        storage.sync().unwrap();
        assert_eq!(synced_dirs(&trace, temp_dir.path()), ["sub", "."]);
        drop(trace);

        write_file(&storage, "a", b"a");
        write_file(&storage, "sub/b", b"b");
        let trace = durable::SyncTrace::start();
        trace.fail_dir_sync(temp_dir.path().join("sub"));
        storage.sync().unwrap_err();
        drop(trace);
        let trace = durable::SyncTrace::start();
        storage.sync().unwrap();
        assert_eq!(synced_dirs(&trace, temp_dir.path()), ["sub", "."]);
    }

    /// Set the permission bits of `path`.
    #[cfg(unix)]
    fn set_mode(path: &Path, mode: u32) {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
    }

    /// Whether this process is denied a directory of mode `000`. Root is
    /// not, so the cases of a directory that cannot be listed cannot be
    /// made there.
    #[cfg(unix)]
    fn permissions_apply() -> bool {
        let probe = TempDir::new().unwrap();
        let dir = probe.path().join("probe");
        std::fs::create_dir(&dir).unwrap();
        set_mode(&dir, 0o000);
        let denied = std::fs::read_dir(&dir).is_err();
        set_mode(&dir, 0o700);
        denied
    }

    /// Issue #1920: the first sync leaves out a directory below the root
    /// that it cannot list for lack of permission and that holds nothing
    /// the storage changed, rather than failing, and every later sync with
    /// it: one of mode `000`, one of `0300`, the subdirectory of one of
    /// `0400` (which is listed and synced, but cannot be searched), and a
    /// symlink to a directory of mode `000` outside the root. Each is tried
    /// once, as Windows may sync a directory it cannot list, which Unix
    /// cannot.
    #[cfg(unix)]
    #[test]
    fn the_first_sync_leaves_out_a_foreign_directory_it_cannot_list() {
        if !permissions_apply() {
            eprintln!("permissions do not apply to this process; skipping");
            return;
        }
        let temp_dir = TempDir::new().unwrap();
        let root = temp_dir.path();
        let outside = TempDir::new().unwrap();
        for name in ["f", "g", "h/s", "kept"] {
            std::fs::create_dir_all(root.join(name)).unwrap();
        }
        std::os::unix::fs::symlink(outside.path(), root.join("l")).unwrap();
        let storage = FileStorage::new(root, FileStorageConfig::new(root)).unwrap();
        let modes = [("f", 0o000), ("g", 0o300), ("h", 0o400)];
        for (name, mode) in modes {
            set_mode(&root.join(name), mode);
        }
        set_mode(outside.path(), 0o000);

        let trace = durable::SyncTrace::start();
        let first = storage.sync();
        let second = storage.sync();
        let mut synced = synced_dirs(&trace, root);
        drop(trace);
        for (name, _) in modes {
            set_mode(&root.join(name), 0o700);
        }
        set_mode(outside.path(), 0o700);

        first.unwrap();
        second.unwrap();
        synced.sort();
        // Every directory the walk reached, each tried once, by the first
        // sync only; nothing under `f`, `g`, `h/s` or `l` is reached.
        assert_eq!(synced, [".", "f", "g", "h", "h/s", "kept", "l"]);
    }

    /// Issue #1920: a symbolic link whose target cannot be looked up for
    /// lack of permission is walked as a directory, so one the storage
    /// wrote into through it fails the first sync, naming it, rather than
    /// being passed over as a link that cannot be followed.
    #[cfg(unix)]
    #[test]
    fn the_first_sync_fails_on_a_changed_directory_behind_a_link_it_cannot_follow() {
        if !permissions_apply() {
            eprintln!("permissions do not apply to this process; skipping");
            return;
        }
        let temp_dir = TempDir::new().unwrap();
        let root = temp_dir.path();
        let outside = TempDir::new().unwrap();
        std::fs::create_dir(outside.path().join("t")).unwrap();
        std::os::unix::fs::symlink(outside.path().join("t"), root.join("l")).unwrap();
        let storage = FileStorage::new(root, FileStorageConfig::new(root)).unwrap();
        write_file(&storage, "l/x", b"x");
        set_mode(outside.path(), 0o600);
        let failed = storage.sync();
        set_mode(outside.path(), 0o700);

        let err = failed.unwrap_err().to_string();
        assert!(err.contains(&root.join("l").display().to_string()), "{err}");
    }

    /// Issue #1920: a directory the storage changed is not left out: one it
    /// cannot list fails the first sync, naming it, and the next sync walks
    /// again.
    #[cfg(unix)]
    #[test]
    fn the_first_sync_fails_on_a_changed_directory_it_cannot_list() {
        if !permissions_apply() {
            eprintln!("permissions do not apply to this process; skipping");
            return;
        }
        let temp_dir = TempDir::new().unwrap();
        let root = temp_dir.path();
        let storage = FileStorage::new(root, FileStorageConfig::new(root)).unwrap();
        write_file(&storage, "a/x", b"x");
        let a = root.join("a");
        set_mode(&a, 0o300);
        let failed = storage.sync();
        set_mode(&a, 0o700);

        let err = failed.unwrap_err().to_string();
        assert!(err.contains(&a.display().to_string()), "{err}");
        let trace = durable::SyncTrace::start();
        storage.sync().unwrap();
        let mut synced = synced_dirs(&trace, root);
        synced.sort();
        assert_eq!(synced, [".", "a"]);
    }

    /// Issue #1920: nor is a directory that holds a changed one: with `p`
    /// searchable but not listable, a file written into `p/q` fails the
    /// first sync, naming `p`, since the walk cannot reach `p/q`.
    #[cfg(unix)]
    #[test]
    fn the_first_sync_fails_on_a_directory_that_holds_a_changed_one() {
        if !permissions_apply() {
            eprintln!("permissions do not apply to this process; skipping");
            return;
        }
        let temp_dir = TempDir::new().unwrap();
        let root = temp_dir.path();
        std::fs::create_dir_all(root.join("p").join("q")).unwrap();
        let storage = FileStorage::new(root, FileStorageConfig::new(root)).unwrap();
        write_file(&storage, "p/q/x", b"x");
        let p = root.join("p");
        set_mode(&p, 0o100);
        let failed = storage.sync();
        set_mode(&p, 0o700);

        let err = failed.unwrap_err().to_string();
        assert!(err.contains(&p.display().to_string()), "{err}");
    }

    /// Issue #1920: the root is never left out: one that cannot be listed
    /// fails the first sync, with nothing written before it.
    #[cfg(unix)]
    #[test]
    fn the_first_sync_fails_on_a_root_it_cannot_list() {
        if !permissions_apply() {
            eprintln!("permissions do not apply to this process; skipping");
            return;
        }
        let temp_dir = TempDir::new().unwrap();
        let root = temp_dir.path();
        let storage = FileStorage::new(root, FileStorageConfig::new(root)).unwrap();
        set_mode(root, 0o300);
        let failed = storage.sync();
        set_mode(root, 0o700);

        let err = failed.unwrap_err().to_string();
        assert!(err.contains(&root.display().to_string()), "{err}");
    }

    /// Issue #1920, on Windows: a foreign directory denied to everyone the
    /// rights to list it and to flush it (`RD`, `WD`, `AD`), as `System
    /// Volume Information` at a drive's root is, is left out of the first
    /// sync, which passes; one denied only the right to list it is synced,
    /// as flushing it needs other rights.
    #[cfg(windows)]
    #[test]
    fn the_first_sync_leaves_out_a_foreign_directory_it_cannot_list_or_flush() {
        // Removes the denies, also when an assertion fails, so that the
        // temporary directory can be removed.
        struct Allow(Vec<PathBuf>);
        impl Drop for Allow {
            fn drop(&mut self) {
                for dir in &self.0 {
                    let _ = std::process::Command::new("icacls")
                        .arg(dir)
                        .args(["/remove:d", "*S-1-1-0"])
                        .output();
                }
            }
        }

        let temp_dir = TempDir::new().unwrap();
        let root = temp_dir.path();
        let mut allow = Allow(Vec::new());
        // `*S-1-1-0` is Everyone, `RD` is `FILE_LIST_DIRECTORY`, `WD` is
        // `FILE_ADD_FILE` and `AD` is `FILE_ADD_SUBDIRECTORY`.
        for (name, rights) in [
            ("denied_all", "*S-1-1-0:(RD,WD,AD)"),
            ("denied_list", "*S-1-1-0:(RD)"),
        ] {
            let dir = root.join(name);
            std::fs::create_dir(&dir).unwrap();
            let output = std::process::Command::new("icacls")
                .arg(&dir)
                .args(["/deny", rights])
                .output()
                .unwrap();
            allow.0.push(dir.clone());
            assert!(output.status.success(), "icacls failed: {output:?}");
            if std::fs::read_dir(&dir).is_ok() {
                // A process whose backup privilege is enabled bypasses the
                // ACL.
                eprintln!("the ACL is not enforced for this process; skipping");
                return;
            }
        }
        std::fs::create_dir(root.join("kept")).unwrap();
        let storage = FileStorage::new(root, FileStorageConfig::new(root)).unwrap();

        let trace = durable::SyncTrace::start();
        storage.sync().unwrap();
        let mut synced = synced_dirs(&trace, root);
        synced.sort();
        assert_eq!(synced, [".", "denied_all", "denied_list", "kept"]);
        drop(trace);
        // The directory denied only the listing is one Windows can flush.
        durable::sync_dir(&root.join("denied_list")).unwrap();
    }

    /// Issue #1086: `Storage::lock_manager()` must actually be wired to
    /// `FileStorage`'s lock manager, not just return `None` (the trait
    /// default every other implementor keeps).
    #[test]
    fn lock_manager_returns_the_file_lock_manager() {
        let (_temp_dir, storage) = create_test_storage();
        assert!(
            storage.lock_manager().is_some(),
            "FileStorage must override the Storage::lock_manager() default"
        );
    }

    /// Two independent lock managers over the SAME directory (simulating
    /// two `FileStorage` instances -- i.e. two processes, or two `Engine`s
    /// in this one -- opening the same index) must not both succeed in
    /// acquiring the same lock name.
    #[test]
    fn try_acquire_lock_rejects_a_second_holder_over_the_same_directory() {
        let temp_dir = TempDir::new().unwrap();
        let first = FileLockManager::new(temp_dir.path().to_path_buf());
        let second = FileLockManager::new(temp_dir.path().to_path_buf());

        let first_lock = first.try_acquire_lock("engine").unwrap();
        assert!(first_lock.is_some(), "the first holder must succeed");

        let second_lock = second.try_acquire_lock("engine").unwrap();
        assert!(
            second_lock.is_none(),
            "a second holder over the same directory must be rejected, not silently succeed"
        );
    }

    /// Once the first holder's lock is dropped, a fresh acquisition attempt
    /// (as a fresh `FileStorage`/process reopening the same directory
    /// would make) must succeed -- the lock releases itself automatically
    /// (Issue #1086's `Drop for FileLockWrapper`), it isn't stuck until an
    /// explicit `release()` call nobody makes.
    #[test]
    fn dropping_the_lock_lets_a_fresh_acquisition_succeed() {
        let temp_dir = TempDir::new().unwrap();
        let manager = FileLockManager::new(temp_dir.path().to_path_buf());

        let first_lock = manager.try_acquire_lock("engine").unwrap();
        assert!(first_lock.is_some());
        drop(first_lock);

        let second_lock = manager.try_acquire_lock("engine").unwrap();
        assert!(
            second_lock.is_some(),
            "dropping the first lock must release it so a fresh acquisition succeeds"
        );
    }

    /// Releasing a lock (whether via an explicit `release()` call or via
    /// `Drop`) must clear the manager's own bookkeeping, not just remove
    /// the on-disk file -- otherwise `lock_exists()` would keep reporting
    /// `true` for a name nothing holds any more.
    #[test]
    fn release_clears_lock_exists() {
        let temp_dir = TempDir::new().unwrap();
        let manager = FileLockManager::new(temp_dir.path().to_path_buf());

        let mut lock = manager.acquire_lock("engine").unwrap();
        assert!(manager.lock_exists("engine"));

        lock.release().unwrap();
        assert!(
            !manager.lock_exists("engine"),
            "release() must clear the manager's bookkeeping for this name"
        );
    }

    /// Construct a `FileOutput` directly (bypassing the `Storage` trait) so
    /// tests can read its test-only `sync_count`.
    fn open_file_output(dir: &TempDir, name: &str) -> FileOutput {
        let file = File::create(dir.path().join(name)).unwrap();
        FileOutput::new(file, 8192, false).unwrap()
    }

    /// #877: `flush_and_sync()` followed by `close()` with no intervening
    /// write must fsync exactly once, not twice — `close()` must recognize
    /// `flush_and_sync` already made everything durable.
    #[test]
    fn flush_and_sync_then_close_syncs_once() {
        let temp_dir = TempDir::new().unwrap();
        let mut output = open_file_output(&temp_dir, "a.bin");

        output.write_all(b"hello").unwrap();
        output.flush_and_sync().unwrap();
        assert_eq!(output.sync_count, 1, "flush_and_sync must fsync once");

        output.close().unwrap();
        assert_eq!(
            output.sync_count, 1,
            "close() must skip a redundant fsync when nothing was written \
             since the last flush_and_sync (#877)"
        );
    }

    /// #877: a handle that is closed WITHOUT ever calling `flush_and_sync`
    /// must still fsync on close — the optimization only applies when
    /// `flush_and_sync` already covered everything.
    #[test]
    fn close_without_flush_and_sync_still_syncs() {
        let temp_dir = TempDir::new().unwrap();
        let mut output = open_file_output(&temp_dir, "b.bin");

        output.write_all(b"hello").unwrap();
        output.close().unwrap();

        assert_eq!(
            output.sync_count, 1,
            "close() must still fsync when nothing has synced this data yet"
        );
    }

    /// #877: a write AFTER `flush_and_sync()` re-dirties the handle, so the
    /// following `close()` must fsync again — the skip is only safe when
    /// nothing changed since the last sync.
    #[test]
    fn write_after_flush_and_sync_forces_close_to_sync_again() {
        let temp_dir = TempDir::new().unwrap();
        let mut output = open_file_output(&temp_dir, "c.bin");

        output.write_all(b"first").unwrap();
        output.flush_and_sync().unwrap();
        assert_eq!(output.sync_count, 1);

        output.write_all(b"second").unwrap();
        output.close().unwrap();
        assert_eq!(
            output.sync_count, 2,
            "a write after flush_and_sync must still be synced on close"
        );
    }

    /// Issue #2062: `start_sync` hands what was written to the file, and the
    /// sync it returns runs while the handle is written to again. It covers
    /// only what was written before, so `close()` skips its own fsync only if
    /// nothing was written since.
    #[test]
    fn a_started_sync_covers_what_was_written_before_it() {
        for written_meanwhile in [false, true] {
            let temp_dir = TempDir::new().unwrap();
            let mut output = open_file_output(&temp_dir, "d.bin");

            output.write_all(b"first").unwrap();
            let pending = output.start_sync().unwrap().expect("a file syncs apart");
            let read = || std::fs::read(temp_dir.path().join("d.bin")).unwrap();
            assert_eq!(read(), b"first", "the bytes are with the file system");

            if written_meanwhile {
                output.write_all(b"second").unwrap();
            }
            pending.run().unwrap();
            output.close().unwrap();
            assert_eq!(output.sync_count, usize::from(written_meanwhile));
            let expected: &[u8] = if written_meanwhile {
                b"firstsecond"
            } else {
                b"first"
            };
            assert_eq!(read(), expected);
        }
    }

    /// Issue #2062: a boxed output starts the sync of the one in the box,
    /// rather than the default's, which leaves it to the caller.
    #[test]
    fn a_boxed_output_starts_the_sync_of_its_content() {
        let temp_dir = TempDir::new().unwrap();
        let mut boxed: Box<dyn StorageOutput> = Box::new(open_file_output(&temp_dir, "f.bin"));
        assert!(StorageOutput::start_sync(&mut boxed).unwrap().is_some());
    }

    /// Issue #2062: a started sync that never ran makes nothing durable, so
    /// `close()` syncs.
    #[test]
    fn a_started_sync_that_never_ran_leaves_the_sync_to_close() {
        let temp_dir = TempDir::new().unwrap();
        let mut output = open_file_output(&temp_dir, "e.bin");
        output.write_all(b"hello").unwrap();
        drop(output.start_sync().unwrap());
        output.close().unwrap();
        assert_eq!(output.sync_count, 1);
    }

    /// #877: an empty handle (never written to) closed with no prior
    /// `flush_and_sync` still fsyncs once, matching historical behavior for
    /// callers that create-then-immediately-close (e.g. recreating an empty
    /// file).
    #[test]
    fn close_with_no_writes_still_syncs_once() {
        let temp_dir = TempDir::new().unwrap();
        let mut output = open_file_output(&temp_dir, "d.bin");
        output.close().unwrap();
        assert_eq!(output.sync_count, 1);
    }

    /// #877: durability is unaffected when `close()` skips its fsync — every
    /// byte written before `close()` is readable back after reopening, on the
    /// path where `flush_and_sync` ran first and `close()` relies on it
    /// (the exact case the skip applies to).
    #[test]
    fn data_survives_close_after_prior_flush_and_sync() {
        let temp_dir = TempDir::new().unwrap();
        let storage =
            FileStorage::new(temp_dir.path(), FileStorageConfig::new(temp_dir.path())).unwrap();

        let mut out = storage.create_output("synced_then_closed.bin").unwrap();
        out.write_all(b"synced then closed").unwrap();
        out.flush_and_sync().unwrap();
        out.close().unwrap();

        let mut input = storage.open_input("synced_then_closed.bin").unwrap();
        let mut buf = Vec::new();
        input.read_to_end(&mut buf).unwrap();
        assert_eq!(buf, b"synced then closed");
    }

    /// #877: durability holds on the other path too — `close()` alone, with
    /// no prior `flush_and_sync`, must still fsync (per
    /// `close_without_flush_and_sync_still_syncs`) and the data must survive.
    #[test]
    fn data_survives_close_without_prior_flush_and_sync() {
        let temp_dir = TempDir::new().unwrap();
        let storage =
            FileStorage::new(temp_dir.path(), FileStorageConfig::new(temp_dir.path())).unwrap();

        let mut out = storage.create_output("closed_only.bin").unwrap();
        out.write_all(b"closed without a prior sync").unwrap();
        out.close().unwrap();

        let mut input = storage.open_input("closed_only.bin").unwrap();
        let mut buf = Vec::new();
        input.read_to_end(&mut buf).unwrap();
        assert_eq!(buf, b"closed without a prior sync");
    }

    #[test]
    fn mmap_input_as_slice_returns_remaining_bytes() {
        // Issue #504: MmapInput exposes a zero-copy slice into the
        // mapped region from the current read position. Without mmap
        // (default config), the BufReader-backed FileInput returns
        // None via the trait default.
        let temp_dir = TempDir::new().unwrap();
        let mut config = FileStorageConfig::new(temp_dir.path());
        config.use_mmap = true;
        let storage = FileStorage::new(temp_dir.path(), config).unwrap();

        let mut output = storage.create_output("data.bin").unwrap();
        output.write_all(b"abcdefghij").unwrap();
        output.close().unwrap();

        let mut input = storage.open_input("data.bin").unwrap();
        assert_eq!(input.as_slice(), Some(&b"abcdefghij"[..]));

        let mut head = [0u8; 3];
        input.read_exact(&mut head).unwrap();
        assert_eq!(&head, b"abc");
        assert_eq!(input.as_slice(), Some(&b"defghij"[..]));

        input.seek(SeekFrom::End(0)).unwrap();
        assert_eq!(input.as_slice(), Some(&[][..]));
    }

    #[test]
    fn buffered_file_input_falls_back_to_none() {
        // When use_mmap is disabled, FileInput is buffered I/O and
        // cannot expose a zero-copy slice. Callers must use the
        // Read+Seek fallback. Issue #504 flipped the default to mmap,
        // so this test now constructs a config that opts out.
        let temp_dir = TempDir::new().unwrap();
        let mut config = FileStorageConfig::new(temp_dir.path());
        config.use_mmap = false;
        let storage = FileStorage::new(temp_dir.path(), config).unwrap();
        let mut output = storage.create_output("data.bin").unwrap();
        output.write_all(b"abc").unwrap();
        output.close().unwrap();
        let input = storage.open_input("data.bin").unwrap();
        assert_eq!(input.as_slice(), None);
    }

    #[test]
    fn create_output_releases_mmap_lock() {
        // Issue #508: with `use_mmap=true`, rewriting a file via
        // `create_output` would hit `ERROR_USER_MAPPED_FILE` on
        // Windows if the storage still held a cached `Arc<Mmap>`.
        // `evict_mmap` (called from `create_output`) drops the cache
        // entry before the truncate so the OS releases the lock.
        //
        // On Unix this assertion is a tautology — the kernel allows
        // truncate while mapped. On Windows it is the actual
        // regression gate; without the eviction the second
        // `create_output` would fail with os error 1224.
        let temp_dir = TempDir::new().unwrap();
        let mut config = FileStorageConfig::new(temp_dir.path());
        config.use_mmap = true;
        let storage = FileStorage::new(temp_dir.path(), config).unwrap();

        let mut output = storage.create_output("segment.bin").unwrap();
        output.write_all(b"old-content").unwrap();
        output.close().unwrap();

        {
            // Take a read mapping so the cache holds an Arc<Mmap>.
            // Scope ends here, but the cached clone in FileStorage
            // outlives this drop until we call `create_output` again.
            let mut input = storage.open_input("segment.bin").unwrap();
            assert_eq!(input.as_slice(), Some(&b"old-content"[..]));
            let mut buf = Vec::new();
            input.read_to_end(&mut buf).unwrap();
            assert_eq!(buf, b"old-content");
        }

        // Re-write — must succeed on every OS now that
        // `create_output` evicts the cache first.
        let mut output = storage.create_output("segment.bin").unwrap();
        output.write_all(b"new-content").unwrap();
        output.close().unwrap();

        let mut input = storage.open_input("segment.bin").unwrap();
        let mut buf = Vec::new();
        input.read_to_end(&mut buf).unwrap();
        assert_eq!(buf, b"new-content");
    }

    #[test]
    fn delete_file_releases_mmap_lock() {
        // Sibling of `create_output_releases_mmap_lock` — same
        // mechanism, exercised through the `delete_file` path that
        // segment-manager merge / compaction calls (Issue #508).
        let temp_dir = TempDir::new().unwrap();
        let mut config = FileStorageConfig::new(temp_dir.path());
        config.use_mmap = true;
        let storage = FileStorage::new(temp_dir.path(), config).unwrap();

        let mut output = storage.create_output("doomed.bin").unwrap();
        output.write_all(b"will-be-removed").unwrap();
        output.close().unwrap();

        {
            let _input = storage.open_input("doomed.bin").unwrap();
            // _input drops here; FileStorage still holds the cached
            // Arc<Mmap> at this point.
        }

        // `delete_file` evicts the cached mapping first. On NTFS the
        // deletion of a mapped file succeeds anyway (Issue #1488); the
        // re-create below checks that no stale mapping is served.
        storage.delete_file("doomed.bin").unwrap();
        assert!(!storage.file_exists("doomed.bin"));

        // Re-create to confirm the cache slot is genuinely gone, not
        // just shadowed.
        let mut output = storage.create_output("doomed.bin").unwrap();
        output.write_all(b"fresh").unwrap();
        output.close().unwrap();
        let mut input = storage.open_input("doomed.bin").unwrap();
        let mut buf = Vec::new();
        input.read_to_end(&mut buf).unwrap();
        assert_eq!(buf, b"fresh");
    }

    /// Issue #1488: a file an input maps can be deleted, and another file
    /// renamed onto its name, while the input is alive, and the input keeps
    /// reading the old bytes. The vector readers under `Lazy` loading keep
    /// their segment's input for their lifetime, and a merge or a purge
    /// deletes the segment's files meanwhile. On Windows this holds on
    /// NTFS, whose deletion and renaming follow POSIX semantics; truncating
    /// a mapped file in place fails there (os error 1224), which no path
    /// does.
    #[test]
    fn a_mapped_file_can_be_deleted_or_renamed_onto_while_an_input_maps_it() {
        let temp_dir = TempDir::new().unwrap();
        let mut config = FileStorageConfig::new(temp_dir.path());
        config.use_mmap = true;
        let storage = FileStorage::new(temp_dir.path(), config).unwrap();
        let write = |name: &str, bytes: &[u8]| {
            let mut output = storage.create_output(name).unwrap();
            output.write_all(bytes).unwrap();
            output.close().unwrap();
        };
        let read = |name: &str| {
            let mut input = storage.open_input(name).unwrap();
            let mut bytes = Vec::new();
            input.read_to_end(&mut bytes).unwrap();
            bytes
        };

        write("deleted.bin", b"old");
        let kept = storage
            .open_input("deleted.bin")
            .unwrap()
            .clone_input()
            .unwrap();
        assert_eq!(
            kept.as_slice(),
            Some(&b"old"[..]),
            "the input maps the file"
        );
        storage.delete_file("deleted.bin").unwrap();
        assert!(!storage.file_exists("deleted.bin"));
        assert!(
            !storage
                .list_files()
                .unwrap()
                .iter()
                .any(|name| name == "deleted.bin")
        );
        assert_eq!(kept.as_slice(), Some(&b"old"[..]));
        write("deleted.bin", b"new");
        assert_eq!(read("deleted.bin"), b"new");
        assert_eq!(kept.as_slice(), Some(&b"old"[..]));
        drop(kept);

        write("replaced.bin", b"old");
        let kept = storage
            .open_input("replaced.bin")
            .unwrap()
            .clone_input()
            .unwrap();
        assert_eq!(
            kept.as_slice(),
            Some(&b"old"[..]),
            "the input maps the file"
        );
        write("replaced.bin.tmp", b"new");
        storage
            .rename_file("replaced.bin.tmp", "replaced.bin")
            .unwrap();
        assert_eq!(read("replaced.bin"), b"new");
        assert_eq!(kept.as_slice(), Some(&b"old"[..]));
    }

    #[test]
    fn config_new_defaults_use_mmap_true() {
        // Issue #504 (Unix) and Issue #508 (Windows): mmap is the
        // default on every platform now. The opt-out is the
        // `LAURUS_NO_MMAP=1` env var, applied symmetrically by both
        // `platform/unix.rs` and `platform/windows.rs`.
        let temp_dir = TempDir::new().unwrap();
        let prior = std::env::var("LAURUS_NO_MMAP").ok();
        // SAFETY: this test temporarily mutates a process-global env
        // var. It restores the prior state before returning so other
        // tests in the binary are unaffected. Rust 2024 marks
        // `remove_var`/`set_var` unsafe because they are not
        // synchronised with concurrent threads; cargo test parallel
        // sandboxing means another concurrent test could observe the
        // intermediate state, but in practice the storage tests do
        // not branch on LAURUS_NO_MMAP outside of this test, so the
        // race is harmless.
        unsafe {
            std::env::remove_var("LAURUS_NO_MMAP");
        }
        let cfg = FileStorageConfig::new(temp_dir.path());
        assert!(cfg.use_mmap, "default config must enable mmap");
        unsafe {
            std::env::set_var("LAURUS_NO_MMAP", "1");
        }
        let cfg = FileStorageConfig::new(temp_dir.path());
        assert!(
            !cfg.use_mmap,
            "LAURUS_NO_MMAP=1 must opt out of the mmap default"
        );
        unsafe {
            match prior {
                Some(v) => std::env::set_var("LAURUS_NO_MMAP", v),
                None => std::env::remove_var("LAURUS_NO_MMAP"),
            }
        }
    }

    #[test]
    fn test_create_and_read_file() {
        let (_temp_dir, storage) = create_test_storage();

        // Create a file
        let mut output = storage.create_output("test.txt").unwrap();
        output.write_all(b"Hello, World!").unwrap();
        output.close().unwrap();

        // Read the file
        let mut input = storage.open_input("test.txt").unwrap();
        let mut buffer = Vec::new();
        input.read_to_end(&mut buffer).unwrap();

        assert_eq!(buffer, b"Hello, World!");
        assert_eq!(input.size().unwrap(), 13);
    }

    #[test]
    fn test_file_operations() {
        let (_temp_dir, storage) = create_test_storage();

        // File doesn't exist initially
        assert!(!storage.file_exists("nonexistent.txt"));

        // Create a file
        let mut output = storage.create_output("test.txt").unwrap();
        output.write_all(b"Test content").unwrap();
        output.close().unwrap();

        // File exists now
        assert!(storage.file_exists("test.txt"));

        // Check file size
        assert_eq!(storage.file_size("test.txt").unwrap(), 12);

        // List files
        let files = storage.list_files().unwrap();
        assert_eq!(files, vec!["test.txt"]);

        // Rename file
        storage.rename_file("test.txt", "renamed.txt").unwrap();
        assert!(!storage.file_exists("test.txt"));
        assert!(storage.file_exists("renamed.txt"));

        // Delete file
        storage.delete_file("renamed.txt").unwrap();
        assert!(!storage.file_exists("renamed.txt"));
    }

    #[test]
    fn test_temp_file_creation() {
        let (_temp_dir, storage) = create_test_storage();

        let (temp_name, mut output) = storage.create_temp_output("test").unwrap();

        assert!(temp_name.starts_with("test_"));
        assert!(temp_name.ends_with(".tmp"));

        output.write_all(b"Temporary content").unwrap();
        output.close().unwrap();

        assert!(storage.file_exists(&temp_name));
        assert_eq!(storage.file_size(&temp_name).unwrap(), 17);
    }

    #[test]
    fn test_file_not_found() {
        let (_temp_dir, storage) = create_test_storage();

        let result = storage.open_input("nonexistent.txt");
        assert!(result.is_err());

        let result = storage.file_size("nonexistent.txt");
        assert!(result.is_err());
    }

    #[test]
    fn test_storage_close() {
        let (_temp_dir, mut storage) = create_test_storage();

        storage.close().unwrap();
        assert!(storage.closed);

        // Operations should fail after close
        let result = storage.create_output("test.txt");
        assert!(result.is_err());
    }

    /// Issue #1907: `try_file_exists` tells a missing file from one whose
    /// existence cannot be checked, here a symlink to itself, where
    /// `file_exists` answers `false` for both. A dangling symlink is missing,
    /// as `open_input` reports it not found.
    #[cfg(unix)]
    #[test]
    fn try_file_exists_reports_a_file_it_cannot_check() {
        let (temp_dir, storage) = create_test_storage();
        let mut output = storage.create_output("here.bin").unwrap();
        output.write_all(b"data").unwrap();
        output.close().unwrap();
        std::os::unix::fs::symlink("loop.bin", temp_dir.path().join("loop.bin")).unwrap();
        std::os::unix::fs::symlink("nowhere.bin", temp_dir.path().join("dangling.bin")).unwrap();

        assert!(storage.try_file_exists("here.bin").unwrap());
        assert!(!storage.try_file_exists("missing.bin").unwrap());
        assert!(!storage.try_file_exists("dangling.bin").unwrap());
        let err = storage.try_file_exists("loop.bin").unwrap_err().to_string();
        assert!(err.contains("loop.bin"), "{err}");
        assert!(!storage.file_exists("loop.bin"));
        assert!(!storage.file_exists("dangling.bin"));
    }

    /// Issue #1914: a listing reports, naming it, a symbolic link it cannot
    /// follow and a directory it visits and cannot list, rather than
    /// leaving their files out; it still skips a dangling link and a name
    /// that is not UTF-8, which cannot be files laurus wrote, and does not
    /// visit a directory outside its prefix.
    #[cfg(unix)]
    #[test]
    fn a_listing_reports_what_it_cannot_read() {
        use std::os::unix::fs::PermissionsExt;

        let (temp_dir, storage) = create_test_storage();
        for name in ["a/here.bin", "b/x.bin"] {
            let mut output = storage.create_output(name).unwrap();
            output.write_all(b"data").unwrap();
            output.close().unwrap();
        }
        let a = temp_dir.path().join("a");
        std::os::unix::fs::symlink("nowhere.bin", a.join("dangling.bin")).unwrap();
        // APFS refuses a name that is not UTF-8.
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::ffi::OsStrExt;
            std::fs::write(a.join(std::ffi::OsStr::from_bytes(b"\xff.bin")), b"x").unwrap();
        }
        assert_eq!(
            storage.list_files_with_prefix("a/").unwrap(),
            vec!["a/here.bin"]
        );

        std::os::unix::fs::symlink("loop.bin", a.join("loop.bin")).unwrap();
        let err = storage
            .list_files_with_prefix("a/")
            .unwrap_err()
            .to_string();
        assert!(err.contains("a/loop.bin"), "{err}");
        // Outside the prefix, `a/` is not visited.
        assert_eq!(
            storage.list_files_with_prefix("b/").unwrap(),
            vec!["b/x.bin"]
        );
        std::fs::remove_file(a.join("loop.bin")).unwrap();

        let b = temp_dir.path().join("b");
        std::fs::set_permissions(&b, std::fs::Permissions::from_mode(0o300)).unwrap();
        // Root passes the permission check, so the case cannot be made.
        let makes_the_case = std::fs::read_dir(&b).is_err();
        let under = storage.list_files_with_prefix("b/");
        let outside = storage.list_files_with_prefix("a/");
        let all = storage.list_files();
        std::fs::set_permissions(&b, std::fs::Permissions::from_mode(0o700)).unwrap();
        if makes_the_case {
            let err = under.unwrap_err().to_string();
            assert!(err.contains(&b.display().to_string()), "{err}");
            assert!(all.is_err(), "{all:?}");
        }
        assert_eq!(outside.unwrap(), vec!["a/here.bin"]);
    }

    /// Issue #1907: a temporary name that cannot be checked, here a symlink
    /// to itself, is skipped as a taken one is, rather than failing the
    /// creation: a file may be there, as one deleted on Windows while
    /// another handle holds it open is.
    #[cfg(unix)]
    #[test]
    fn create_temp_output_skips_a_name_it_cannot_check() {
        let (temp_dir, storage) = create_test_storage();
        std::os::unix::fs::symlink("test_0.tmp", temp_dir.path().join("test_0.tmp")).unwrap();

        let (name, _output) = storage.create_temp_output("test").unwrap();

        assert_eq!(name, "test_1.tmp");
    }

    /// Issue #1907: a path that cannot name a file is missing, as
    /// `file_exists` answers, rather than an error: one under a component
    /// that is a file, one with a name too long for the file system, and one
    /// with a NUL byte. A query on a field whose name makes such a path
    /// asks for one.
    #[cfg(unix)]
    #[test]
    fn a_path_that_cannot_name_a_file_is_missing() {
        let (_temp_dir, storage) = create_test_storage();
        let mut output = storage.create_output("here.bin").unwrap();
        output.write_all(b"data").unwrap();
        output.close().unwrap();

        for name in ["here.bin/inside.bin", &"x".repeat(300), "a\0b"] {
            assert!(!storage.try_file_exists(name).unwrap(), "{name:?}");
            assert!(!storage.file_exists(name), "{name:?}");
        }
    }

    /// Issue #1907: a file in a directory without search permission can be
    /// neither checked nor deleted, so `try_file_exists` and `delete_file`
    /// return the error and the file stays; `delete_file` used to return
    /// `Ok` and leave it. A missing file is still deleted with `Ok`.
    #[cfg(unix)]
    #[test]
    fn a_file_that_cannot_be_checked_is_not_taken_as_missing() {
        use std::os::unix::fs::PermissionsExt;

        let (temp_dir, storage) = create_test_storage();
        let mut output = storage.create_output("sub/a.bin").unwrap();
        output.write_all(b"data").unwrap();
        output.close().unwrap();
        let sub = temp_dir.path().join("sub");
        std::fs::set_permissions(&sub, std::fs::Permissions::from_mode(0o600)).unwrap();
        // Root passes the permission check, so the case cannot be made.
        let makes_the_case = sub.join("a.bin").try_exists().is_err();
        let exists = storage.try_file_exists("sub/a.bin");
        let deleted = storage.delete_file("sub/a.bin");
        std::fs::set_permissions(&sub, std::fs::Permissions::from_mode(0o700)).unwrap();

        if makes_the_case {
            assert!(exists.is_err(), "{exists:?}");
            assert!(deleted.is_err(), "{deleted:?}");
            assert!(sub.join("a.bin").exists(), "the file stays");
        }
        assert!(storage.delete_file("missing.bin").is_ok());
    }

    /// Issue #1907: a closed storage cannot tell, so `try_file_exists`
    /// returns the error `open_input` returns, where `file_exists` answers
    /// `false`.
    #[test]
    fn try_file_exists_on_a_closed_storage_is_an_error() {
        let (_temp_dir, mut storage) = create_test_storage();
        let mut output = storage.create_output("here.bin").unwrap();
        output.write_all(b"data").unwrap();
        output.close().unwrap();
        storage.close().unwrap();

        assert!(!storage.file_exists("here.bin"));
        let err = storage.try_file_exists("here.bin").unwrap_err().to_string();
        let open = storage.open_input("here.bin").err().unwrap().to_string();
        assert_eq!(err, open);
    }

    #[test]
    fn test_mmap_storage() {
        let temp_dir = TempDir::new().unwrap();
        let mut config = FileStorageConfig::new(temp_dir.path());
        config.use_mmap = true;
        let storage = FileStorage::new(temp_dir.path(), config).unwrap();

        // Create a file
        let mut output = storage.create_output("test_mmap.txt").unwrap();
        output.write_all(b"Hello, Memory-Mapped World!").unwrap();
        output.close().unwrap();

        // Read the file using mmap
        let mut input = storage.open_input("test_mmap.txt").unwrap();
        let mut buffer = Vec::new();
        input.read_to_end(&mut buffer).unwrap();

        assert_eq!(buffer, b"Hello, Memory-Mapped World!");
        assert_eq!(input.size().unwrap(), 27);
    }

    #[test]
    fn test_mmap_cache() {
        let temp_dir = TempDir::new().unwrap();
        let mut config = FileStorageConfig::new(temp_dir.path());
        config.use_mmap = true;
        let storage = FileStorage::new(temp_dir.path(), config).unwrap();

        // Create a file
        let mut output = storage.create_output("cached.txt").unwrap();
        output.write_all(b"Cached content").unwrap();
        output.close().unwrap();

        // Read the file twice to test cache
        let mut input1 = storage.open_input("cached.txt").unwrap();
        let mut buffer1 = Vec::new();
        input1.read_to_end(&mut buffer1).unwrap();

        let mut input2 = storage.open_input("cached.txt").unwrap();
        let mut buffer2 = Vec::new();
        input2.read_to_end(&mut buffer2).unwrap();

        assert_eq!(buffer1, buffer2);
        assert_eq!(buffer1, b"Cached content");

        // Check that cache was used
        let cache = storage.mmap_cache.read().unwrap();
        assert!(cache.contains_key("cached.txt"));
    }

    #[test]
    fn test_mmap_clone_input() {
        let temp_dir = TempDir::new().unwrap();
        let mut config = FileStorageConfig::new(temp_dir.path());
        config.use_mmap = true;
        let storage = FileStorage::new(temp_dir.path(), config).unwrap();

        // Create a file
        let mut output = storage.create_output("clone_test.txt").unwrap();
        output.write_all(b"Clone me!").unwrap();
        output.close().unwrap();

        // Open and clone the input
        let mut input1 = storage.open_input("clone_test.txt").unwrap();
        let input2 = input1.clone_input().unwrap();

        // Read from both
        let mut buffer1 = Vec::new();
        input1.read_to_end(&mut buffer1).unwrap();

        let mut buffer2 = Vec::new();
        let mut input2_mut = input2;
        input2_mut.read_to_end(&mut buffer2).unwrap();

        assert_eq!(buffer1, buffer2);
        assert_eq!(buffer1, b"Clone me!");
    }
    /// #1031: `rename_file` must evict the mmap cache for the destination.
    ///
    /// #1028 switched the `metadata.json` writers to the atomic tmp+rename
    /// path, which removed the eviction `create_output`'s truncate used to
    /// perform. With the old mapping cached and the rewrite keeping the same
    /// byte length and whole-second mtime, `is_mmap_file_unchanged` judges
    /// the cache fresh and every later `open_input` serves pre-rename bytes.
    ///
    /// The mtime is pinned explicitly so the test cannot pass by luck when
    /// the two writes straddle a second boundary.
    #[test]
    fn test_rename_file_evicts_destination_mmap() {
        let temp_dir = TempDir::new().unwrap();
        let mut config = FileStorageConfig::new(temp_dir.path());
        config.use_mmap = true;
        let storage = FileStorage::new(temp_dir.path(), config).unwrap();

        // Write the original content and cache its mapping.
        let mut output = storage.create_output("manifest.json").unwrap();
        output.write_all(b"OLD-CONTENT").unwrap();
        output.close().unwrap();
        let mut buf = Vec::new();
        storage
            .open_input("manifest.json")
            .unwrap()
            .read_to_end(&mut buf)
            .unwrap();
        assert_eq!(buf, b"OLD-CONTENT");

        let path = temp_dir.path().join("manifest.json");
        let cached_mtime = std::fs::metadata(&path).unwrap().modified().unwrap();

        // Rewrite through the atomic tmp+rename path with the SAME length.
        let mut output = storage.create_output("manifest.json.tmp").unwrap();
        output.write_all(b"NEW-CONTENT").unwrap();
        output.close().unwrap();
        storage
            .rename_file("manifest.json.tmp", "manifest.json")
            .unwrap();

        // Pin the mtime to the cached mapping's, exactly reproducing a
        // same-length same-second rewrite.
        let file = File::options().write(true).open(&path).unwrap();
        file.set_times(std::fs::FileTimes::new().set_modified(cached_mtime))
            .unwrap();
        drop(file);

        let mut buf = Vec::new();
        storage
            .open_input("manifest.json")
            .unwrap()
            .read_to_end(&mut buf)
            .unwrap();
        assert_eq!(
            buf, b"NEW-CONTENT",
            "open_input after rename_file must see the renamed content, not the stale mapping"
        );
    }

    /// The listing of a `FileStorage` before Issue #1799, the reference the
    /// listings are compared with: a walk of every directory under `root`
    /// that looks at each entry with `Path::is_dir` and `Path::is_file`.
    fn reference_list_files(root: &Path) -> Vec<String> {
        let mut files = Vec::new();
        let mut queue = vec![root.to_path_buf()];
        while let Some(dir) = queue.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries {
                let Ok(entry) = entry else {
                    continue;
                };
                let path = entry.path();
                if path.is_dir() {
                    queue.push(path);
                } else if path.is_file()
                    && let Ok(rel) = path.strip_prefix(root)
                    && let Some(name) = rel.to_str()
                {
                    files.push(name.replace('\\', "/"));
                }
            }
        }
        files.sort();
        files
    }

    /// Write a file `name` (with `/` between directories) under `root`,
    /// creating its directories.
    fn write_tree_file(root: &Path, name: &str) {
        let path = root.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, b"x").unwrap();
    }

    /// The names of `reference` that start with `prefix`.
    fn filtered(reference: &[String], prefix: &str) -> Vec<String> {
        reference
            .iter()
            .filter(|name| name.starts_with(prefix))
            .cloned()
            .collect()
    }

    /// Issue #1799: a listing with a prefix returns what a walk of every
    /// directory returns filtered by the prefix, for every prefix of every
    /// name and for prefixes that a walk could take for paths (`/`, `.`,
    /// `..`, a doubled `/`), over entries a listing skips (a socket, a
    /// dangling link, a name that is not UTF-8) or follows (links to a file
    /// and to a directory) and a name with `\`, which it turns into `/`.
    #[test]
    fn listing_with_a_prefix_returns_what_a_walk_of_every_directory_returns() {
        let (temp_dir, storage) = create_test_storage();
        let root = temp_dir.path();
        for name in [
            "top.txt", "c", "abc", "a/1", "a/x/2", "a/x/z/3", "a/y/4", "ab/5", "b/6", "b/sub/7",
        ] {
            write_tree_file(root, name);
        }
        std::fs::create_dir(root.join("empty")).unwrap();
        #[cfg(unix)]
        {
            // A name with `\` at the root, listed as `a/x/8`.
            std::fs::write(root.join("a\\x\\8"), b"x").unwrap();
            // A socket: neither a file nor a directory. Its entry stays
            // after the listener is dropped.
            drop(std::os::unix::net::UnixListener::bind(root.join("a/sock")).unwrap());
            std::os::unix::fs::symlink(root.join("top.txt"), root.join("a/link_file")).unwrap();
            std::os::unix::fs::symlink(root.join("a/x"), root.join("a/link_dir")).unwrap();
            std::os::unix::fs::symlink(root.join("nowhere"), root.join("a/dangling")).unwrap();
        }
        // APFS refuses a name that is not UTF-8.
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::ffi::OsStrExt;
            std::fs::write(
                root.join("a").join(std::ffi::OsStr::from_bytes(b"bad\xff")),
                b"x",
            )
            .unwrap();
            let bad_dir = root.join(std::ffi::OsStr::from_bytes(b"bad\xfe"));
            std::fs::create_dir(&bad_dir).unwrap();
            std::fs::write(bad_dir.join("9"), b"x").unwrap();
        }

        let reference = reference_list_files(root);
        assert!(
            reference.contains(&"a/x/z/3".to_string()),
            "precondition: {reference:?}"
        );
        #[cfg(unix)]
        for (name, listed) in [
            ("a/x/8", true),
            ("a/link_file", true),
            ("a/link_dir/z/3", true),
            ("a/sock", false),
            ("a/dangling", false),
        ] {
            assert_eq!(
                reference.contains(&name.to_string()),
                listed,
                "precondition: {name} in {reference:?}"
            );
        }

        assert_eq!(storage.list_files().unwrap(), reference);

        let mut prefixes: BTreeSet<String> = [
            "", "/", "/x", "./a", "a/./x", "a//x", "../a", "a/", "a", "a/x/", "ab", "abc", "b/",
            "c", "c/", "empty", "empty/", "zz",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        for name in &reference {
            for (i, _) in name.char_indices() {
                prefixes.insert(name[..i].to_string());
            }
            prefixes.insert(name.clone());
        }
        let mut mismatches = Vec::new();
        for prefix in &prefixes {
            let listed = storage.list_files_with_prefix(prefix).unwrap();
            let expected = filtered(&reference, prefix);
            if listed != expected {
                mismatches.push((prefix.clone(), listed, expected));
            }
        }
        assert!(
            mismatches.is_empty(),
            "listed and expected differ: {mismatches:#?}"
        );
    }

    /// Issue #1799: a listing with a prefix reads only the root, the
    /// directories on the way to the prefix and the directories under it,
    /// not a sibling directory, however many files it holds, yet returns
    /// what a walk of every directory returns.
    #[test]
    fn listing_with_a_prefix_does_not_read_a_sibling_directory() {
        let (temp_dir, storage) = create_test_storage();
        let root = temp_dir.path();
        for name in ["a/1", "a/x/2", "a/y/3"] {
            write_tree_file(root, name);
        }
        for i in 0..1_000 {
            write_tree_file(root, &format!("b/{i}"));
        }
        write_tree_file(root, "b/sub/0");
        let reference = reference_list_files(root);

        for (prefix, read, not_read) in [
            ("a/", &["", "a", "a/x", "a/y"][..], &["b", "b/sub"][..]),
            ("a", &["", "a", "a/x", "a/y"][..], &["b", "b/sub"][..]),
            ("a/x", &["", "a", "a/x"][..], &["a/y", "b", "b/sub"][..]),
        ] {
            let trace = ListTrace::start();
            let listed = storage.list_files_with_prefix(prefix).unwrap();
            let dirs = trace.dirs();
            drop(trace);

            assert_eq!(listed, filtered(&reference, prefix), "prefix {prefix}");
            for dir in read {
                assert!(
                    dirs.contains(&root.join(dir)),
                    "prefix {prefix}: {dir:?} was not read: {dirs:?}"
                );
            }
            for dir in not_read {
                assert!(
                    !dirs.contains(&root.join(dir)),
                    "prefix {prefix}: {dir:?} was read: {dirs:?}"
                );
            }
        }
    }
}
