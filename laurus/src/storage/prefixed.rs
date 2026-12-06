//! Prefixed storage namespace wrapper.
//!
//! This module provides a storage wrapper that prefixes all file names with a
//! configurable namespace, enabling multiple logical stores to share a single
//! physical storage backend. Each [`PrefixedStorage`] instance transparently
//! maps file names by prepending `<prefix>/` to every operation, so that
//! different subsystems (e.g. separate index segments) can coexist in one
//! underlying [`Storage`] without name collisions.

use std::sync::Arc;

use crate::error::Result;
use crate::storage::{FileMetadata, Storage, StorageInput, StorageOutput};

/// Storage facade that transparently prefixes all file names.
///
/// `PrefixedStorage` wraps any [`Storage`] implementation and maps every
/// file-name argument through a configurable prefix, effectively creating
/// an isolated namespace within the underlying store. This is useful when
/// multiple index segments or subsystems need to share a single storage
/// directory without risk of name collisions.
///
/// Leading and trailing `/` characters are stripped from the prefix during
/// construction, and an empty prefix results in a pass-through (no
/// transformation).
#[derive(Debug)]
pub struct PrefixedStorage {
    /// The namespace prefix prepended to all file names.
    prefix: String,
    /// The underlying storage backend that all operations are delegated to.
    inner: Arc<dyn Storage>,
}

impl PrefixedStorage {
    /// Create a new prefixed storage namespace.
    ///
    /// The prefix is trimmed of leading and trailing `/` characters.
    /// An empty prefix makes this wrapper a transparent pass-through.
    ///
    /// # Arguments
    ///
    /// * `prefix` - The namespace prefix to prepend to all file names.
    /// * `inner` - The underlying [`Storage`] backend to delegate to.
    ///
    /// # Returns
    ///
    /// A new `PrefixedStorage` wrapping the given backend.
    pub fn new(prefix: impl Into<String>, inner: Arc<dyn Storage>) -> Self {
        let prefix = prefix.into();
        let prefix = prefix.trim_matches('/').to_string();
        Self { prefix, inner }
    }

    /// Map a logical file name to its prefixed form in the underlying storage.
    ///
    /// # Arguments
    ///
    /// * `name` - The logical file name within this namespace.
    ///
    /// # Returns
    ///
    /// The prefixed file name as `<prefix>/<name>`, or `name` unchanged when
    /// the prefix is empty.
    fn map_name(&self, name: &str) -> String {
        if self.prefix.is_empty() {
            name.to_string()
        } else if name.is_empty() {
            self.prefix.clone()
        } else {
            format!("{}/{}", self.prefix, name)
        }
    }

    /// Strip the namespace prefix from a fully-qualified file name.
    ///
    /// # Arguments
    ///
    /// * `name` - The fully-qualified file name from the underlying storage.
    ///
    /// # Returns
    ///
    /// The logical file name with the prefix removed, or `None` if the name
    /// does not belong to this namespace.
    fn strip_prefix(&self, name: &str) -> Option<String> {
        if self.prefix.is_empty() {
            return Some(name.to_string());
        }
        if name == self.prefix {
            return Some(String::new());
        }
        let prefix = format!("{}/", self.prefix);
        if name.starts_with(&prefix) {
            Some(name[prefix.len()..].to_string())
        } else {
            None
        }
    }
}

impl Storage for PrefixedStorage {
    fn loading_mode(&self) -> crate::storage::LoadingMode {
        // Delegate (#554): the trait default is `Eager`, which misclassified
        // an mmap-backed FileStorage behind the engine's prefix wrapper —
        // and consumers use this to pick between paging-friendly lazy reads
        // and one-shot buffering.
        self.inner.loading_mode()
    }

    fn open_input(&self, name: &str) -> Result<Box<dyn StorageInput>> {
        self.inner.open_input(&self.map_name(name))
    }

    fn create_output(&self, name: &str) -> Result<Box<dyn StorageOutput>> {
        self.inner.create_output(&self.map_name(name))
    }

    fn create_output_append(&self, name: &str) -> Result<Box<dyn StorageOutput>> {
        self.inner.create_output_append(&self.map_name(name))
    }

    fn file_exists(&self, name: &str) -> bool {
        self.inner.file_exists(&self.map_name(name))
    }

    fn try_file_exists(&self, name: &str) -> Result<bool> {
        self.inner.try_file_exists(&self.map_name(name))
    }

    fn delete_file(&self, name: &str) -> Result<()> {
        self.inner.delete_file(&self.map_name(name))
    }

    /// List the files of this namespace.
    ///
    /// Asks the inner storage only for the names under `<prefix>/` (Issue
    /// #1799): listing every file and filtering them here read every file
    /// of the index on a [`FileStorage`](crate::storage::file::FileStorage),
    /// the other stores' included. The `/` keeps a sibling whose name
    /// starts with the prefix, such as `<prefix>.bak/`, out of the listing
    /// (Issue #1914): the listing reports an entry it cannot read, and one
    /// outside this namespace must not fail it. A file named exactly the
    /// prefix is therefore not listed.
    fn list_files(&self) -> Result<Vec<String>> {
        self.list_files_with_prefix("")
    }

    /// List the files of this namespace whose name starts with `prefix`.
    ///
    /// Passed on to the inner storage under `<prefix>/` (Issues #1799,
    /// #1914), so that a `PrefixedStorage` over another one, such as a
    /// vector field's over the vector store's, reads only its own
    /// directory.
    fn list_files_with_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        let namespace = if self.prefix.is_empty() {
            String::new()
        } else {
            format!("{}/", self.prefix)
        };
        let files = self
            .inner
            .list_files_with_prefix(&format!("{namespace}{prefix}"))?;
        Ok(files
            .into_iter()
            .filter_map(|entry| self.strip_prefix(&entry))
            .filter(|name| name.starts_with(prefix))
            .collect())
    }

    fn file_size(&self, name: &str) -> Result<u64> {
        self.inner.file_size(&self.map_name(name))
    }

    fn metadata(&self, name: &str) -> Result<FileMetadata> {
        self.inner.metadata(&self.map_name(name))
    }

    fn rename_file(&self, old_name: &str, new_name: &str) -> Result<()> {
        self.inner
            .rename_file(&self.map_name(old_name), &self.map_name(new_name))
    }

    fn create_temp_output(&self, prefix: &str) -> Result<(String, Box<dyn StorageOutput>)> {
        let mapped_prefix = self.map_name(prefix);
        let (full_name, handle) = self.inner.create_temp_output(&mapped_prefix)?;
        let relative = if self.prefix.is_empty() {
            full_name.clone()
        } else {
            self.strip_prefix(&full_name).unwrap_or(full_name.clone())
        };
        Ok((relative, handle))
    }

    fn sync(&self) -> Result<()> {
        self.inner.sync()
    }

    fn close(&mut self) -> Result<()> {
        // Namespaced views do not own the underlying storage, so no-op.
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

    #[test]
    fn isolates_file_names() {
        let base: Arc<dyn Storage> = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let prefixed = PrefixedStorage::new("ns", base.clone());

        {
            let mut output = prefixed.create_output("foo.bin").unwrap();
            use std::io::Write;
            output.write_all(b"data").unwrap();
            output.close().unwrap();
        }

        assert!(base.file_exists("ns/foo.bin"));
        assert!(!base.file_exists("foo.bin"));

        let files = prefixed.list_files().unwrap();
        assert_eq!(files, vec!["foo.bin".to_string()]);
    }

    fn write(storage: &dyn Storage, name: &str) {
        use std::io::Write;
        let mut output = storage.create_output(name).unwrap();
        output.write_all(b"data").unwrap();
        output.close().unwrap();
    }

    /// Only the names under `<prefix>/` are listed: neither a file named
    /// exactly the prefix nor a sibling whose name starts with it (Issue
    /// #1914).
    #[test]
    fn lists_only_the_names_under_the_prefix() {
        let base: Arc<dyn Storage> = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        for name in ["ns", "ns/foo", "ns/bar/baz", "ns_v2/foo", "other"] {
            write(base.as_ref(), name);
        }
        let prefixed = PrefixedStorage::new("ns", base);

        assert_eq!(prefixed.list_files().unwrap(), ["bar/baz", "foo"]);
        assert_eq!(
            prefixed.list_files_with_prefix("").unwrap(),
            ["bar/baz", "foo"]
        );
        assert_eq!(prefixed.list_files_with_prefix("b").unwrap(), ["bar/baz"]);
        assert!(prefixed.list_files_with_prefix("ns").unwrap().is_empty());
    }

    /// Issue #1799: over a `FileStorage`, a `PrefixedStorage` lists its own
    /// files as before and does not read a sibling namespace's directory,
    /// and one over another (as a vector field's is over the vector
    /// store's) does not read a sibling of its own directory either.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn over_a_file_storage_reads_only_its_own_directory() {
        use crate::storage::file::{FileStorage, FileStorageConfig, ListTrace};

        let dir = tempfile::TempDir::new().unwrap();
        let root = dir.path();
        let base: Arc<dyn Storage> =
            Arc::new(FileStorage::new(root, FileStorageConfig::new(root)).unwrap());
        for name in ["a/1", "a/x/2", "a/x/z/3", "a/x_v2/4", "a/y/5", "ab/6"] {
            write(base.as_ref(), name);
        }
        for i in 0..100 {
            write(base.as_ref(), &format!("b/{i}"));
        }
        let a = Arc::new(PrefixedStorage::new("a", base));
        let x = PrefixedStorage::new("x", a.clone());

        let trace = ListTrace::start();
        let listed = a.list_files().unwrap();
        let dirs = trace.dirs();
        drop(trace);
        assert_eq!(listed, ["1", "x/2", "x/z/3", "x_v2/4", "y/5"]);
        assert!(dirs.contains(&root.join("a")), "a was not read: {dirs:?}");
        // `ab` starts with `a` but is outside the namespace (Issue #1914).
        for sibling in ["ab", "b"] {
            assert!(
                !dirs.contains(&root.join(sibling)),
                "{sibling} was read: {dirs:?}"
            );
        }

        let trace = ListTrace::start();
        let listed = x.list_files().unwrap();
        let dirs = trace.dirs();
        drop(trace);
        assert_eq!(listed, ["2", "z/3"]);
        assert!(
            dirs.contains(&root.join("a/x")),
            "a/x was not read: {dirs:?}"
        );
        for sibling in ["a/x_v2", "a/y", "ab", "b"] {
            assert!(
                !dirs.contains(&root.join(sibling)),
                "{sibling} was read: {dirs:?}"
            );
        }
    }

    /// Issue #1907: `try_file_exists` answers for the name under the
    /// prefix, and passes on the inner storage's error for a file it cannot
    /// check, here a symlink to itself.
    #[cfg(unix)]
    #[test]
    fn try_file_exists_forwards_the_inner_answer_and_error() {
        use crate::storage::file::{FileStorage, FileStorageConfig};
        use std::io::Write;

        let dir = tempfile::TempDir::new().unwrap();
        let inner: Arc<dyn Storage> =
            Arc::new(FileStorage::new(dir.path(), FileStorageConfig::new(dir.path())).unwrap());
        let storage = PrefixedStorage::new("p", inner);
        let mut output = storage.create_output("here.bin").unwrap();
        output.write_all(b"data").unwrap();
        output.close().unwrap();
        std::os::unix::fs::symlink("loop.bin", dir.path().join("p").join("loop.bin")).unwrap();

        assert!(storage.try_file_exists("here.bin").unwrap());
        assert!(!storage.try_file_exists("missing.bin").unwrap());
        assert!(storage.try_file_exists("loop.bin").is_err());
    }
}
