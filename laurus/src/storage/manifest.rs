//! Crash-atomic, checksummed persistence for small JSON control files
//! (#1022).
//!
//! Several subsystems keep a small file that decides what the rest of the
//! index means — the vector segment manifest, the document store's manifest,
//! the per-index metadata. Losing one of those to a torn write is not the
//! loss of one file: the index stops opening, or opens describing state that
//! no longer exists.
//!
//! They had each grown their own copy of the same five steps, and the copies
//! had drifted — one omitted the `sync()` that makes the rename durable,
//! another wrote a checksum it never verified on the way back in. This module
//! is the single implementation:
//!
//! 1. serialize to JSON
//! 2. write it to `<name>.tmp` through [`StructWriter`], which accumulates a
//!    CRC-32 of every byte and emits it in a footer on `close`
//! 3. `close`, which fsyncs the payload
//! 4. rename `<name>.tmp` over `<name>` — the atomic step
//! 5. `sync()` the storage, so the *directory entry* is durable too
//!
//! A crash before step 4 leaves the previous file untouched; a crash after it
//! leaves the new one. There is no window in which a reader sees half a file.
//!
//! Step 4 publishes the new file: from then on a reader and the next open
//! read it. When only step 5 fails, the new file is published but its
//! rename is not known to be durable, so a crash may still bring back the
//! previous file. The `*_until_published` forms tell that failure apart from
//! one that published nothing (Issue #1542).
//!
//! # Legacy files
//!
//! Call sites that predate the framing wrote bare JSON in place. The loader
//! detects that by its leading byte and hands it back unverified, so existing
//! indexes keep opening; the next save rewrites them in the framed form.
//!
//! Framed files written before Issue #1214 end in a 4-byte trailer holding
//! the CRC-32 of the payload alone, rather than the footer that now covers
//! the whole file. The payload was the file's last write, so that trailer is
//! still checked against it.

use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::error::{LaurusError, Result};
use crate::storage::Storage;
use crate::storage::structured::{FOOTER_LEN, FOOTER_MAGIC, StructReader, StructWriter};
use crate::util::varint::decode_u64;

/// Suffix used for the staging file a save writes before renaming.
const TMP_SUFFIX: &str = ".tmp";

/// What [`load_checksummed_json`] found on storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ManifestFormat {
    /// The framed form: length-prefixed JSON with a verified CRC-32 footer
    /// (or, written before Issue #1214, a verified trailer over the payload).
    Checksummed,
    /// Bare JSON written before framing existed. Read as-is; nothing verifies
    /// it, and the next save upgrades it.
    Legacy,
}

/// Write `value` as JSON, atomically and with a checksum.
///
/// Safe to call while holding a lock over the state being serialized — the
/// caller should serialize under the lock and then release it, since this
/// performs I/O.
///
/// # Arguments
///
/// * `storage` - Storage to write into.
/// * `name` - Final file name. `<name>.tmp` is used as the staging file and
///   is renamed over it.
/// * `magic` - Optional leading `u32` marker, written before the payload.
///   Pass `Some` where a call site already emits one; the same value must be
///   given to [`load_checksummed_json`].
/// * `value` - The value to serialize.
///
/// # Errors
///
/// Returns [`LaurusError`] if serialization, the sync before the write,
/// either write, the rename, or the sync after it fails. A failure up to the
/// rename leaves the previous file intact. The last sync runs after the
/// rename: when it fails, the new file is already published, and a crash may
/// still bring back the previous one.
/// [`save_checksummed_json_until_published`] tells the two apart.
pub fn save_checksummed_json<T: Serialize>(
    storage: &dyn Storage,
    name: &str,
    magic: Option<u32>,
    value: &T,
) -> Result<()> {
    save_checksummed_json_until_published(storage, name, magic, value)?.map_or(Ok(()), Err)
}

/// [`save_checksummed_json`], telling a save that published nothing apart
/// from one that published the new file but failed to sync it (Issue
/// #1542).
///
/// # Arguments
///
/// The same as [`save_checksummed_json`].
///
/// # Returns
///
/// `None` when the new file is published and the sync succeeded, or the
/// error of the sync that failed after the new file was published, which a
/// crash may then undo (see [`save_checksummed_until_published`]).
///
/// # Errors
///
/// Returns [`LaurusError`] if serialization, the sync before the write,
/// either write, or the rename fails. The previous file is then left intact.
pub fn save_checksummed_json_until_published<T: Serialize>(
    storage: &dyn Storage,
    name: &str,
    magic: Option<u32>,
    value: &T,
) -> Result<Option<LaurusError>> {
    let json = serde_json::to_vec(value)
        .map_err(|e| LaurusError::index(format!("failed to serialize {name}: {e}")))?;
    save_checksummed_until_published(storage, name, magic, &json)
}

/// Write raw `payload` bytes, atomically and with a checksum.
///
/// The byte-level form exists for callers that produce their JSON separately
/// — for instance to serialize it under a lock they must not hold across I/O.
///
/// # Arguments
///
/// * `storage` - Storage to write into.
/// * `name` - Final file name.
/// * `magic` - Optional leading `u32` marker.
/// * `payload` - Bytes to store.
///
/// # Errors
///
/// Returns [`LaurusError`] if the sync before the write, either write, the
/// rename, or the sync after it fails. A failure up to the rename leaves the
/// previous file intact. The last sync runs after the rename: when it fails,
/// the new file is already published, and a crash may still bring back the
/// previous one. [`save_checksummed_until_published`] tells the two apart.
pub fn save_checksummed(
    storage: &dyn Storage,
    name: &str,
    magic: Option<u32>,
    payload: &[u8],
) -> Result<()> {
    save_checksummed_until_published(storage, name, magic, payload)?.map_or(Ok(()), Err)
}

/// [`save_checksummed`], telling a save that published nothing apart from
/// one that published the new file but failed to sync it (Issue #1542).
///
/// The storage is synced first, so the files created before the save, which
/// the new file may name (a manifest's segments), are durable before the
/// new file is (Issue #1696), as Lucene's `SegmentInfos.prepareCommit` and
/// Tantivy's `save_metas` sync the directory before they write the commit
/// point. The rename publishes the new file: from then on a reader and the
/// next open read it. The sync that follows makes the rename durable. When
/// that sync fails, the new file stays published, but a crash may bring back
/// the previous one, so a caller must keep whatever the previous file needs
/// until a later sync succeeds or the next open settles it. The next open
/// deletes those files only after a sync of the storage succeeds
/// (Issue #1812).
///
/// # Arguments
///
/// The same as [`save_checksummed`].
///
/// # Returns
///
/// `None` when the new file is published and the sync succeeded, or the
/// error of the sync that failed after the new file was published.
///
/// # Errors
///
/// Returns [`LaurusError`] if the sync before the write, either write, or
/// the rename fails. The previous file is then left intact.
pub fn save_checksummed_until_published(
    storage: &dyn Storage,
    name: &str,
    magic: Option<u32>,
    payload: &[u8],
) -> Result<Option<LaurusError>> {
    let tmp_name = staging_file_name(name);

    // Without this, a crash could keep the rename below and lose the name of
    // a file created just before, which the new file names. Over a
    // `FileStorage`, it syncs only the directories that changed since the
    // last sync.
    storage.sync().map_err(|e| {
        LaurusError::storage(format!(
            "syncing the storage before writing {name} failed, so {name} was not written: {e}"
        ))
    })?;

    // The writer accumulates the CRC-32 of every byte; `close` writes it in
    // the file's footer and fsyncs.
    let output = storage.create_output(&tmp_name)?;
    let mut writer = StructWriter::new(output);
    if let Some(magic) = magic {
        writer.write_u32(magic)?;
    }
    writer.write_bytes(payload)?;
    writer.close()?;

    storage.rename_file(&tmp_name, name)?;
    // The rename itself is only durable once the directory entry is. Without
    // this a crash can lose the rename and leave the *previous* file — safe,
    // but not what the caller was told happened.
    Ok(storage.sync().err().map(|e| {
        LaurusError::storage(format!(
            "{name} is published, but syncing the storage after its rename failed, so a \
             crash may bring back the previous {name}: {e}"
        ))
    }))
}

/// Delete `files`, which a store found on opening that its manifest does not
/// name, once a sync of `storage` succeeds (Issue #1812).
///
/// A manifest that a store opens may not be durable yet: when the sync
/// after its rename failed ([`save_checksummed_until_published`]), the store
/// kept the files of the segments it replaced, which the previous manifest
/// names, and a crash may still bring that one back. The sync makes the
/// manifest durable before they are deleted. The first sync of a
/// [`FileStorage`](crate::storage::file::FileStorage) walks every directory
/// under its root that it can list (Issue #1920), and the store has just
/// listed its own, so it also covers a rename that a previous process did
/// not sync.
///
/// With nothing to delete, nothing is synced, so an open with nothing to
/// sweep costs what it did. When the sync fails, nothing is deleted and a
/// warning names `store`: the files stay for the next open. Each file
/// deleted is logged at debug, and so is one that cannot be deleted, which
/// stays for the next open too.
///
/// # Arguments
///
/// * `storage` - The storage the files are in, which the store's manifest
///   is in too.
/// * `files` - The names of the files to delete.
/// * `store` - The store, for the logs (e.g. `"lexical store"`).
pub(crate) fn delete_after_sync(storage: &dyn Storage, files: &[&str], store: &str) {
    if files.is_empty() {
        return;
    }
    if let Err(e) = storage.sync() {
        log::warn!(
            "the {store} found {} files that its manifest does not name, but syncing the \
             storage before deleting them failed, so they stay until the next open: {e}",
            files.len()
        );
        return;
    }
    for name in files {
        match storage.delete_file(name) {
            Ok(()) => log::debug!("the {store} deleted {name}, which its manifest does not name"),
            Err(e) => log::debug!("the {store} leaves {name}: {e}"),
        }
    }
}

/// Read a JSON value written by [`save_checksummed_json`].
///
/// Returns `Ok(None)` when the file does not exist or is empty, which callers
/// treat as "nothing persisted yet".
///
/// # Arguments
///
/// * `storage` - Storage to read from.
/// * `name` - File name.
/// * `magic` - The marker given at save time, if any. When present it is
///   consumed before the payload; a file lacking it is treated as legacy.
///
/// # Errors
///
/// Returns [`LaurusError`] if the file cannot be read, if the checksum does
/// not match, or if the payload does not deserialize. A checksum mismatch is
/// an error rather than a silent fallback: the whole point of the trailer is
/// that corruption is refused, not read as though it were valid.
pub fn load_checksummed_json<T: DeserializeOwned>(
    storage: &dyn Storage,
    name: &str,
    magic: Option<u32>,
) -> Result<Option<(T, ManifestFormat)>> {
    let Some((payload, format)) = load_checksummed(storage, name, magic)? else {
        return Ok(None);
    };
    let value = serde_json::from_slice(&payload)
        .map_err(|e| LaurusError::index(format!("failed to deserialize {name}: {e}")))?;
    Ok(Some((value, format)))
}

/// Read raw bytes written by [`save_checksummed`].
///
/// # Arguments
///
/// * `storage` - Storage to read from.
/// * `name` - File name.
/// * `magic` - The marker given at save time, if any.
///
/// # Returns
///
/// The payload and which on-disk form it was in, or `None` when the file is
/// absent or empty. Whether it is absent comes from
/// [`Storage::try_file_exists`]: a file that is there and cannot be opened,
/// or whose existence the storage cannot check, is an error (Issue #1914).
/// Reading those as the file's absence let the caller act as if nothing
/// had been saved, as a commit counter starting again from 0 did.
///
/// # Errors
///
/// Returns [`LaurusError`] if the storage cannot tell whether the file
/// exists, or the file cannot be opened or read, or its checksum does not
/// match.
pub fn load_checksummed(
    storage: &dyn Storage,
    name: &str,
    magic: Option<u32>,
) -> Result<Option<(Vec<u8>, ManifestFormat)>> {
    if !storage.try_file_exists(name)? {
        return Ok(None);
    }
    let input = storage.open_input(name)?;
    read_checksummed(storage, name, magic, input)
}

/// [`load_checksummed`], for a file the caller saw in a listing of the
/// storage (Issues #1798, #1816): the file is opened without asking first
/// whether it exists, and an error opening it is returned.
///
/// For a caller that decides from the same listing what else is there,
/// such as an open whose sweep deletes the files the manifest does not
/// name. The listing reports what it cannot read (Issue #1914), so the
/// manifest it lists is the one the open reads.
///
/// # Arguments
///
/// The same as [`load_checksummed`].
///
/// # Returns
///
/// The payload and which on-disk form it was in, or `None` when the file is
/// empty.
///
/// # Errors
///
/// Returns [`LaurusError`] if the file cannot be opened or read, or if its
/// checksum does not match.
pub fn load_listed_checksummed(
    storage: &dyn Storage,
    name: &str,
    magic: Option<u32>,
) -> Result<Option<(Vec<u8>, ManifestFormat)>> {
    let input = storage.open_input(name)?;
    read_checksummed(storage, name, magic, input)
}

/// [`load_checksummed_json`], for a file the caller saw in a listing of the
/// storage (Issue #1798): the file is opened without asking first whether
/// it exists, and an error opening it is returned. See
/// [`load_listed_checksummed`].
///
/// # Arguments
///
/// The same as [`load_checksummed_json`].
///
/// # Returns
///
/// The value and the form it was in, or `None` when the file is empty.
///
/// # Errors
///
/// Returns [`LaurusError`] if the file cannot be opened or read, if its
/// checksum does not match, or if the payload does not deserialize.
pub fn load_listed_checksummed_json<T: DeserializeOwned>(
    storage: &dyn Storage,
    name: &str,
    magic: Option<u32>,
) -> Result<Option<(T, ManifestFormat)>> {
    let Some((payload, format)) = load_listed_checksummed(storage, name, magic)? else {
        return Ok(None);
    };
    let value = serde_json::from_slice(&payload)
        .map_err(|e| LaurusError::index(format!("failed to deserialize {name}: {e}")))?;
    Ok(Some((value, format)))
}

/// The name of the staging file a save of `name` writes before it renames
/// it over `name`, which a crash can leave behind.
pub fn staging_file_name(name: &str) -> String {
    format!("{name}{TMP_SUFFIX}")
}

/// Read the payload of `name` from `input`, already opened on it: the
/// payload and the form it was in, or `None` when the file is empty.
fn read_checksummed(
    storage: &dyn Storage,
    name: &str,
    magic: Option<u32>,
    mut input: Box<dyn crate::storage::StorageInput>,
) -> Result<Option<(Vec<u8>, ManifestFormat)>> {
    use std::io::Read;

    let mut content = Vec::new();
    input.read_to_end(&mut content)?;
    if content.is_empty() {
        return Ok(None);
    }

    if is_legacy_json(&content, magic) {
        return Ok(Some((content, ManifestFormat::Legacy)));
    }

    let input = storage.open_input(name)?;
    let mut reader = StructReader::new(input)?;
    if let Some(expected) = magic {
        let found = reader.read_u32()?;
        if found != expected {
            return Err(LaurusError::index(format!(
                "{name} has magic 0x{found:08X}, expected 0x{expected:08X}"
            )));
        }
    }
    let payload = reader.read_bytes()?;
    // The payload is the file's last write, so a legacy trailer — its CRC —
    // is still checked in full.
    if !reader.verify_checksum()?.vouches_for(&payload) {
        return Err(LaurusError::index(format!(
            "{name} checksum mismatch — the file is corrupted"
        )));
    }

    Ok(Some((payload, ManifestFormat::Checksummed)))
}

/// Whether `content` is bare JSON from before this framing existed.
///
/// With a magic marker the test is exact — framed files start with it, and a
/// file that starts with something else is legacy only if it actually looks
/// like JSON. Anything else is treated as framed so the magic check reports
/// the mismatch instead of a confusing deserialize error.
///
/// Without a marker the test is structural: a framed file is exactly
/// `varint(len) || payload || trailer`, so its length is determined by its
/// own header. Checking that is far sturdier than looking at the first byte,
/// which collides whenever a payload happens to be 91 or 123 bytes long — the
/// varint for those encodes as `[` and `{`.
///
/// # Arguments
///
/// * `content` - The file's bytes.
/// * `magic` - The marker expected for framed files, if any.
///
/// # Returns
///
/// `true` when the bytes should be parsed as bare JSON.
fn is_legacy_json(content: &[u8], magic: Option<u32>) -> bool {
    if let Some(expected) = magic {
        if content.len() >= 4 {
            let found = u32::from_le_bytes([content[0], content[1], content[2], content[3]]);
            if found == expected {
                return false;
            }
        }
        return looks_like_json(content);
    }

    !framing_is_consistent(content)
}

/// Whether `content`'s length matches what its own varint header claims.
///
/// The trailer is a footer (8 bytes, ending in [`FOOTER_MAGIC`]) or, for a
/// file written before Issue #1214, a 4-byte CRC. A footer is accepted only
/// with its magic in place: JSON never ends in the magic's last byte (`C`),
/// so a bare JSON file whose leading byte happens to read as a varint that
/// leaves exactly 8 bytes over is still recognised as legacy.
///
/// # Arguments
///
/// * `content` - The file's bytes.
///
/// # Returns
///
/// `true` when the bytes are shaped like `varint(len) || payload || trailer`.
fn framing_is_consistent(content: &[u8]) -> bool {
    let Ok((payload_len, header_len)) = decode_u64(content) else {
        return false;
    };
    let Some(framed_len) = usize::try_from(payload_len)
        .ok()
        .and_then(|n| n.checked_add(header_len))
    else {
        return false;
    };
    let ends_in_footer = content.ends_with(&FOOTER_MAGIC.to_le_bytes());
    let trailer_len = if ends_in_footer {
        FOOTER_LEN as usize
    } else {
        4
    };
    framed_len
        .checked_add(trailer_len)
        .is_some_and(|total| total == content.len())
}

/// Whether `content` starts like a JSON object or array.
///
/// # Arguments
///
/// * `content` - The file's bytes.
///
/// # Returns
///
/// `true` for bytes whose first non-whitespace character is `{` or `[`.
fn looks_like_json(content: &[u8]) -> bool {
    let first = content
        .iter()
        .copied()
        .find(|b| !b.is_ascii_whitespace())
        .unwrap_or(0);
    first == b'{' || first == b'['
}

/// Storages for the tests of saves and loads: one that fails the sync after
/// a save's rename, for a save that published but could not sync (Issue
/// #1542), one that records the files created and can act before each
/// creation (Issue #1810), and one that fails opening or deleting the files
/// it is given (Issue #1816).
#[cfg(test)]
pub(crate) mod test_support {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use crate::error::{LaurusError, Result};
    use crate::storage::{
        FileMetadata, LoadingMode, LockManager, Storage, StorageInput, StorageOutput,
    };

    /// A [`Storage`] over `inner` that, while armed, fails the `sync` that
    /// follows a rename onto a file whose name ends with `target`, or, with
    /// `fail_rename` set, that rename itself.
    #[derive(Debug)]
    pub(crate) struct FailSyncAfterRename {
        inner: Arc<dyn Storage>,
        target: &'static str,
        /// Whether failures are injected.
        pub(crate) armed: AtomicBool,
        /// Fail the rename onto `target` instead of the sync after it.
        pub(crate) fail_rename: AtomicBool,
        /// How many failures were injected.
        pub(crate) failures: AtomicUsize,
        renamed: AtomicBool,
    }

    impl FailSyncAfterRename {
        pub(crate) fn new(inner: Arc<dyn Storage>, target: &'static str) -> Self {
            Self {
                inner,
                target,
                armed: AtomicBool::new(false),
                fail_rename: AtomicBool::new(false),
                failures: AtomicUsize::new(0),
                renamed: AtomicBool::new(false),
            }
        }
    }

    impl Storage for FailSyncAfterRename {
        fn loading_mode(&self) -> LoadingMode {
            self.inner.loading_mode()
        }
        fn open_input(&self, name: &str) -> Result<Box<dyn StorageInput>> {
            self.inner.open_input(name)
        }
        fn create_output(&self, name: &str) -> Result<Box<dyn StorageOutput>> {
            self.inner.create_output(name)
        }
        fn create_output_append(&self, name: &str) -> Result<Box<dyn StorageOutput>> {
            self.inner.create_output_append(name)
        }
        fn file_exists(&self, name: &str) -> bool {
            self.inner.file_exists(name)
        }
        fn delete_file(&self, name: &str) -> Result<()> {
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
            if self.armed.load(Ordering::SeqCst) && new_name.ends_with(self.target) {
                if self.fail_rename.load(Ordering::SeqCst) {
                    self.failures.fetch_add(1, Ordering::SeqCst);
                    return Err(LaurusError::storage(format!(
                        "injected failure renaming {old_name}"
                    )));
                }
                self.inner.rename_file(old_name, new_name)?;
                self.renamed.store(true, Ordering::SeqCst);
                return Ok(());
            }
            self.inner.rename_file(old_name, new_name)
        }
        fn create_temp_output(&self, prefix: &str) -> Result<(String, Box<dyn StorageOutput>)> {
            self.inner.create_temp_output(prefix)
        }
        fn sync(&self) -> Result<()> {
            if self.renamed.swap(false, Ordering::SeqCst) {
                self.failures.fetch_add(1, Ordering::SeqCst);
                return Err(LaurusError::storage("injected sync failure"));
            }
            self.inner.sync()
        }
        fn close(&mut self) -> Result<()> {
            Ok(())
        }
        fn lock_manager(&self) -> Option<Arc<dyn LockManager>> {
            self.inner.lock_manager()
        }
    }

    /// What [`CreateHook`] calls with a file's name before it creates it.
    pub(crate) type BeforeCreate = Arc<dyn Fn(&str) -> Result<()> + Send + Sync>;

    /// A [`Storage`] over `inner` that records the name of every file it
    /// creates through `create_output`, in order, and first calls the hook,
    /// if one is set, with the name. A failing hook fails the creation, and
    /// the name is not recorded.
    ///
    /// The hook is called without a lock held, so it may call back into the
    /// code under test.
    pub(crate) struct CreateHook {
        inner: Arc<dyn Storage>,
        created: parking_lot::Mutex<Vec<String>>,
        hook: parking_lot::Mutex<Option<BeforeCreate>>,
    }

    impl CreateHook {
        pub(crate) fn new(inner: Arc<dyn Storage>) -> Self {
            Self {
                inner,
                created: parking_lot::Mutex::new(Vec::new()),
                hook: parking_lot::Mutex::new(None),
            }
        }

        /// Call `hook` before each creation, until [`Self::clear_hook`].
        pub(crate) fn set_hook(&self, hook: impl Fn(&str) -> Result<()> + Send + Sync + 'static) {
            *self.hook.lock() = Some(Arc::new(hook));
        }

        pub(crate) fn clear_hook(&self) {
            *self.hook.lock() = None;
        }

        /// The names created since the last call, in order.
        pub(crate) fn take_created(&self) -> Vec<String> {
            std::mem::take(&mut *self.created.lock())
        }
    }

    impl std::fmt::Debug for CreateHook {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("CreateHook")
                .field("inner", &self.inner)
                .field("created", &self.created)
                .field("hook", &self.hook.lock().is_some())
                .finish()
        }
    }

    impl Storage for CreateHook {
        fn loading_mode(&self) -> LoadingMode {
            self.inner.loading_mode()
        }
        fn open_input(&self, name: &str) -> Result<Box<dyn StorageInput>> {
            self.inner.open_input(name)
        }
        fn create_output(&self, name: &str) -> Result<Box<dyn StorageOutput>> {
            let hook = self.hook.lock().clone();
            if let Some(hook) = hook {
                hook(name)?;
            }
            self.created.lock().push(name.to_string());
            self.inner.create_output(name)
        }
        fn create_output_append(&self, name: &str) -> Result<Box<dyn StorageOutput>> {
            self.inner.create_output_append(name)
        }
        fn file_exists(&self, name: &str) -> bool {
            self.inner.file_exists(name)
        }
        fn delete_file(&self, name: &str) -> Result<()> {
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
            self.inner.rename_file(old_name, new_name)
        }
        fn create_temp_output(&self, prefix: &str) -> Result<(String, Box<dyn StorageOutput>)> {
            self.inner.create_temp_output(prefix)
        }
        fn sync(&self) -> Result<()> {
            self.inner.sync()
        }
        fn close(&mut self) -> Result<()> {
            Ok(())
        }
        fn lock_manager(&self) -> Option<Arc<dyn LockManager>> {
            self.inner.lock_manager()
        }
    }

    /// A [`Storage`] over `inner` that, while armed, fails `open_input` of
    /// every file whose name contains `open`, and `delete_file` of every
    /// file whose name contains `delete`, and counts those failures (Issue
    /// #1816).
    #[derive(Debug)]
    pub(crate) struct FailOn {
        inner: Arc<dyn Storage>,
        open: Option<&'static str>,
        delete: Option<&'static str>,
        /// Whether failures are injected.
        pub(crate) armed: AtomicBool,
        /// How many failures were injected.
        pub(crate) failures: AtomicUsize,
    }

    impl FailOn {
        /// Fail `open_input` of the files whose name contains `target`.
        pub(crate) fn open(inner: Arc<dyn Storage>, target: &'static str) -> Self {
            Self::new(inner, Some(target), None)
        }

        /// Fail `delete_file` of the files whose name contains `target`.
        pub(crate) fn delete(inner: Arc<dyn Storage>, target: &'static str) -> Self {
            Self::new(inner, None, Some(target))
        }

        fn new(
            inner: Arc<dyn Storage>,
            open: Option<&'static str>,
            delete: Option<&'static str>,
        ) -> Self {
            Self {
                inner,
                open,
                delete,
                armed: AtomicBool::new(true),
                failures: AtomicUsize::new(0),
            }
        }

        fn fails(&self, target: Option<&str>, name: &str) -> bool {
            let fails = self.armed.load(Ordering::SeqCst)
                && target.is_some_and(|target| name.contains(target));
            if fails {
                self.failures.fetch_add(1, Ordering::SeqCst);
            }
            fails
        }
    }

    impl Storage for FailOn {
        fn loading_mode(&self) -> LoadingMode {
            self.inner.loading_mode()
        }
        fn open_input(&self, name: &str) -> Result<Box<dyn StorageInput>> {
            if self.fails(self.open, name) {
                return Err(LaurusError::storage(format!(
                    "injected failure opening {name}"
                )));
            }
            self.inner.open_input(name)
        }
        fn create_output(&self, name: &str) -> Result<Box<dyn StorageOutput>> {
            self.inner.create_output(name)
        }
        fn create_output_append(&self, name: &str) -> Result<Box<dyn StorageOutput>> {
            self.inner.create_output_append(name)
        }
        fn file_exists(&self, name: &str) -> bool {
            self.inner.file_exists(name)
        }
        fn delete_file(&self, name: &str) -> Result<()> {
            if self.fails(self.delete, name) {
                return Err(LaurusError::storage(format!(
                    "injected failure deleting {name}"
                )));
            }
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
            self.inner.rename_file(old_name, new_name)
        }
        fn create_temp_output(&self, prefix: &str) -> Result<(String, Box<dyn StorageOutput>)> {
            self.inner.create_temp_output(prefix)
        }
        fn sync(&self) -> Result<()> {
            self.inner.sync()
        }
        fn close(&mut self) -> Result<()> {
            Ok(())
        }
        fn lock_manager(&self) -> Option<Arc<dyn LockManager>> {
            self.inner.lock_manager()
        }
    }

    /// A [`Storage`] over `inner` that counts its listings and its file
    /// deletions (Issue #1848). `list_files_with_prefix` keeps the trait's
    /// default, which lists through `list_files`, so it is counted too.
    #[derive(Debug)]
    pub(crate) struct CountIo {
        inner: Arc<dyn Storage>,
        /// How many listings were made.
        pub(crate) listings: AtomicUsize,
        /// How many files were deleted, or asked to be.
        pub(crate) deletions: AtomicUsize,
    }

    impl CountIo {
        /// Count the listings and deletions made through it on `inner`.
        pub(crate) fn new(inner: Arc<dyn Storage>) -> Self {
            Self {
                inner,
                listings: AtomicUsize::new(0),
                deletions: AtomicUsize::new(0),
            }
        }

        /// The listings and the deletions counted so far.
        pub(crate) fn counts(&self) -> (usize, usize) {
            (
                self.listings.load(Ordering::SeqCst),
                self.deletions.load(Ordering::SeqCst),
            )
        }
    }

    impl Storage for CountIo {
        fn loading_mode(&self) -> LoadingMode {
            self.inner.loading_mode()
        }
        fn open_input(&self, name: &str) -> Result<Box<dyn StorageInput>> {
            self.inner.open_input(name)
        }
        fn create_output(&self, name: &str) -> Result<Box<dyn StorageOutput>> {
            self.inner.create_output(name)
        }
        fn create_output_append(&self, name: &str) -> Result<Box<dyn StorageOutput>> {
            self.inner.create_output_append(name)
        }
        fn file_exists(&self, name: &str) -> bool {
            self.inner.file_exists(name)
        }
        fn delete_file(&self, name: &str) -> Result<()> {
            self.deletions.fetch_add(1, Ordering::SeqCst);
            self.inner.delete_file(name)
        }
        fn list_files(&self) -> Result<Vec<String>> {
            self.listings.fetch_add(1, Ordering::SeqCst);
            self.inner.list_files()
        }
        fn file_size(&self, name: &str) -> Result<u64> {
            self.inner.file_size(name)
        }
        fn metadata(&self, name: &str) -> Result<FileMetadata> {
            self.inner.metadata(name)
        }
        fn rename_file(&self, old_name: &str, new_name: &str) -> Result<()> {
            self.inner.rename_file(old_name, new_name)
        }
        fn create_temp_output(&self, prefix: &str) -> Result<(String, Box<dyn StorageOutput>)> {
            self.inner.create_temp_output(prefix)
        }
        fn sync(&self) -> Result<()> {
            self.inner.sync()
        }
        fn close(&mut self) -> Result<()> {
            Ok(())
        }
        fn lock_manager(&self) -> Option<Arc<dyn LockManager>> {
            self.inner.lock_manager()
        }
    }

    /// The bytes of `name` on `storage`.
    pub(crate) fn read_file(storage: &dyn Storage, name: &str) -> Vec<u8> {
        let mut input = storage.open_input(name).unwrap();
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut input, &mut bytes).unwrap();
        bytes
    }

    /// Replace `name` on `storage` with `bytes`, as a crash that loses a
    /// rename brings the previous file back.
    pub(crate) fn write_file(storage: &dyn Storage, name: &str, bytes: &[u8]) {
        let mut output = storage.create_output(name).unwrap();
        std::io::Write::write_all(&mut output, bytes).unwrap();
        output.close().unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
    use serde::Deserialize;
    use std::sync::Arc;

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    struct Sample {
        name: String,
        count: u64,
    }

    fn sample() -> Sample {
        Sample {
            name: "alpha".to_string(),
            count: 42,
        }
    }

    fn storage() -> Arc<MemoryStorage> {
        Arc::new(MemoryStorage::new(MemoryStorageConfig::default()))
    }

    /// A value survives a round trip and is reported as framed.
    #[test]
    fn round_trips_and_reports_the_framed_format() {
        let storage = storage();
        save_checksummed_json(storage.as_ref(), "m.json", None, &sample()).unwrap();

        let (loaded, format): (Sample, _) = load_checksummed_json(storage.as_ref(), "m.json", None)
            .unwrap()
            .expect("the file was just written");
        assert_eq!(loaded, sample());
        assert_eq!(format, ManifestFormat::Checksummed);
    }

    /// The magic marker round-trips and a mismatched one is refused rather
    /// than parsed as something else.
    #[test]
    fn magic_is_checked() {
        let storage = storage();
        save_checksummed_json(storage.as_ref(), "m.json", Some(0xABCD_1234), &sample()).unwrap();

        let (loaded, _): (Sample, _) =
            load_checksummed_json(storage.as_ref(), "m.json", Some(0xABCD_1234))
                .unwrap()
                .unwrap();
        assert_eq!(loaded, sample());

        let err = load_checksummed_json::<Sample>(storage.as_ref(), "m.json", Some(0xDEAD_BEEF))
            .unwrap_err();
        assert!(err.to_string().contains("magic"), "unexpected error: {err}");
    }

    /// The staging file must not survive a successful save.
    #[test]
    fn leaves_no_temp_file_behind() {
        let storage = storage();
        save_checksummed_json(storage.as_ref(), "m.json", None, &sample()).unwrap();
        assert!(!storage.file_exists("m.json.tmp"));
        assert!(storage.file_exists("m.json"));
    }

    /// Issue #1914: a file whose existence cannot be checked, here a symlink
    /// to itself, and a file that is there and cannot be opened, here one
    /// with no permissions, are errors, not "nothing persisted"; a missing
    /// one still reads as `None`.
    #[cfg(unix)]
    #[test]
    fn a_file_that_cannot_be_opened_is_an_error() {
        use crate::storage::file::{FileStorage, FileStorageConfig};
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::TempDir::new().unwrap();
        let storage = FileStorage::new(dir.path(), FileStorageConfig::new(dir.path())).unwrap();
        std::os::unix::fs::symlink("m.json", dir.path().join("m.json")).unwrap();
        save_checksummed_json(&storage, "closed.json", None, &sample()).unwrap();
        let closed = dir.path().join("closed.json");
        std::fs::set_permissions(&closed, std::fs::Permissions::from_mode(0o000)).unwrap();

        let err = load_checksummed_json::<Sample>(&storage, "m.json", None).unwrap_err();
        assert!(err.to_string().contains("m.json"), "{err}");
        // Root opens it anyway, so the case cannot be made there.
        if std::fs::File::open(&closed).is_err() {
            assert!(load_checksummed_json::<Sample>(&storage, "closed.json", None).is_err());
        }
        std::fs::set_permissions(&closed, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert!(
            load_checksummed_json::<Sample>(&storage, "missing.json", None)
                .unwrap()
                .is_none()
        );
    }

    /// Absent and empty files both read back as "nothing persisted".
    #[test]
    fn absent_and_empty_read_as_none() {
        let storage = storage();
        assert!(
            load_checksummed_json::<Sample>(storage.as_ref(), "missing.json", None)
                .unwrap()
                .is_none()
        );

        storage
            .create_output("empty.json")
            .unwrap()
            .close()
            .unwrap();
        assert!(
            load_checksummed_json::<Sample>(storage.as_ref(), "empty.json", None)
                .unwrap()
                .is_none()
        );
    }

    /// Bare JSON from before the framing existed still loads, and is reported
    /// as legacy so callers can upgrade it.
    #[test]
    fn legacy_bare_json_still_loads() {
        use std::io::Write;

        let storage = storage();
        let json = serde_json::to_vec(&sample()).unwrap();
        let mut output = storage.create_output("m.json").unwrap();
        output.write_all(&json).unwrap();
        output.close().unwrap();

        let (loaded, format): (Sample, _) = load_checksummed_json(storage.as_ref(), "m.json", None)
            .unwrap()
            .unwrap();
        assert_eq!(loaded, sample());
        assert_eq!(format, ManifestFormat::Legacy);
    }

    /// A legacy bare array is recognised too — the vector manifest's old form.
    #[test]
    fn legacy_bare_array_still_loads() {
        use std::io::Write;

        let storage = storage();
        let json = serde_json::to_vec(&vec![sample()]).unwrap();
        let mut output = storage.create_output("m.json").unwrap();
        output.write_all(&json).unwrap();
        output.close().unwrap();

        let (loaded, format): (Vec<Sample>, _) =
            load_checksummed_json(storage.as_ref(), "m.json", None)
                .unwrap()
                .unwrap();
        assert_eq!(loaded, vec![sample()]);
        assert_eq!(format, ManifestFormat::Legacy);
    }

    /// Corruption is refused, not read as valid data. This is the property
    /// the trailer exists for, and the document store was writing a checksum
    /// without ever checking it.
    #[test]
    fn corruption_is_refused() {
        use std::io::{Read, Write};

        let storage = storage();
        save_checksummed_json(storage.as_ref(), "m.json", None, &sample()).unwrap();

        let mut bytes = Vec::new();
        storage
            .open_input("m.json")
            .unwrap()
            .read_to_end(&mut bytes)
            .unwrap();
        // Flip a byte inside the payload, leaving the framing intact.
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0xFF;
        let mut output = storage.create_output("m.json").unwrap();
        output.write_all(&bytes).unwrap();
        output.close().unwrap();

        let err = load_checksummed_json::<Sample>(storage.as_ref(), "m.json", None).unwrap_err();
        assert!(
            err.to_string().contains("checksum mismatch"),
            "corruption must be refused, got: {err}"
        );
    }

    /// A framed payload of exactly 123 bytes has a varint header of `0x7B`,
    /// which is `{` — the byte a leading-byte heuristic reads as "legacy
    /// JSON". The same collision exists at 91 bytes for `[`.
    ///
    /// This is why the format test is structural rather than a peek at the
    /// first byte. Both collisions are exercised here because both are real
    /// payload sizes for a small manifest.
    #[test]
    fn framed_payload_is_not_mistaken_for_legacy_json() {
        for payload_len in [91usize, 123] {
            let storage = storage();
            let payload = vec![b'x'; payload_len];
            save_checksummed(storage.as_ref(), "m.json", None, &payload).unwrap();

            let (loaded, format) = load_checksummed(storage.as_ref(), "m.json", None)
                .unwrap()
                .expect("just written");
            assert_eq!(
                format,
                ManifestFormat::Checksummed,
                "a {payload_len}-byte payload must still read as framed"
            );
            assert_eq!(loaded, payload);
        }
    }

    fn put(storage: &MemoryStorage, name: &str, bytes: &[u8]) {
        use std::io::Write;

        let mut output = storage.create_output(name).unwrap();
        output.write_all(bytes).unwrap();
        output.close().unwrap();
    }

    /// A framed file written before Issue #1214 ends in the CRC of its
    /// payload alone. It still loads as checksummed, because that trailer is
    /// still checked against the payload — and a corrupted payload is still
    /// refused.
    #[test]
    fn a_legacy_trailer_is_still_checked_against_the_payload() {
        let storage = storage();
        let json = serde_json::to_vec(&sample()).unwrap();
        for magic in [None, Some(0xABCD_1234u32)] {
            let mut framed = Vec::new();
            if let Some(magic) = magic {
                framed.extend_from_slice(&magic.to_le_bytes());
            }
            framed.extend(crate::util::varint::encode_u64(json.len() as u64));
            framed.extend_from_slice(&json);
            framed.extend_from_slice(&crc32fast::hash(&json).to_le_bytes());

            put(&storage, "m.json", &framed);
            let (loaded, format): (Sample, _) =
                load_checksummed_json(storage.as_ref(), "m.json", magic)
                    .unwrap()
                    .unwrap();
            assert_eq!(loaded, sample());
            assert_eq!(format, ManifestFormat::Checksummed);

            let mid = framed.len() / 2;
            framed[mid] ^= 0x01;
            put(&storage, "m.json", &framed);
            let err =
                load_checksummed_json::<Sample>(storage.as_ref(), "m.json", magic).unwrap_err();
            assert!(err.to_string().contains("checksum mismatch"), "{err}");
        }
    }

    /// Bare JSON whose leading `[` or `{`, read as a varint, would leave
    /// exactly a footer's 8 bytes over is still legacy: a footer needs its
    /// magic, and JSON never ends in it.
    #[test]
    fn bare_json_of_a_footed_frames_length_is_still_legacy() {
        let storage = storage();
        // `[` is 91 and `{` is 123: header byte + payload + 8.
        for (json, len) in [("[1]", 1 + 91 + 8), ("{\"a\":1}", 1 + 123 + 8)] {
            let bare = format!("{json:<len$}");
            put(&storage, "m.json", bare.as_bytes());

            let (loaded, format) = load_checksummed(storage.as_ref(), "m.json", None)
                .unwrap()
                .unwrap();
            assert_eq!(format, ManifestFormat::Legacy, "{len}-byte {json}");
            assert_eq!(loaded, bare.as_bytes());
        }
    }

    /// Overwriting keeps the newest value and still leaves no staging file.
    #[test]
    fn overwrite_replaces_the_previous_value() {
        let storage = storage();
        save_checksummed_json(storage.as_ref(), "m.json", None, &sample()).unwrap();

        let updated = Sample {
            name: "beta".to_string(),
            count: 7,
        };
        save_checksummed_json(storage.as_ref(), "m.json", None, &updated).unwrap();

        let (loaded, _): (Sample, _) = load_checksummed_json(storage.as_ref(), "m.json", None)
            .unwrap()
            .unwrap();
        assert_eq!(loaded, updated);
        assert!(!storage.file_exists("m.json.tmp"));
    }

    /// Issue #1542: a save whose sync fails after the rename has published
    /// the new file, and `*_until_published` says so instead of reporting
    /// that nothing changed. A failed rename publishes nothing.
    #[test]
    fn until_published_tells_a_failed_sync_from_a_save_that_published_nothing() {
        use super::test_support::FailSyncAfterRename;
        use std::sync::atomic::Ordering;

        let updated = Sample {
            name: "beta".to_string(),
            count: 7,
        };
        let load = |storage: &dyn Storage| -> Sample {
            load_checksummed_json(storage, "m.json", None)
                .unwrap()
                .unwrap()
                .0
        };
        let failing = FailSyncAfterRename::new(storage(), "m.json");
        assert_eq!(
            save_checksummed_json_until_published(&failing, "m.json", None, &sample())
                .unwrap()
                .map(|e| e.to_string()),
            None
        );

        failing.armed.store(true, Ordering::SeqCst);
        let error = save_checksummed_json_until_published(&failing, "m.json", None, &updated)
            .unwrap()
            .expect("the failed sync is reported");
        assert!(
            error.to_string().contains("injected sync failure"),
            "{error}"
        );
        assert_eq!(load(&failing), updated);
        assert!(!failing.file_exists("m.json.tmp"));

        let error = save_checksummed_json(&failing, "m.json", None, &sample()).unwrap_err();
        assert!(error.to_string().contains("is published"), "{error}");
        assert_eq!(load(&failing), sample());

        failing.fail_rename.store(true, Ordering::SeqCst);
        save_checksummed_json_until_published(&failing, "m.json", None, &updated).unwrap_err();
        assert_eq!(load(&failing), sample());
        assert_eq!(failing.failures.load(Ordering::SeqCst), 3);
    }

    /// A storage that logs the creates, renames and syncs asked of it, and
    /// fails the next sync when told to.
    #[derive(Debug)]
    struct CallLog {
        inner: Arc<dyn Storage>,
        calls: std::sync::Mutex<Vec<String>>,
        fail_next_sync: std::sync::atomic::AtomicBool,
    }

    impl CallLog {
        fn new(inner: Arc<dyn Storage>) -> Self {
            Self {
                inner,
                calls: std::sync::Mutex::new(Vec::new()),
                fail_next_sync: std::sync::atomic::AtomicBool::new(false),
            }
        }

        fn take_calls(&self) -> Vec<String> {
            std::mem::take(&mut *self.calls.lock().unwrap())
        }

        fn log(&self, call: String) {
            self.calls.lock().unwrap().push(call);
        }
    }

    impl Storage for CallLog {
        fn loading_mode(&self) -> crate::storage::LoadingMode {
            self.inner.loading_mode()
        }
        fn open_input(&self, name: &str) -> Result<Box<dyn crate::storage::StorageInput>> {
            self.inner.open_input(name)
        }
        fn create_output(&self, name: &str) -> Result<Box<dyn crate::storage::StorageOutput>> {
            self.log(format!("create {name}"));
            self.inner.create_output(name)
        }
        fn create_output_append(
            &self,
            name: &str,
        ) -> Result<Box<dyn crate::storage::StorageOutput>> {
            self.log(format!("append {name}"));
            self.inner.create_output_append(name)
        }
        fn file_exists(&self, name: &str) -> bool {
            self.inner.file_exists(name)
        }
        fn delete_file(&self, name: &str) -> Result<()> {
            self.log(format!("delete {name}"));
            self.inner.delete_file(name)
        }
        fn list_files(&self) -> Result<Vec<String>> {
            self.inner.list_files()
        }
        fn file_size(&self, name: &str) -> Result<u64> {
            self.inner.file_size(name)
        }
        fn metadata(&self, name: &str) -> Result<crate::storage::FileMetadata> {
            self.inner.metadata(name)
        }
        fn rename_file(&self, old_name: &str, new_name: &str) -> Result<()> {
            self.log(format!("rename {old_name} -> {new_name}"));
            self.inner.rename_file(old_name, new_name)
        }
        fn create_temp_output(
            &self,
            prefix: &str,
        ) -> Result<(String, Box<dyn crate::storage::StorageOutput>)> {
            self.log(format!("temp {prefix}"));
            self.inner.create_temp_output(prefix)
        }
        fn sync(&self) -> Result<()> {
            self.log("sync".to_string());
            if self
                .fail_next_sync
                .swap(false, std::sync::atomic::Ordering::SeqCst)
            {
                return Err(LaurusError::storage("injected sync failure"));
            }
            self.inner.sync()
        }
        fn close(&mut self) -> Result<()> {
            Ok(())
        }
    }

    /// Issue #1696: a save syncs the storage before it writes the new file,
    /// so the files created before it, which the new file may name, are
    /// durable first; when that sync fails, the save writes nothing and the
    /// previous file stays.
    #[test]
    fn a_save_syncs_before_it_writes_the_new_file() {
        let log = CallLog::new(storage());
        save_checksummed_json(&log, "m.json", None, &sample()).unwrap();
        assert_eq!(
            log.take_calls(),
            [
                "sync",
                "create m.json.tmp",
                "rename m.json.tmp -> m.json",
                "sync"
            ]
        );

        let updated = Sample {
            name: "beta".to_string(),
            count: 7,
        };
        log.fail_next_sync
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let error =
            save_checksummed_json_until_published(&log, "m.json", None, &updated).unwrap_err();
        assert!(error.to_string().contains("was not written"), "{error}");
        assert_eq!(log.take_calls(), ["sync"]);
        let loaded: Sample = load_checksummed_json(&log, "m.json", None)
            .unwrap()
            .unwrap()
            .0;
        assert_eq!(loaded, sample());
        assert!(!log.file_exists("m.json.tmp"));
    }
}
