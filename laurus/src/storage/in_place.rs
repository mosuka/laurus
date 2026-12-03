//! The whole content of a [`StorageInput`], read in place as [`Bytes`]
//! (Issue #550).
//!
//! A mapped file, a part of a compound container over one, and an
//! in-memory file lend their whole content as one slice
//! ([`StorageInput::as_slice`]). [`content_in_place`] wraps such an input
//! into [`Bytes`] that own it, so that a reader can keep and share the
//! content without copying it, and read it through a pointer and a length,
//! as it reads a heap buffer. Whether to read in place is the caller's
//! choice: a segment's term dictionary does under `Lazy` loading only, when
//! the file is mapped.

use std::io::{Cursor, Read, Seek, SeekFrom};

use bytes::Bytes;

use crate::error::Result;
use crate::storage::StorageInput;

/// The content of an input, as [`content_in_place`] finds it.
pub(crate) enum Content {
    /// The whole content, read in place. The bytes own the input.
    InPlace(Bytes),
    /// The input, which cannot lend its whole content as one slice: a file
    /// read without mmap, for one.
    Input(Box<dyn StorageInput>),
}

/// Take the whole content of `input` in place, when the input lends it as
/// one slice.
///
/// The bytes own `input` and `keep`, and drop them when their last clone is
/// dropped: `input` first, which gives up its share of a mapped file's
/// mapping, then `keep`. `keep` is what must outlive every read of the
/// bytes, such as the lease of the segment the file belongs to, which keeps
/// the file from being deleted while the bytes can read it.
///
/// `input` must be at its start, as [`Storage::open_input`] returns it.
///
/// [`Storage::open_input`]: crate::storage::Storage::open_input
///
/// # Returns
///
/// [`Content::InPlace`] when `input` lends a slice of its whole size,
/// [`Content::Input`] with `input` back otherwise.
///
/// # Errors
///
/// Returns an error if the input's size cannot be read.
pub(crate) fn content_in_place<K: Send + 'static>(
    input: Box<dyn StorageInput>,
    keep: K,
) -> Result<Content> {
    let size = input.size()?;
    if input
        .as_slice()
        .is_some_and(|slice| slice.len() as u64 == size)
    {
        Ok(Content::InPlace(Bytes::from_owner(LentInput {
            input,
            _keep: keep,
        })))
    } else {
        Ok(Content::Input(input))
    }
}

/// The owner of the bytes [`content_in_place`] returns. Its fields drop in
/// their order: the input, then what it keeps.
struct LentInput<K> {
    /// The input whose whole content the bytes are.
    input: Box<dyn StorageInput>,
    /// What must outlive every read of the bytes.
    _keep: K,
}

impl<K> AsRef<[u8]> for LentInput<K> {
    fn as_ref(&self) -> &[u8] {
        // `content_in_place` has checked that the input lends its whole
        // content, and `Bytes::from_owner` asks once, before anything reads
        // the input.
        self.input.as_slice().unwrap_or_default()
    }
}

/// Bytes read as an input, so that a
/// [`StructReader`](crate::storage::structured::StructReader) can parse
/// content taken in place. It lends what is left of the bytes, as an
/// in-memory file does.
///
/// A type of its own rather than an implementation for `Cursor<Bytes>`,
/// which would make `bytes` a part of the crate's public API.
#[derive(Debug)]
pub(crate) struct BytesInput(Cursor<Bytes>);

impl BytesInput {
    /// An input at the start of `bytes`.
    pub(crate) fn new(bytes: Bytes) -> Self {
        Self(Cursor::new(bytes))
    }
}

impl Read for BytesInput {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.0.read(buf)
    }
}

impl Seek for BytesInput {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.0.seek(pos)
    }
}

impl StorageInput for BytesInput {
    fn size(&self) -> Result<u64> {
        Ok(self.0.get_ref().len() as u64)
    }

    fn clone_input(&self) -> Result<Box<dyn StorageInput>> {
        Ok(Box::new(Self::new(self.0.get_ref().clone())))
    }

    fn close(&mut self) -> Result<()> {
        Ok(())
    }

    fn as_slice(&self) -> Option<&[u8]> {
        let bytes = self.0.get_ref();
        let start = usize::try_from(self.0.position()).map_or(bytes.len(), |p| p.min(bytes.len()));
        Some(&bytes[start..])
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Seek, SeekFrom, Write};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;
    use crate::storage::Storage;
    use crate::storage::file::{FileStorage, FileStorageConfig};
    use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

    /// Sets a flag when dropped.
    struct Dropped(Arc<AtomicBool>);

    impl Drop for Dropped {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    fn write(storage: &dyn Storage, name: &str, bytes: &[u8]) {
        let mut output = storage.create_output(name).unwrap();
        output.write_all(bytes).unwrap();
        output.close().unwrap();
    }

    /// A mapped file and an in-memory one lend their whole content, which
    /// the bytes read as the file holds it, and keep what they were given
    /// until their last clone is dropped. A file read without mmap, or an
    /// input past its start, gives the input back.
    #[test]
    fn an_input_that_lends_its_whole_content_is_read_in_place() {
        let content: Vec<u8> = (0..=255u8).cycle().take(10_000).collect();
        let dir = tempfile::TempDir::new().unwrap();
        let file = |use_mmap| -> Arc<dyn Storage> {
            let config = FileStorageConfig {
                use_mmap,
                ..FileStorageConfig::new(dir.path())
            };
            Arc::new(FileStorage::new(dir.path(), config).unwrap())
        };
        let cases: [(&str, Arc<dyn Storage>, bool); 3] = [
            (
                "memory",
                Arc::new(MemoryStorage::new(MemoryStorageConfig::default())),
                true,
            ),
            ("file, mmap", file(true), true),
            ("file, no mmap", file(false), false),
        ];
        for (case, storage, lends) in cases {
            let name = format!("{}.bin", case.replace([',', ' '], "_"));
            write(storage.as_ref(), &name, &content);

            let dropped = Arc::new(AtomicBool::new(false));
            let input = storage.open_input(&name).unwrap();
            match content_in_place(input, Dropped(Arc::clone(&dropped))).unwrap() {
                Content::InPlace(bytes) => {
                    assert!(lends, "{case}: read in place");
                    let part = bytes.slice(100..200);
                    drop(bytes);
                    assert_eq!(&part[..], &content[100..200], "{case}");
                    assert!(!dropped.load(Ordering::SeqCst), "{case}: kept while read");
                    drop(part);
                    assert!(dropped.load(Ordering::SeqCst), "{case}: dropped at last");
                }
                Content::Input(mut input) => {
                    assert!(!lends, "{case}: given back");
                    assert!(dropped.load(Ordering::SeqCst), "{case}: nothing kept");
                    let mut read = Vec::new();
                    input.read_to_end(&mut read).unwrap();
                    assert_eq!(read, content, "{case}: given back at its start");
                }
            }

            let mut moved = storage.open_input(&name).unwrap();
            moved.seek(SeekFrom::Start(1)).unwrap();
            if lends {
                assert!(
                    matches!(content_in_place(moved, ()).unwrap(), Content::Input(_)),
                    "{case}: an input past its start lends less than its size"
                );
            }
        }
    }

    /// Bytes read as an input lend what is left of them, and read like a
    /// file.
    #[test]
    fn bytes_read_as_an_input_lend_what_is_left_of_them() {
        let mut input = BytesInput::new(Bytes::from_static(b"abcdef"));
        assert_eq!(input.size().unwrap(), 6);
        assert_eq!(input.as_slice(), Some(&b"abcdef"[..]));
        let mut two = [0u8; 2];
        input.read_exact(&mut two).unwrap();
        assert_eq!(&two, b"ab");
        assert_eq!(input.as_slice(), Some(&b"cdef"[..]));
        input.seek(SeekFrom::Start(10)).unwrap();
        assert_eq!(input.as_slice(), Some(&b""[..]));
        let clone = input.clone_input().unwrap();
        assert_eq!(
            clone.as_slice(),
            Some(&b"abcdef"[..]),
            "a clone starts over"
        );
    }
}
