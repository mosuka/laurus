//! The vectors of a merged segment, from when they are read from the source
//! segments until the segment is written (Issue #2076).
//!
//! A merge builds a segment from all of its vectors at once. [`RowSpool`]
//! gathers them in a temporary file, which [`SpooledRows`] maps, so that the
//! heap holds a fixed amount per vector, whatever their dimension, and the
//! system can take back the pages of the values when it needs memory.
//!
//! On a storage that does not map its files, the values stay on the heap, as
//! they do for the readers of its segments.

use std::io::Write;

use crc32fast::Hasher;

use crate::error::{LaurusError, Result};
use crate::storage::{LoadingMode, Storage, StorageInput, StorageOutput};
use crate::vector::core::vector::normalize_slice;
use crate::vector::index::row::{Row, check_vector};

/// The heap that a row takes beside its values: its id here, and its [`Row`]
/// while the segment is written.
const ROW_OVERHEAD: usize = size_of::<(u64, u32)>() + size_of::<Row<'_>>();

/// A file of the storage that is deleted when this is dropped.
struct TemporaryFile<'a> {
    storage: &'a dyn Storage,
    name: String,
}

impl Drop for TemporaryFile<'_> {
    fn drop(&mut self) {
        if let Err(e) = self.storage.delete_file(&self.name) {
            log::warn!(
                "the temporary file '{}' of a vector merge stays until the index is opened \
                 again: {e}",
                self.name
            );
        }
    }
}

/// Gathers the vectors of a merged segment.
pub(crate) struct RowSpool<'a> {
    dimension: usize,
    normalize: bool,
    /// Each field that has a vector, once.
    fields: Vec<String>,
    /// The document of each vector, and the index of its field in `fields`.
    ids: Vec<(u64, u32)>,
    /// The vector that is being added.
    row: Vec<f32>,
    values: Unread<'a>,
}

/// The values of a [`RowSpool`].
enum Unread<'a> {
    /// In a file, one vector after another.
    File {
        // Dropped before the file is deleted.
        output: Box<dyn StorageOutput>,
        file: TemporaryFile<'a>,
        /// The bytes of the vector that is being added.
        bytes: Vec<u8>,
        /// The checksum of the vectors added.
        checksum: Hasher,
    },
    Heap(Vec<Vec<f32>>),
}

impl<'a> RowSpool<'a> {
    /// An empty spool.
    ///
    /// # Arguments
    ///
    /// * `storage` - Where to put the file.
    /// * `name` - The name of the file. It is there until this, or the
    ///   [`SpooledRows`] made of it, is dropped.
    /// * `dimension` - The dimension of the vectors.
    /// * `normalize` - Whether to normalize them.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be created.
    pub(crate) fn new(
        storage: &'a dyn Storage,
        name: String,
        dimension: usize,
        normalize: bool,
    ) -> Result<Self> {
        let values = match storage.loading_mode() {
            LoadingMode::Lazy => Unread::File {
                output: storage.create_output(&name)?,
                file: TemporaryFile { storage, name },
                bytes: Vec::new(),
                checksum: Hasher::new(),
            },
            LoadingMode::Eager => Unread::Heap(Vec::new()),
        };
        Ok(Self {
            dimension,
            normalize,
            fields: Vec::new(),
            ids: Vec::new(),
            row: Vec::new(),
            values,
        })
    }

    /// The number of vectors added.
    pub(crate) fn len(&self) -> usize {
        self.ids.len()
    }

    /// The heap that the vectors take until the segment is written, in bytes.
    pub(crate) fn heap_size(&self) -> usize {
        let values = match &self.values {
            Unread::File { .. } => 0,
            Unread::Heap(_) => self.dimension * size_of::<f32>() + size_of::<Vec<f32>>(),
        };
        self.len() * (ROW_OVERHEAD + values)
    }

    /// Add the vector of `field` of the document `doc_id`.
    ///
    /// # Errors
    ///
    /// Returns an error if a segment cannot hold the vector
    /// ([`check_vector`]), or if it cannot be written.
    pub(crate) fn push(&mut self, doc_id: u64, field: &str, values: &[f32]) -> Result<()> {
        check_vector(doc_id, values, self.dimension)?;
        self.row.clear();
        self.row.extend_from_slice(values);
        if self.normalize {
            normalize_slice(&mut self.row);
        }
        match &mut self.values {
            Unread::File {
                output,
                bytes,
                checksum,
                ..
            } => {
                // This process reads them back, so in its own byte order.
                bytes.resize(size_of_val(self.row.as_slice()), 0);
                for (bytes, value) in bytes.as_chunks_mut().0.iter_mut().zip(&self.row) {
                    *bytes = value.to_ne_bytes();
                }
                output.write_all(bytes)?;
                checksum.update(bytes);
            }
            Unread::Heap(vectors) => vectors.push(self.row.clone()),
        }
        // Few fields, nearly always one.
        let index = self.fields.iter().position(|known| known == field);
        let index = index.unwrap_or_else(|| {
            self.fields.push(field.to_string());
            self.fields.len() - 1
        });
        self.ids.push((doc_id, index as u32));
        Ok(())
    }

    /// The vectors, to be read.
    ///
    /// The file is not synced: nothing reads it after a crash. So a failure
    /// of the system to write it to the disk later is not reported, and
    /// [`SpooledRows::verify`] has to look for it.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be written or read.
    pub(crate) fn finish(self) -> Result<SpooledRows<'a>> {
        let (dimension, count) = (self.dimension, self.ids.len());
        let values = match self.values {
            Unread::Heap(vectors) => Values::Heap(vectors),
            Unread::File {
                mut output,
                file,
                checksum,
                ..
            } => {
                let checksum = checksum.finalize();
                // It hands the bytes to the storage. An output that cannot
                // do only that syncs them.
                if output.start_sync()?.is_none() {
                    output.flush_and_sync()?;
                }
                drop(output);
                let mut input = file.storage.open_input(&file.name)?;
                if mapped_values(input.as_ref(), count * dimension).is_some() {
                    Values::Mapped {
                        input,
                        file,
                        checksum,
                    }
                } else {
                    let (values, read) = read_values(input.as_mut(), count, dimension)?;
                    check(&file.name, read, checksum)?;
                    Values::Heap(values)
                }
            }
        };
        Ok(SpooledRows {
            dimension,
            fields: self.fields,
            ids: self.ids,
            values,
        })
    }
}

/// The `count` values that are the whole file `input`, in place, if it is
/// mapped at an address where an `f32` can be.
fn mapped_values(input: &dyn StorageInput, count: usize) -> Option<&[f32]> {
    // SAFETY: Every pattern of 4 bytes is an `f32`, and `align_to` returns
    // only aligned ones in the middle.
    let (_, values, _) = unsafe { input.as_slice()?.align_to::<f32>() };
    // At any other address the middle has fewer than all of them.
    (values.len() == count).then_some(values)
}

/// Read `count` vectors of `dimension` values from `input`, and return them
/// with the checksum of their bytes.
fn read_values(
    input: &mut dyn StorageInput,
    count: usize,
    dimension: usize,
) -> Result<(Vec<Vec<f32>>, u32)> {
    let mut bytes = vec![0; dimension * size_of::<f32>()];
    let mut checksum = Hasher::new();
    let mut vectors = Vec::with_capacity(count);
    for _ in 0..count {
        input.read_exact(&mut bytes)?;
        checksum.update(&bytes);
        let values = bytes.as_chunks().0.iter();
        vectors.push(values.map(|&bytes| f32::from_ne_bytes(bytes)).collect());
    }
    Ok((vectors, checksum.finalize()))
}

/// An error if the vectors `read` from the file `name` are not the ones
/// `written` to it, by their checksums.
fn check(name: &str, read: u32, written: u32) -> Result<()> {
    if read != written {
        return Err(LaurusError::storage(format!(
            "checksum mismatch: the temporary file '{name}' of a vector merge does not hold \
             the vectors written to it"
        )));
    }
    Ok(())
}

/// The vectors of a merged segment that a [`RowSpool`] gathered.
pub(crate) struct SpooledRows<'a> {
    dimension: usize,
    fields: Vec<String>,
    ids: Vec<(u64, u32)>,
    values: Values<'a>,
}

/// The values of [`SpooledRows`].
enum Values<'a> {
    /// In a file that is mapped as a whole ([`mapped_values`]).
    Mapped {
        // Dropped before the file is deleted.
        input: Box<dyn StorageInput>,
        file: TemporaryFile<'a>,
        /// The checksum of the vectors written to it.
        checksum: u32,
    },
    Heap(Vec<Vec<f32>>),
}

impl SpooledRows<'_> {
    /// The vectors, in the order they were added.
    pub(crate) fn rows(&self) -> Vec<Row<'_>> {
        let row = |(&(doc_id, field), values)| Row {
            doc_id,
            field: &self.fields[field as usize],
            values,
        };
        match &self.values {
            Values::Mapped { input, .. } => {
                let count = self.ids.len() * self.dimension;
                let values = mapped_values(input.as_ref(), count).expect("the file is mapped");
                let values = (0..self.ids.len())
                    .map(|i| &values[i * self.dimension..(i + 1) * self.dimension]);
                self.ids.iter().zip(values).map(row).collect()
            }
            Values::Heap(vectors) => {
                let values = vectors.iter().map(Vec::as_slice);
                self.ids.iter().zip(values).map(row).collect()
            }
        }
    }

    /// Check that the vectors read so far were the ones added. To be called
    /// once the segment is written, and before anything relies on it.
    ///
    /// When the system fails to write a page of the file to the disk, it may
    /// drop the page, which then reads as something else, for good.
    ///
    /// # Errors
    ///
    /// Returns an error if the file does not hold the vectors any more.
    pub(crate) fn verify(&self) -> Result<()> {
        let Values::Mapped {
            input,
            file,
            checksum,
        } = &self.values
        else {
            return Ok(());
        };
        let bytes = input.as_slice().expect("the file is mapped");
        check(&file.name, crc32fast::hash(bytes), *checksum)
    }
}

#[cfg(test)]
mod tests {
    use std::io::Read;
    use std::sync::Arc;

    use super::*;
    use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
    use crate::storage::{FileMetadata, LoadingMode};

    /// A storage that says it maps its files. Its inputs show their bytes
    /// from `skip` bytes after an address where an `f32` can be, or not at
    /// all. If it is `damaged`, a file reads as something else than what was
    /// written.
    #[derive(Debug)]
    struct Mapping {
        inner: MemoryStorage,
        skip: Option<usize>,
        damaged: bool,
    }

    impl Storage for Mapping {
        fn loading_mode(&self) -> LoadingMode {
            LoadingMode::Lazy
        }

        fn open_input(&self, name: &str) -> Result<Box<dyn StorageInput>> {
            if self.damaged {
                let mut bytes = Vec::new();
                self.inner.open_input(name)?.read_to_end(&mut bytes)?;
                *bytes.last_mut().unwrap() ^= 1;
                let mut output = self.inner.create_output(name)?;
                output.write_all(&bytes)?;
                output.close()?;
            }
            let mut input = self.inner.open_input(name)?;
            let mut values = vec![0.0_f32; input.size()? as usize / 4 + 2];
            if let Some(skip) = self.skip {
                // SAFETY: Every pattern of 4 bytes is an `f32`.
                let bytes = unsafe { values.align_to_mut::<u8>().1 };
                let len = input.size()? as usize;
                input.read_exact(&mut bytes[skip..skip + len])?;
                input.seek(std::io::SeekFrom::Start(0))?;
            }
            Ok(Box::new(MappingInput {
                len: input.size()? as usize,
                inner: input,
                values: Arc::new(values),
                skip: self.skip,
            }))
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
            self.inner.rename_file(old_name, new_name)
        }

        fn create_temp_output(&self, prefix: &str) -> Result<(String, Box<dyn StorageOutput>)> {
            self.inner.create_temp_output(prefix)
        }

        fn sync(&self) -> Result<()> {
            self.inner.sync()
        }

        fn close(&mut self) -> Result<()> {
            self.inner.close()
        }
    }

    #[derive(Debug)]
    struct MappingInput {
        inner: Box<dyn StorageInput>,
        values: Arc<Vec<f32>>,
        skip: Option<usize>,
        len: usize,
    }

    impl std::io::Read for MappingInput {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.inner.read(buf)
        }
    }

    impl std::io::Seek for MappingInput {
        fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
            self.inner.seek(pos)
        }
    }

    impl StorageInput for MappingInput {
        fn size(&self) -> Result<u64> {
            self.inner.size()
        }

        fn clone_input(&self) -> Result<Box<dyn StorageInput>> {
            self.inner.clone_input()
        }

        fn close(&mut self) -> Result<()> {
            self.inner.close()
        }

        fn as_slice(&self) -> Option<&[u8]> {
            // SAFETY: An `f32` is 4 bytes, each of which is a `u8`.
            let bytes = unsafe { self.values.align_to::<u8>().1 };
            self.skip.map(|skip| &bytes[skip..skip + self.len])
        }
    }

    /// The vectors come back as they were added, from a file that is mapped,
    /// and from one that cannot be read in place, which goes to the heap.
    /// The file is there until the rows are dropped.
    #[test]
    fn rows_come_back_as_they_were_added() {
        for skip in [Some(0), Some(1), Some(3), None] {
            let inner = MemoryStorage::new(MemoryStorageConfig::default());
            let storage = Mapping {
                inner,
                skip,
                damaged: false,
            };
            let mut spool = RowSpool::new(&storage, "rows".to_string(), 3, false).unwrap();
            let added = [
                (7, "b", [1.0, -2.5, f32::MIN_POSITIVE]),
                (3, "a", [0.0, -0.0, f32::MAX]),
                (7, "a", [4.0, 5.0, 6.0]),
            ];
            for (doc_id, field, values) in &added {
                spool.push(*doc_id, field, values).unwrap();
            }
            assert_eq!(spool.len(), 3);

            let spooled = spool.finish().unwrap();
            let mapped = matches!(spooled.values, Values::Mapped { .. });
            assert_eq!(mapped, skip == Some(0), "{skip:?}");
            assert_eq!(storage.file_exists("rows"), mapped, "{skip:?}");
            let rows = spooled.rows();
            let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            for (row, (doc_id, field, values)) in rows.iter().zip(&added) {
                assert_eq!((row.doc_id, row.field), (*doc_id, *field), "{skip:?}");
                assert_eq!(bits(row.values), bits(values), "{skip:?}");
            }
            assert_eq!(rows.len(), 3, "{skip:?}");
            spooled.verify().unwrap();
            drop(spooled);
            assert!(!storage.file_exists("rows"), "{skip:?}");
        }
    }

    /// Without a vector there is nothing to map.
    #[test]
    fn an_empty_spool_has_no_rows() {
        let inner = MemoryStorage::new(MemoryStorageConfig::default());
        let storage = Mapping {
            inner,
            skip: Some(0),
            damaged: false,
        };
        let spool = RowSpool::new(&storage, "rows".to_string(), 3, true).unwrap();
        assert_eq!(spool.heap_size(), 0);
        let spooled = spool.finish().unwrap();
        assert!(spooled.rows().is_empty());
        spooled.verify().unwrap();
        drop(spooled);
        assert!(!storage.file_exists("rows"));
    }

    /// Vectors that are not the ones added are an error, whether they are
    /// read in place or go to the heap.
    #[test]
    fn vectors_that_changed_in_the_file_are_an_error() {
        for skip in [Some(0), None] {
            let inner = MemoryStorage::new(MemoryStorageConfig::default());
            let storage = Mapping {
                inner,
                skip,
                damaged: true,
            };
            let mut spool = RowSpool::new(&storage, "rows".to_string(), 2, false).unwrap();
            spool.push(1, "a", &[1.0, 2.0]).unwrap();
            let result = spool.finish().and_then(|spooled| spooled.verify());
            let error = result.unwrap_err().to_string();
            assert!(error.contains("checksum mismatch"), "{skip:?}: {error}");
            assert!(!storage.file_exists("rows"), "{skip:?}");
        }
    }
}
