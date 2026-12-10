//! DocValues implementation for efficient field access during sorting and aggregations.
//!
//! DocValues are column-oriented storage for field values, optimized for:
//! - Sorting search results by field values
//! - Faceting and aggregations
//! - Field-based scoring
//!
//! Unlike stored fields (row-oriented), DocValues store values in a columnar format
//! where accessing all values of a single field is very efficient.
//!
//! ## On-disk layout
//!
//! ```text
//! "DVFF"(4B) | version(2B: 2, 0) | num_fields(u32 LE) | {
//!     name_len(u32 LE) | name | num_values(u64 LE) | data_len(u64 LE) | rkyv payload
//! } x num_fields | crc32(u32 LE) | "LCRC"(4B)
//! ```
//!
//! `write_columns` writes the layout one column at a time, so a writer
//! that builds each column on demand holds only one in memory (Issue
//! #1168).
//!
//! The file ends in the checksum footer the other segment parts end in:
//! the CRC-32 of every byte before it, then the footer magic (Issue
//! #1978). The reader below reads a column by seeking to it, so no read
//! checks the footer. `SegmentReader::check_integrity` verifies it when
//! a merge or a field rebuild opens the segment, which reports a
//! corrupted `.dv` there: those rebuild DocValues from the stored fields,
//! so they would not carry the damage, but would not notice it either. A
//! version 1.x file, written before the footer, is refused with an error
//! that asks for the index to be rebuilt.
//!
//! [`DocValuesReader::load`] (Issue #1047 Phase 2) reads only the header and
//! each field's directory entry (name, offset, length); the rkyv payload
//! itself is skipped over via `seek` and deserialized lazily, on first
//! access, by `DocValuesReader::materialize`. A query that sorts or
//! facets on one field no longer pays to deserialize every other stored
//! field's DocValues column.
//!
//! A geo query's check of documents from DocValues (Issue #1951) reads only
//! their points, so the reader builds a compact column of them from the
//! same payload instead of the `doc_id -> value` map: the points'
//! coordinates and a doc-id index, without a [`FieldValue`] per document
//! (Issue #1954).

use std::collections::{BTreeMap, HashMap};
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::{Arc, RwLock};

use crate::error::{LaurusError, Result};
use crate::lexical::core::field::FieldValue;
use crate::storage::Storage;
use crate::storage::checksum::CrcWriter;
use crate::storage::structured::{ChecksumStatus, FOOTER_MAGIC, verify_file_checksum};
use crate::util::alloc_bounds::{checked_capacity, checked_len, checked_len_u64};
use crate::util::rkyv_buffer::read_aligned;

/// DocValues file extension
const DOC_VALUES_EXTENSION: &str = ".dv";

/// The major version of the layout this build writes and reads: 2 since
/// the file ends in a checksum footer (Issue #1978).
const VERSION_MAJOR: u8 = 2;

/// The minor version of the layout this build writes.
const VERSION_MINOR: u8 = 0;

/// Minimum bytes one field's directory record can occupy on disk: a 4-byte
/// name length + a (possibly empty) name + an 8-byte value count + an
/// 8-byte payload length. Used to bound a header-declared `num_fields`
/// against the file's true size before it drives a `BTreeMap` build-out
/// (Issue #1047).
const MIN_FIELD_RECORD_SIZE: u64 = 4 + 8 + 8;

/// DocValues format for a single field, materialized in memory.
/// Stores a mapping from document ID to field value.
#[derive(Debug, Clone)]
pub struct FieldDocValues {
    /// Field name
    pub field_name: String,
    /// Mapping from doc_id to field value
    values: ahash::AHashMap<u64, FieldValue>,
}

impl FieldDocValues {
    /// Get a value for a document
    pub fn get(&self, doc_id: u64) -> Option<&FieldValue> {
        self.values.get(&doc_id)
    }

    /// Get the number of values
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

/// A geo field's points as a segment's check of documents from DocValues
/// reads them (Issues #1951 and #1954): the coordinates of the points of
/// one dimensionality, `dims` per point in a row-major `Vec<f64>`, and a
/// doc-id index of each document's run of points.
///
/// Built once per segment by [`DocValuesReader::geo_column`] from the
/// field's payload, without the `doc_id -> value` map: 16 bytes per 2-D
/// point and 24 per 3-D one, plus the doc-id index. The index takes 4 bytes
/// per id from the first to the last document with a value of the field,
/// or, when that range spans more than [`DENSE_IDS_PER_DOCUMENT`] times as
/// many ids as those documents, a hash index of 20 to 40 bytes per
/// document with points instead, which looks a document up as fast as the
/// map. Deleted documents keep their points, as the map keeps their
/// values; the caller applies the segment's deletions.
#[derive(Debug)]
pub(crate) struct GeoColumn {
    /// Coordinates per point: 2 (latitude, longitude) or 3 (ECEF x, y, z).
    dims: usize,
    /// The points' coordinates, `dims` per point, in doc-id order and, for
    /// a document, in the order of its value.
    coords: Vec<f64>,
    /// Where each document's points start and end, in points.
    index: GeoIndex,
}

/// The doc-id index of a [`GeoColumn`].
#[derive(Debug)]
enum GeoIndex {
    /// One offset per id from `first`: the points of `first + i` are
    /// `offsets[i]..offsets[i + 1]`, an empty run for an id without points.
    Dense { first: u64, offsets: Vec<u32> },
    /// The documents with points, by id, each with the start and the end of
    /// its run of points. A hash index, as a search of their sorted ids
    /// missed the cache at every step when the lead's documents were far
    /// apart, up to five times as slow per lookup as the `doc_id -> value`
    /// map; and the run in the slot, so that a lookup misses the cache in
    /// the index and the coordinates only.
    Sparse {
        runs: ahash::AHashMap<u64, (u32, u32)>,
    },
}

/// The most ids the dense index spans per document: past it, the sparse
/// index's 20 to 40 bytes per document (a hash slot of 16 bytes and a
/// control byte, for a capacity of 8/7 to 16/7 of the documents) beat the
/// dense index's 4 bytes per id.
const DENSE_IDS_PER_DOCUMENT: u64 = 8;

impl GeoColumn {
    /// The column of the points of `dims` coordinates that `values` hold:
    /// one per `Geo` (2) or `GeoEcef` (3), each element of a `GeoArray` (2)
    /// or a `GeoEcefArray` (3), and none for any other value. `values` are
    /// in strictly increasing doc-id order, as `write_columns` writes them.
    ///
    /// Returns `None` when the points do not fit the `u32` offsets, when
    /// `dims` is neither 2 nor 3, or when the ids are not in strictly
    /// increasing order, which only a corrupt payload that still validates
    /// gives (`.dv` has no checksum): the query then walks its tree.
    fn build(values: &rkyv::Archived<Vec<(u64, FieldValue)>>, dims: usize) -> Option<Self> {
        use crate::data::ArchivedDataValue;

        if dims != 2 && dims != 3 {
            return None;
        }
        let documents = values.len();
        let (first, last) = match (values.first(), values.last()) {
            (Some(first), Some(last)) => (first.0.to_native(), last.0.to_native()),
            _ => (0, 0),
        };
        // The ids the range spans, against `DENSE_IDS_PER_DOCUMENT` times the
        // documents: the dense index's 4 bytes per id against the sparse
        // one's 20 to 40 per document.
        let span = last.saturating_sub(first).saturating_add(1);
        let dense =
            documents > 0 && span <= DENSE_IDS_PER_DOCUMENT.saturating_mul(documents as u64);
        let mut coords: Vec<f64> = Vec::with_capacity(documents * dims);
        let mut offsets: Vec<u32> = if dense {
            Vec::with_capacity(usize::try_from(span).ok()?.checked_add(1)?)
        } else {
            Vec::new()
        };
        let mut runs: ahash::AHashMap<u64, (u32, u32)> = ahash::AHashMap::new();
        let mut previous: Option<u64> = None;
        for entry in values.iter() {
            let id = entry.0.to_native();
            // Increasing ids end at `last`: one past it is out of order too,
            // and must not size the dense index.
            if id > last || previous.is_some_and(|previous| previous >= id) {
                return None;
            }
            previous = Some(id);
            let start = u32::try_from(coords.len() / dims).ok()?;
            if dense {
                // Every id from the last one up to this one starts where the
                // last run ended; `id - first` is within the span, as the ids
                // increase from `first` to `last`.
                let at = usize::try_from(id - first).ok()?;
                offsets.resize(at.checked_add(1)?, start);
            }
            match (&entry.1, dims) {
                (ArchivedDataValue::Geo(point), 2) => {
                    coords.extend_from_slice(&[point.lat.to_native(), point.lon.to_native()])
                }
                (ArchivedDataValue::GeoArray(points), 2) => {
                    for point in points.iter() {
                        coords.extend_from_slice(&[point.lat.to_native(), point.lon.to_native()]);
                    }
                }
                (ArchivedDataValue::GeoEcef(point), 3) => coords.extend_from_slice(&[
                    point.x.to_native(),
                    point.y.to_native(),
                    point.z.to_native(),
                ]),
                (ArchivedDataValue::GeoEcefArray(points), 3) => {
                    for point in points.iter() {
                        coords.extend_from_slice(&[
                            point.x.to_native(),
                            point.y.to_native(),
                            point.z.to_native(),
                        ]);
                    }
                }
                _ => {}
            }
            let end = u32::try_from(coords.len() / dims).ok()?;
            if !dense && end > start {
                runs.insert(id, (start, end));
            }
        }
        coords.shrink_to_fit();
        let index = if dense {
            offsets.push(u32::try_from(coords.len() / dims).ok()?);
            GeoIndex::Dense { first, offsets }
        } else {
            runs.shrink_to_fit();
            GeoIndex::Sparse { runs }
        };
        Some(GeoColumn {
            dims,
            coords,
            index,
        })
    }

    /// The coordinates of `doc_id`'s points, `dims` per point: empty for a
    /// document without points of this column's dimensionality, or not in
    /// the column.
    pub(crate) fn points(&self, doc_id: u64) -> &[f64] {
        let run = match &self.index {
            // `offsets` holds one more entry than the ids it covers.
            GeoIndex::Dense { first, offsets } => doc_id
                .checked_sub(*first)
                .and_then(|at| usize::try_from(at).ok())
                .filter(|&at| at < offsets.len() - 1)
                .map(|at| (offsets[at], offsets[at + 1])),
            GeoIndex::Sparse { runs } => runs.get(&doc_id).copied(),
        };
        match run {
            Some((start, end)) => {
                &self.coords[start as usize * self.dims..end as usize * self.dims]
            }
            None => &[],
        }
    }

    /// The points the column holds, deleted documents' included.
    ///
    /// A check of a document's points from this column finds what a walk of
    /// the segment's BKD tree of the field finds only when the two hold the
    /// same points; this count against the tree's tells (Issue #1951).
    pub(crate) fn point_count(&self) -> u64 {
        (self.coords.len() / self.dims) as u64
    }

    /// The bytes the column keeps on the heap.
    #[cfg(test)]
    pub(crate) fn heap_bytes(&self) -> usize {
        let index = match &self.index {
            GeoIndex::Dense { offsets, .. } => offsets.capacity() * 4,
            // A slot of the id and the run, and its control byte.
            GeoIndex::Sparse { runs } => runs.capacity() * (16 + 1),
        };
        self.coords.capacity() * 8 + index
    }

    /// Whether the doc-id index is the dense one.
    #[cfg(test)]
    pub(crate) fn is_dense(&self) -> bool {
        matches!(self.index, GeoIndex::Dense { .. })
    }
}

/// Write a DocValues payload (the DVFF layout in the module doc) to
/// `output`, one column at a time.
///
/// `columns` must yield `(field_name, values)` with field names strictly
/// ascending and each `values` sorted by strictly ascending doc_id — the
/// canonical order that makes identical content serialize to identical
/// bytes (Issue #1047). Each column is serialized and dropped before the
/// next is pulled from the iterator, so a caller that builds columns lazily
/// holds at most one in memory at a time (Issue #1168). The format is
/// position-independent, so the payload is the same whether `output` is a
/// loose `.dv` file or a compound-container part (#554); `output` is
/// neither flushed nor closed here.
///
/// The payload ends in the checksum footer over every byte written before
/// it (Issue #1978), so `output` must start empty.
///
/// # Errors
///
/// Returns an error, possibly after part of the payload was written, if
/// the columns are out of order, if `columns` yields a different number of
/// columns than its `len()` promised (the header would misdescribe the
/// payload), or if serialization or a write fails.
pub(crate) fn write_columns<'a, I>(output: &mut dyn Write, columns: I) -> Result<()>
where
    I: ExactSizeIterator<Item = (&'a str, Vec<(u64, FieldValue)>)>,
{
    let declared = columns.len();
    let num_fields = u32::try_from(declared).map_err(|_| {
        LaurusError::Index(format!("Too many DocValues columns to write: {declared}"))
    })?;
    let mut output = CrcWriter::new(output);
    output.write_all(b"DVFF")?;
    output.write_all(&[VERSION_MAJOR, VERSION_MINOR])?;
    output.write_all(&num_fields.to_le_bytes())?;

    let mut written = 0usize;
    let mut previous: Option<&str> = None;
    for (field_name, values) in columns {
        if previous.is_some_and(|previous| previous >= field_name) {
            return Err(LaurusError::Index(format!(
                "DocValues columns out of order: {field_name:?} after {previous:?}"
            )));
        }
        if values.windows(2).any(|pair| pair[0].0 >= pair[1].0) {
            return Err(LaurusError::Index(format!(
                "DocValues column {field_name:?} is not sorted by unique doc_id"
            )));
        }

        let name_bytes = field_name.as_bytes();
        output.write_all(&(name_bytes.len() as u32).to_le_bytes())?;
        output.write_all(name_bytes)?;
        output.write_all(&(values.len() as u64).to_le_bytes())?;

        let serialized = rkyv::to_bytes::<rkyv::rancor::Error>(&values)
            .map_err(|e| LaurusError::Index(format!("Failed to serialize DocValues: {e}")))?;
        drop(values);
        output.write_all(&(serialized.len() as u64).to_le_bytes())?;
        output.write_all(&serialized)?;

        previous = Some(field_name);
        written += 1;
    }

    if written != declared {
        return Err(LaurusError::Index(format!(
            "DocValues header declared {declared} columns but {written} were written"
        )));
    }

    let checksum = output.checksum();
    let output = output.into_inner();
    output.write_all(&checksum.to_le_bytes())?;
    output.write_all(&FOOTER_MAGIC.to_le_bytes())?;
    Ok(())
}

/// Read a `.dv` file's magic and version, leaving `input` after them.
///
/// # Arguments
///
/// * `input` - The file, at its start.
/// * `file_name` - The file's name, for the errors.
///
/// # Errors
///
/// Returns [`LaurusError::Index`] if the file does not start with the
/// DocValues magic, or if its major version is not the one this build
/// writes: a 1.x file has no checksum footer, and the error asks for the
/// index to be rebuilt (Issue #1978). Returns an error, too, if reading
/// fails.
fn read_header(input: &mut dyn Read, file_name: &str) -> Result<()> {
    let mut magic = [0u8; 4];
    input.read_exact(&mut magic)?;
    if &magic != b"DVFF" {
        return Err(LaurusError::Index(format!(
            "{file_name}: Invalid DocValues file format"
        )));
    }

    let mut version = [0u8; 2];
    input.read_exact(&mut version)?;
    if version[0] != VERSION_MAJOR {
        return Err(LaurusError::Index(format!(
            "{file_name}: Unsupported DocValues version: {}.{} (expected \
             {VERSION_MAJOR}.{VERSION_MINOR}). Pre-release format changes do not support older \
             revisions; rebuild the index.",
            version[0], version[1]
        )));
    }
    Ok(())
}

/// Verify `segment_name`'s `.dv` file against its checksum footer, in one
/// sequential pass (Issue #1978).
///
/// [`DocValuesReader::load`] reads only the header and the directory, and
/// a column is read later by seeking to it, so no read checks the footer.
/// `SegmentReader::check_integrity` calls this, so that a merge or a field
/// rebuild reports a corrupted `.dv`: they build DocValues again from the
/// stored fields, and would not notice it otherwise.
///
/// # Arguments
///
/// * `storage` - The storage the segment's parts are in.
/// * `segment_name` - The segment's id, which names its `.dv` file.
///
/// # Errors
///
/// Returns [`LaurusError::Index`] naming the file if its header is refused
/// as [`DocValuesReader::load`] refuses it, if it has no footer, or if the
/// footer does not match its bytes. A segment without a `.dv` file passes.
/// Returns an error, too, if reading the file fails.
pub(crate) fn verify_doc_values(storage: &dyn Storage, segment_name: &str) -> Result<()> {
    let file_name = format!("{segment_name}{DOC_VALUES_EXTENSION}");
    if !storage.try_file_exists(&file_name)? {
        return Ok(());
    }
    let mut input = storage.open_input(&file_name)?;
    read_header(&mut input, &file_name)?;
    match verify_file_checksum(input)? {
        ChecksumStatus::Verified => Ok(()),
        ChecksumStatus::Legacy(_) => Err(LaurusError::index(format!(
            "{file_name}: has no checksum footer — the file is corrupted"
        ))),
        ChecksumStatus::Mismatch => Err(LaurusError::index(format!(
            "{file_name}: checksum mismatch — the file is corrupted"
        ))),
    }
}

/// One field's on-disk location within a `.dv` file's directory, resolved
/// once at [`DocValuesReader::load`] time. The payload itself is read
/// lazily, on first access, via [`DocValuesReader::materialize`].
#[derive(Debug, Clone, Copy)]
struct FieldRecord {
    /// Byte offset of the field's rkyv payload from the start of the file.
    offset: u64,
    /// Byte length of the field's rkyv payload.
    len: u64,
}

/// Reader for DocValues.
///
/// [`Self::load`] reads only the file's directory (each field's name and
/// on-disk offset/length); no field's `doc_id -> value` payload is
/// deserialized until [`Self::get_value`] or `Self::materialize` first
/// asks for it, and the result is cached for later calls (Issue #1047
/// Phase 2). [`Self::has_field`] and [`Self::field_names`] never touch the
/// payload at all -- they answer straight from the directory.
///
/// Holds `storage` + `file_name` rather than an open file handle or mmap,
/// mirroring
/// [`BKDReader`](crate::lexical::index::structures::bkd_tree::BKDReader):
/// each access re-opens the file, so nothing here holds a handle across
/// the segment's lifetime that would block the deletion of a replaced
/// segment's files (`delete_files_of_segments`, notably on Windows).
#[derive(Debug)]
pub struct DocValuesReader {
    storage: Arc<dyn Storage>,
    file_name: String,
    /// field_name -> on-disk location, in file order.
    directory: BTreeMap<String, FieldRecord>,
    /// Fields materialized so far.
    cache: RwLock<HashMap<String, Arc<FieldDocValues>>>,
    /// Geo columns built so far, by field name and dimensionality, apart
    /// from the maps (Issue #1954).
    geo_cache: RwLock<HashMap<(String, usize), Arc<GeoColumn>>>,
}

impl DocValuesReader {
    /// Load a `.dv` file's directory from storage.
    ///
    /// Only the header and each field's directory entry are read here;
    /// see `Self::materialize` for the lazy payload read. A missing
    /// `.dv` file is not an error -- it loads as an empty reader (no
    /// segment has ever needed DocValues), so a miss on this field stays
    /// O(1).
    ///
    /// # Errors
    ///
    /// Returns an error when the storage cannot tell whether the `.dv` file
    /// exists (Issue #1907), when it exists but cannot be opened (Issue
    /// #1905: a segment whose DocValues cannot be read is not one without
    /// them), or when its header or directory is invalid.
    pub fn load(storage: Arc<dyn Storage>, segment_name: &str) -> Result<Self> {
        let file_name = format!("{}{}", segment_name, DOC_VALUES_EXTENSION);

        if !storage.try_file_exists(&file_name)? {
            return Ok(DocValuesReader {
                storage,
                file_name,
                directory: BTreeMap::new(),
                cache: RwLock::new(HashMap::new()),
                geo_cache: RwLock::new(HashMap::new()),
            });
        }
        let mut input = storage.open_input(&file_name)?;

        // Ground truth for the bounds checks below: a header-declared
        // count or length that this file cannot physically back is
        // corruption, not a value to allocate for (Issue #1047, same
        // technique as Issue #806's vector-segment bounds checks).
        let file_size = input.size()?;

        // The footer is left to `verify_doc_values`, which reads the whole
        // file (Issue #1978).
        read_header(&mut input, &file_name)?;

        // Read number of fields
        let mut num_fields_bytes = [0u8; 4];
        input.read_exact(&mut num_fields_bytes)?;
        let num_fields = u32::from_le_bytes(num_fields_bytes);

        let available = file_size.saturating_sub(input.stream_position()?);
        let num_fields = checked_capacity(
            num_fields as usize,
            MIN_FIELD_RECORD_SIZE,
            available,
            "num_fields",
        )?;

        let mut directory = BTreeMap::new();

        // Read each field's directory entry
        for _ in 0..num_fields {
            // Read field name
            let mut name_len_bytes = [0u8; 4];
            input.read_exact(&mut name_len_bytes)?;
            let name_len = u32::from_le_bytes(name_len_bytes) as usize;

            let available = file_size.saturating_sub(input.stream_position()?);
            let name_len = checked_len(name_len, available, "field name length")?;

            let mut name_bytes = vec![0u8; name_len];
            input.read_exact(&mut name_bytes)?;
            let field_name = String::from_utf8(name_bytes)
                .map_err(|e| LaurusError::Index(format!("Invalid field name: {}", e)))?;

            // Number of values is informational only (kept for on-disk
            // format stability) -- the payload length below is what
            // actually bounds the read.
            let mut num_values_bytes = [0u8; 8];
            input.read_exact(&mut num_values_bytes)?;

            // Read serialized values' length
            let mut data_len_bytes = [0u8; 8];
            input.read_exact(&mut data_len_bytes)?;
            let data_len = u64::from_le_bytes(data_len_bytes);

            let available = file_size.saturating_sub(input.stream_position()?);
            let data_len = checked_len_u64(data_len, available, "field data length")? as u64;

            let offset = input.stream_position()?;
            directory.insert(
                field_name,
                FieldRecord {
                    offset,
                    len: data_len,
                },
            );

            // Skip the payload -- deserialized lazily on first access.
            let skip = i64::try_from(data_len).map_err(|_| {
                LaurusError::Index(
                    "field data length overflows a seek offset — segment is corrupted".to_string(),
                )
            })?;
            input.seek(SeekFrom::Current(skip))?;
        }

        Ok(DocValuesReader {
            storage,
            file_name,
            directory,
            cache: RwLock::new(HashMap::new()),
            geo_cache: RwLock::new(HashMap::new()),
        })
    }

    /// Materialize `field_name`'s `doc_id -> value` map, reading and
    /// deserializing its payload on first access and caching the result
    /// for later calls. `Ok(None)` means this segment's `.dv` file has no
    /// column for `field_name` at all; a `Err` means the column exists
    /// but its payload could not be read or deserialized.
    fn materialize(&self, field_name: &str) -> Result<Option<Arc<FieldDocValues>>> {
        let record = match self.directory.get(field_name) {
            Some(record) => *record,
            None => return Ok(None),
        };

        if let Some(fdv) = self.cache.read().unwrap().get(field_name) {
            return Ok(Some(fdv.clone()));
        }

        // Re-open per access rather than holding a handle for the
        // reader's lifetime -- mirrors `BKDReader` (see the struct doc
        // comment above).
        let mut input = self.storage.open_input(&self.file_name)?;
        input.seek(SeekFrom::Start(record.offset))?;
        // Aligned for rkyv, whatever the allocator aligns (Issue #1977).
        let data = read_aligned(&mut input, record.len as usize)?;

        let values_vec: Vec<(u64, FieldValue)> =
            rkyv::from_bytes::<Vec<(u64, FieldValue)>, rkyv::rancor::Error>(&data).map_err(
                |e| LaurusError::Index(format!("Failed to deserialize DocValues: {}", e)),
            )?;
        let values = values_vec.into_iter().collect();
        let fdv = Arc::new(FieldDocValues {
            field_name: field_name.to_string(),
            values,
        });

        self.cache
            .write()
            .unwrap()
            .insert(field_name.to_string(), fdv.clone());
        Ok(Some(fdv))
    }

    /// The [`GeoColumn`] of `field_name`'s points of `dims` coordinates,
    /// built on first access from the field's payload and cached apart
    /// from the `doc_id -> value` map, which it never builds (Issue #1954).
    ///
    /// `None` when this segment's `.dv` file has no column for
    /// `field_name`, when `dims` is neither 2 nor 3 (decided before any
    /// read), when the points do not fit the column's `u32` offsets, or when
    /// the payload's ids are not in strictly increasing order: a geo query
    /// then walks its tree.
    ///
    /// The payload is read into a 16-byte-aligned buffer and validated by
    /// `rkyv::access`, as no read of a column checks the `.dv` checksum
    /// footer (Issue #1978).
    ///
    /// # Errors
    ///
    /// Returns an error if the column exists but its payload cannot be read
    /// or does not validate.
    pub(crate) fn geo_column(
        &self,
        field_name: &str,
        dims: usize,
    ) -> Result<Option<Arc<GeoColumn>>> {
        if dims != 2 && dims != 3 {
            return Ok(None);
        }
        let record = match self.directory.get(field_name) {
            Some(record) => *record,
            None => return Ok(None),
        };
        let key = (field_name.to_string(), dims);
        if let Some(column) = self.geo_cache.read().unwrap().get(&key) {
            return Ok(Some(column.clone()));
        }

        let mut input = self.storage.open_input(&self.file_name)?;
        input.seek(SeekFrom::Start(record.offset))?;
        let data = read_aligned(&mut input, record.len as usize)?;
        let values =
            rkyv::access::<rkyv::Archived<Vec<(u64, FieldValue)>>, rkyv::rancor::Error>(&data)
                .map_err(|e| LaurusError::Index(format!("Failed to deserialize DocValues: {e}")))?;
        let Some(column) = GeoColumn::build(values, dims) else {
            return Ok(None);
        };
        let column = Arc::new(column);
        self.geo_cache.write().unwrap().insert(key, column.clone());
        Ok(Some(column))
    }

    /// Whether `field_name`'s `doc_id -> value` map has been built.
    #[cfg(test)]
    pub(crate) fn is_materialized(&self, field_name: &str) -> bool {
        self.cache.read().unwrap().contains_key(field_name)
    }

    /// Whether `field_name`'s geo column of `dims` coordinates has been
    /// built.
    #[cfg(test)]
    pub(crate) fn has_geo_column(&self, field_name: &str, dims: usize) -> bool {
        self.geo_cache
            .read()
            .unwrap()
            .contains_key(&(field_name.to_string(), dims))
    }

    /// The `doc_id -> value` column of `field_name`, materialized on first
    /// access, or `None` when this segment's `.dv` file has no column for
    /// it.
    ///
    /// For callers that look up many documents of one segment (result
    /// grouping, Issue #1297): they resolve the column once instead of
    /// taking the cache lock per [`Self::get_value`] call.
    ///
    /// # Errors
    ///
    /// Returns an error if the column exists but its payload cannot be read
    /// or deserialized.
    pub(crate) fn column(&self, field_name: &str) -> Result<Option<Arc<FieldDocValues>>> {
        self.materialize(field_name)
    }

    /// Get a value for a document and field, materializing the field's
    /// column on first access.
    ///
    /// `Ok(None)` covers two distinct cases callers must not conflate:
    /// this segment has no DocValues column for `field_name` at all, or
    /// the column exists but has no value for this particular `doc_id`.
    /// Use [`Self::has_field`] first if the distinction matters (Issue
    /// #1047 — an index-wide "some segment has this column" does not
    /// guarantee this segment does).
    pub fn get_value(&self, field_name: &str, doc_id: u64) -> Result<Option<FieldValue>> {
        Ok(self
            .materialize(field_name)?
            .and_then(|fdv| fdv.get(doc_id).cloned()))
    }

    /// Check if a field has a DocValues column in this segment. A pure
    /// directory lookup -- never materializes the payload.
    pub fn has_field(&self, field_name: &str) -> bool {
        self.directory.contains_key(field_name)
    }

    /// Get all field names with a DocValues column in this segment. A
    /// pure directory lookup -- never materializes any payload.
    pub fn field_names(&self) -> Vec<String> {
        self.directory.keys().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::data::DataValue;
    use crate::storage::memory::MemoryStorage;
    use crate::storage::memory::MemoryStorageConfig;
    use crate::storage::structured::FOOTER_LEN;

    fn memory_storage() -> Arc<dyn Storage> {
        Arc::new(MemoryStorage::new(MemoryStorageConfig::default()))
    }

    /// Writes `columns` as `{segment_name}.dv` through [`write_columns`].
    fn write_fixture(
        storage: &Arc<dyn Storage>,
        segment_name: &str,
        columns: Vec<(&str, Vec<(u64, FieldValue)>)>,
    ) {
        let mut output = storage
            .create_output(&format!("{segment_name}{DOC_VALUES_EXTENSION}"))
            .unwrap();
        write_columns(&mut output, columns.into_iter()).unwrap();
        output.flush().unwrap();
    }

    fn write_to_vec(columns: Vec<(&str, Vec<(u64, FieldValue)>)>) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        write_columns(&mut bytes, columns.into_iter())?;
        Ok(bytes)
    }

    #[test]
    fn write_columns_rejects_columns_out_of_name_order() {
        let err = write_to_vec(vec![
            ("beta", vec![(0, DataValue::Int64(1))]),
            ("alpha", vec![(0, DataValue::Int64(2))]),
        ])
        .unwrap_err();
        assert!(err.to_string().contains("out of order"), "{err}");

        let err = write_to_vec(vec![
            ("alpha", vec![(0, DataValue::Int64(1))]),
            ("alpha", vec![(1, DataValue::Int64(2))]),
        ])
        .unwrap_err();
        assert!(err.to_string().contains("out of order"), "{err}");
    }

    #[test]
    fn write_columns_rejects_values_not_sorted_by_unique_doc_id() {
        for values in [
            vec![(1, DataValue::Int64(1)), (0, DataValue::Int64(2))],
            vec![(3, DataValue::Int64(1)), (3, DataValue::Int64(2))],
        ] {
            let err = write_to_vec(vec![("alpha", values)]).unwrap_err();
            assert!(err.to_string().contains("not sorted"), "{err}");
        }
    }

    /// The header's `num_fields` is written before any column, so an
    /// iterator whose `len()` lies must fail the write rather than leave a
    /// header that misdescribes the payload.
    #[test]
    fn write_columns_rejects_an_iterator_whose_len_lies() {
        struct Lying<I> {
            inner: I,
            claimed: usize,
        }
        impl<I: Iterator> Iterator for Lying<I> {
            type Item = I::Item;
            fn next(&mut self) -> Option<I::Item> {
                self.inner.next()
            }
        }
        impl<I: Iterator> ExactSizeIterator for Lying<I> {
            fn len(&self) -> usize {
                self.claimed
            }
        }

        let columns = vec![("alpha", vec![(0, DataValue::Int64(1))])];
        let mut bytes = Vec::new();
        let err = write_columns(
            &mut bytes,
            Lying {
                inner: columns.into_iter(),
                claimed: 2,
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("declared 2"), "{err}");
    }

    #[test]
    fn test_doc_values_write_read() {
        let storage = memory_storage();
        let segment_name = "segment_0".to_string();

        write_fixture(
            &storage,
            &segment_name,
            vec![
                (
                    "rating",
                    vec![(0, DataValue::Float64(4.5)), (1, DataValue::Float64(5.0))],
                ),
                (
                    "year",
                    vec![(0, DataValue::Int64(2023)), (1, DataValue::Int64(2024))],
                ),
            ],
        );

        // Read DocValues
        {
            let reader = DocValuesReader::load(storage.clone(), &segment_name).unwrap();
            assert!(reader.has_field("year"));
            assert!(reader.has_field("rating"));
            assert!(!reader.has_field("unknown"));

            assert_eq!(
                reader.get_value("year", 0).unwrap(),
                Some(crate::data::DataValue::Int64(2023))
            );
            assert_eq!(
                reader.get_value("year", 1).unwrap(),
                Some(crate::data::DataValue::Int64(2024))
            );
            assert_eq!(
                reader.get_value("rating", 0).unwrap(),
                Some(crate::data::DataValue::Float64(4.5))
            );
            assert_eq!(
                reader.get_value("rating", 1).unwrap(),
                Some(crate::data::DataValue::Float64(5.0))
            );
        }
    }

    #[test]
    fn field_names_and_has_field_are_directory_only_and_need_no_materialization() {
        // A corrupted payload for a field that is never queried through
        // `get_value` must not matter to `has_field`/`field_names` -- both
        // stop at the directory.
        let storage = memory_storage();
        let segment_name = "segment_dir_only".to_string();
        write_fixture(
            &storage,
            &segment_name,
            vec![
                ("a", vec![(0, DataValue::Int64(1))]),
                ("z", vec![(0, DataValue::Int64(2))]),
            ],
        );

        let reader = DocValuesReader::load(storage.clone(), &segment_name).unwrap();
        assert_eq!(reader.field_names(), vec!["a".to_string(), "z".to_string()]);
        assert!(reader.has_field("a"));
        assert!(reader.has_field("z"));
        assert!(!reader.has_field("missing"));
    }

    #[test]
    fn get_value_on_a_missing_field_is_ok_none_not_an_error() {
        let storage = memory_storage();
        let segment_name = "segment_missing_field".to_string();
        write_fixture(
            &storage,
            &segment_name,
            vec![("present", vec![(0, DataValue::Int64(1))])],
        );

        let reader = DocValuesReader::load(storage.clone(), &segment_name).unwrap();
        assert_eq!(reader.get_value("absent", 0).unwrap(), None);
    }

    #[test]
    fn load_rejects_a_num_fields_the_file_cannot_back() {
        // A flipped `num_fields` byte must surface a clean "corrupted"
        // error before any per-field allocation, not read past EOF or
        // abort the process (Issue #1047, same technique as #806).
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let file_name = "corrupt.dv";
        {
            let mut output = storage.create_output(file_name).unwrap();
            output.write_all(b"DVFF").unwrap();
            output.write_all(&[VERSION_MAJOR, VERSION_MINOR]).unwrap();
            // Declare an impossible number of fields for a file this
            // short.
            output.write_all(&u32::MAX.to_le_bytes()).unwrap();
            output.flush().unwrap();
        }

        let err = DocValuesReader::load(storage, "corrupt").unwrap_err();
        match err {
            LaurusError::Index(msg) => assert!(
                msg.contains("corrupted"),
                "expected a corruption message, got: {msg}"
            ),
            other => panic!("expected Index error, got {other:?}"),
        }
    }

    #[test]
    fn load_rejects_a_field_data_len_the_file_cannot_back() {
        // A valid, small `num_fields` (1) paired with a field whose
        // declared payload length exceeds what remains in the file must
        // also be rejected as corruption.
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let file_name = "corrupt_len.dv";
        {
            let mut output = storage.create_output(file_name).unwrap();
            output.write_all(b"DVFF").unwrap();
            output.write_all(&[VERSION_MAJOR, VERSION_MINOR]).unwrap();
            output.write_all(&1u32.to_le_bytes()).unwrap(); // num_fields = 1
            let name = b"f";
            output
                .write_all(&(name.len() as u32).to_le_bytes())
                .unwrap();
            output.write_all(name).unwrap();
            output.write_all(&1u64.to_le_bytes()).unwrap(); // num_values (unused)
            // Declare a payload far larger than any bytes that follow.
            output.write_all(&(1u64 << 40).to_le_bytes()).unwrap();
            output.flush().unwrap();
        }

        let err = DocValuesReader::load(storage, "corrupt_len").unwrap_err();
        match err {
            LaurusError::Index(msg) => assert!(
                msg.contains("corrupted"),
                "expected a corruption message, got: {msg}"
            ),
            other => panic!("expected Index error, got {other:?}"),
        }
    }

    fn read_dv(storage: &Arc<dyn Storage>, segment_name: &str) -> Vec<u8> {
        let mut input = storage
            .open_input(&format!("{segment_name}{DOC_VALUES_EXTENSION}"))
            .unwrap();
        let mut bytes = Vec::new();
        input.read_to_end(&mut bytes).unwrap();
        bytes
    }

    fn write_dv(storage: &Arc<dyn Storage>, segment_name: &str, bytes: &[u8]) {
        let mut output = storage
            .create_output(&format!("{segment_name}{DOC_VALUES_EXTENSION}"))
            .unwrap();
        output.write_all(bytes).unwrap();
        output.flush().unwrap();
    }

    fn year_column() -> Vec<(&'static str, Vec<(u64, FieldValue)>)> {
        vec![("year", vec![(0, DataValue::Int64(2023))])]
    }

    /// A written `.dv` is version 2.0 and ends in the footer the other
    /// parts end in (Issue #1978), which verifies.
    #[test]
    fn a_written_file_ends_in_a_checksum_footer_that_verifies() {
        for columns in [year_column(), Vec::new()] {
            let bytes = write_to_vec(columns).unwrap();
            assert_eq!(bytes[4..6], [2, 0], "version 2.0");
            let (payload, footer) = bytes.split_at(bytes.len() - FOOTER_LEN as usize);
            assert_eq!(footer[..4], crc32fast::hash(payload).to_le_bytes());
            assert_eq!(footer[4..], FOOTER_MAGIC.to_le_bytes());
        }

        let storage = memory_storage();
        write_fixture(&storage, "segment_footed", year_column());
        verify_doc_values(storage.as_ref(), "segment_footed").unwrap();
        // A segment without DocValues has nothing to verify.
        verify_doc_values(storage.as_ref(), "segment_without").unwrap();
    }

    /// The case the footer is for: a changed value still parses, and the
    /// reader serves it; only the footer tells.
    #[test]
    fn a_changed_value_fails_the_check_though_the_reader_serves_it() {
        const VALUE: i64 = 0x1122_3344_5566_7788;
        let storage = memory_storage();
        write_fixture(
            &storage,
            "segment_changed",
            vec![(
                "price",
                vec![(0, DataValue::Int64(VALUE)), (1, DataValue::Int64(7))],
            )],
        );
        let mut bytes = read_dv(&storage, "segment_changed");
        let at: Vec<usize> = bytes
            .windows(8)
            .enumerate()
            .filter(|(_, window)| *window == VALUE.to_le_bytes())
            .map(|(at, _)| at)
            .collect();
        assert_eq!(at.len(), 1, "precondition: the value's bytes: {at:?}");
        bytes[at[0]] ^= 0x01;
        write_dv(&storage, "segment_changed", &bytes);

        let reader = DocValuesReader::load(storage.clone(), "segment_changed").unwrap();
        assert_eq!(
            reader.get_value("price", 0).unwrap(),
            Some(DataValue::Int64(VALUE ^ 0x01)),
            "precondition: the reader serves the changed value"
        );

        let err = verify_doc_values(storage.as_ref(), "segment_changed").unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("segment_changed.dv: checksum mismatch"),
            "{msg}"
        );
    }

    /// A footer that was changed or cut off fails the check.
    #[test]
    fn a_damaged_or_missing_footer_fails_the_check() {
        /// A label, how the file is damaged, and what the error says.
        type Case = (&'static str, fn(&mut Vec<u8>), &'static str);
        let cases: [Case; 3] = [
            (
                "crc changed",
                |bytes| {
                    let at = bytes.len() - FOOTER_LEN as usize;
                    bytes[at] ^= 0x01;
                },
                "checksum mismatch",
            ),
            (
                "magic changed",
                |bytes| {
                    let at = bytes.len() - 1;
                    bytes[at] ^= 0x01;
                },
                "has no checksum footer",
            ),
            (
                "footer cut off",
                |bytes| bytes.truncate(bytes.len() - FOOTER_LEN as usize),
                "has no checksum footer",
            ),
        ];
        let mut passed = Vec::new();
        for (label, damage, expected) in cases {
            let storage = memory_storage();
            write_fixture(&storage, "segment_footer", year_column());
            let mut bytes = read_dv(&storage, "segment_footer");
            damage(&mut bytes);
            write_dv(&storage, "segment_footer", &bytes);
            match verify_doc_values(storage.as_ref(), "segment_footer") {
                Err(err) if err.to_string().contains(expected) => {}
                other => passed.push(format!("{label}: {other:?}")),
            }
        }
        assert!(passed.is_empty(), "{passed:?}");
    }

    /// A `.dv` as written before Issue #1978, version 1.0 without a footer,
    /// is refused with an error that asks for a rebuild: by the reader, and
    /// by the check, which would otherwise take it for a footer-less file.
    /// With a footer that matches, the version alone refuses it.
    #[test]
    fn a_version_1_file_is_refused_with_an_error_that_asks_for_a_rebuild() {
        let storage = memory_storage();
        let mut unfooted = write_to_vec(year_column()).unwrap();
        unfooted.truncate(unfooted.len() - FOOTER_LEN as usize);
        unfooted[4] = 1;
        write_dv(&storage, "segment_v1", &unfooted);

        let mut footed = write_to_vec(year_column()).unwrap();
        footed[4] = 1;
        crate::storage::structured::restamp_footer(&mut footed);
        write_dv(&storage, "segment_v1_footed", &footed);

        let mut accepted = Vec::new();
        for segment in ["segment_v1", "segment_v1_footed"] {
            let load = DocValuesReader::load(storage.clone(), segment).map(|_| ());
            let check = verify_doc_values(storage.as_ref(), segment);
            for (by, result) in [("load", load), ("check", check)] {
                let refused = result.as_ref().is_err_and(|err| {
                    let msg = err.to_string();
                    msg.contains(&format!("{segment}.dv: Unsupported DocValues version: 1.0"))
                        && msg.contains("rebuild the index")
                });
                if !refused {
                    accepted.push(format!("{segment} by {by}: {result:?}"));
                }
            }
        }
        assert!(accepted.is_empty(), "{accepted:?}");
    }

    /// Values of every kind a geo column meets, one per id of `ids`: a
    /// 2-D point, three 2-D points, an empty array, a 3-D point, two 3-D
    /// points and a text, in turn.
    fn geo_values(ids: &[u64]) -> Vec<(u64, FieldValue)> {
        use crate::data::{GeoEcefPoint, GeoPoint};

        let geo = |lat, lon| GeoPoint { lat, lon };
        let ecef = |x, y, z| GeoEcefPoint { x, y, z };
        ids.iter()
            .enumerate()
            .map(|(i, &id)| {
                let f = i as f64;
                let value = match i % 6 {
                    0 => FieldValue::Geo(geo(10.0 + f, 20.0 - f / 3.0)),
                    1 => FieldValue::GeoArray(vec![
                        geo(1.5 + f, -2.5),
                        geo(-0.1, 0.3 + f),
                        geo(f / 7.0, f),
                    ]),
                    2 => FieldValue::GeoArray(vec![]),
                    3 => FieldValue::GeoEcef(ecef(f, -f / 3.0, 1e6 + f)),
                    4 => FieldValue::GeoEcefArray(vec![
                        ecef(1.0, 2.0, 3.0 + f),
                        ecef(-4.0, f / 9.0, 6.0),
                    ]),
                    _ => FieldValue::Text(format!("text {i}")),
                };
                (id, value)
            })
            .collect()
    }

    /// The coordinates of `value`'s points of `dims` coordinates, as a geo
    /// column should hold them.
    fn points_of(value: Option<FieldValue>, dims: usize) -> Vec<f64> {
        match (value, dims) {
            (Some(FieldValue::Geo(p)), 2) => vec![p.lat, p.lon],
            (Some(FieldValue::GeoArray(points)), 2) => {
                points.iter().flat_map(|p| [p.lat, p.lon]).collect()
            }
            (Some(FieldValue::GeoEcef(p)), 3) => vec![p.x, p.y, p.z],
            (Some(FieldValue::GeoEcefArray(points)), 3) => {
                points.iter().flat_map(|p| [p.x, p.y, p.z]).collect()
            }
            _ => Vec::new(),
        }
    }

    /// Issue #1954: a geo column holds, for every id, the coordinates of
    /// the points of its dimensionality that the map's value holds, bit for
    /// bit and in order, and counts them: one per `Geo`/`GeoEcef`, each
    /// element of a `GeoArray`/`GeoEcefArray`, none for an empty array, a
    /// value of the other dimensionality or another kind, an id without a
    /// value, or one out of the column's range. Its doc-id index is the
    /// dense one when the ids span at most [`DENSE_IDS_PER_DOCUMENT`] times
    /// the documents, and the sparse one otherwise; any other
    /// dimensionality, or a missing field, gives no column.
    #[test]
    fn geo_columns_hold_the_maps_points_bit_for_bit() {
        // 10 documents over the 80 ids 0..=79, the most the dense index
        // takes, and over the 81 ids 0..=80.
        let at_most: Vec<u64> = (0..9).map(|i| i * 8).chain([79]).collect();
        let past: Vec<u64> = (0..9).map(|i| i * 8).chain([80]).collect();
        let cases = [
            // 11 documents over the 12 ids 3..=14.
            ("dense", (3..=14).filter(|&id| id != 7).collect(), true),
            ("dense, at the most ids a document", at_most, true),
            ("sparse, past the most ids a document", past, false),
            // 12 documents a thousand apart.
            ("sparse", (0..12).map(|i| 5 + i * 1_000).collect(), false),
            // 300 documents nine apart.
            (
                "sparse, more documents",
                (0..300).map(|i| 5 + i * 9).collect::<Vec<u64>>(),
                false,
            ),
        ];
        for (layout, ids, want_dense) in cases {
            let storage = memory_storage();
            write_fixture(&storage, "seg", vec![("location", geo_values(&ids))]);
            let reader = DocValuesReader::load(storage, "seg").unwrap();
            for dims in [2, 3] {
                let column = reader.geo_column("location", dims).unwrap().unwrap();
                assert_eq!(
                    column.is_dense(),
                    want_dense,
                    "{layout}, {dims}: the layout"
                );
                let mut counted = 0_u64;
                let mut with_points = 0;
                for id in 0..=ids[ids.len() - 1] + 2 {
                    let want = points_of(reader.get_value("location", id).unwrap(), dims);
                    let got = column.points(id);
                    assert_eq!(
                        got.iter().map(|c| c.to_bits()).collect::<Vec<_>>(),
                        want.iter().map(|c| c.to_bits()).collect::<Vec<_>>(),
                        "{layout}, {dims}: id {id}"
                    );
                    counted += (want.len() / dims) as u64;
                    with_points += usize::from(!want.is_empty());
                }
                assert_eq!(column.point_count(), counted, "{layout}, {dims}: the count");
                assert!(with_points >= 2, "{layout}, {dims}: the premise");
            }
            for dims in [0, 1, 4] {
                assert!(reader.geo_column("location", dims).unwrap().is_none());
            }
            assert!(reader.geo_column("missing", 2).unwrap().is_none());
        }
    }

    /// The geo column of `values`, archived as `write_columns` archives a
    /// column, but without its check of the ids' order, as a corrupt
    /// payload that still validates would hold them.
    fn build_from(values: &[(u64, FieldValue)], dims: usize) -> Option<GeoColumn> {
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&values.to_vec()).unwrap();
        let archived =
            rkyv::access::<rkyv::Archived<Vec<(u64, FieldValue)>>, rkyv::rancor::Error>(&bytes)
                .unwrap();
        GeoColumn::build(archived, dims)
    }

    /// Issue #1954: ids that do not strictly increase, which only a corrupt
    /// payload holds, give no column, and the query walks its tree; ids at
    /// the end of the `u64` range give one, dense, whose lookups do not
    /// overflow.
    #[test]
    fn a_geo_column_takes_only_increasing_ids() {
        use crate::data::GeoPoint;

        let at = |id: u64, lat: f64| (id, FieldValue::Geo(GeoPoint { lat, lon: 1.0 }));
        assert!(build_from(&[at(3, 1.0), at(1_000_000_000_000, 2.0), at(4, 3.0)], 2).is_none());
        assert!(build_from(&[at(3, 1.0), at(3, 2.0)], 2).is_none());
        let column = build_from(&[at(u64::MAX - 1, 1.0), at(u64::MAX, 2.0)], 2).unwrap();
        assert!(column.is_dense());
        assert_eq!(column.points(u64::MAX - 1), &[1.0, 1.0]);
        assert_eq!(column.points(u64::MAX), &[2.0, 1.0]);
        assert!(column.points(0).is_empty());
        assert!(column.points(u64::MAX - 2).is_empty());
    }

    /// Issue #1954: a geo column is built from the payload without the
    /// `doc_id -> value` map, cached by field and dimensionality, and
    /// apart from the map, which a later `column` still builds.
    #[test]
    fn a_geo_column_is_built_without_the_map() {
        let storage = memory_storage();
        write_fixture(
            &storage,
            "seg",
            vec![("location", geo_values(&[1, 2, 3, 4, 5]))],
        );
        let reader = DocValuesReader::load(storage, "seg").unwrap();
        let first = reader.geo_column("location", 2).unwrap().unwrap();
        assert!(!reader.is_materialized("location"));
        assert!(reader.has_geo_column("location", 2));
        assert!(!reader.has_geo_column("location", 3));
        let again = reader.geo_column("location", 2).unwrap().unwrap();
        assert!(Arc::ptr_eq(&first, &again), "the column is cached");
        reader.geo_column("location", 3).unwrap().unwrap();
        assert!(reader.has_geo_column("location", 3));
        assert!(!reader.is_materialized("location"));
        assert_eq!(reader.column("location").unwrap().unwrap().len(), 5);
        assert!(reader.is_materialized("location"));
    }

    /// Issue #1954: a geo column keeps its points' coordinates and its
    /// doc-id index, and nothing per document beside them: 16 bytes per
    /// 2-D point and 4 per id for dense ids.
    #[test]
    fn a_geo_column_keeps_only_its_coordinates_and_index() {
        use crate::data::GeoPoint;

        let values: Vec<(u64, FieldValue)> = (0..1_000)
            .map(|id| {
                let f = id as f64;
                (
                    id,
                    FieldValue::Geo(GeoPoint {
                        lat: f / 100.0,
                        lon: -f / 50.0,
                    }),
                )
            })
            .collect();
        let storage = memory_storage();
        write_fixture(&storage, "seg", vec![("location", values)]);
        let reader = DocValuesReader::load(storage, "seg").unwrap();
        let column = reader.geo_column("location", 2).unwrap().unwrap();
        assert_eq!(column.point_count(), 1_000);
        assert_eq!(column.heap_bytes(), 1_000 * 16 + 1_001 * 4);
    }

    /// Issue #1047 Phase 2: querying one field must not read another
    /// field's payload bytes off disk. Wraps storage in a byte-counting
    /// shim and proves that materializing a small field reads far fewer
    /// bytes than a much larger sibling field's payload occupies.
    #[test]
    fn materializing_one_field_does_not_read_another_fields_payload() {
        use std::sync::atomic::{AtomicU64, Ordering};

        #[derive(Debug)]
        struct CountingInput {
            inner: Box<dyn crate::storage::StorageInput>,
            bytes_read: Arc<AtomicU64>,
        }
        impl Read for CountingInput {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                let n = self.inner.read(buf)?;
                self.bytes_read.fetch_add(n as u64, Ordering::Relaxed);
                Ok(n)
            }
        }
        impl Seek for CountingInput {
            fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
                self.inner.seek(pos)
            }
        }
        impl crate::storage::StorageInput for CountingInput {
            fn size(&self) -> Result<u64> {
                self.inner.size()
            }
            fn clone_input(&self) -> Result<Box<dyn crate::storage::StorageInput>> {
                self.inner.clone_input()
            }
            fn close(&mut self) -> Result<()> {
                self.inner.close()
            }
        }

        #[derive(Debug)]
        struct CountingStorage {
            inner: Arc<dyn Storage>,
            bytes_read: Arc<AtomicU64>,
        }
        impl Storage for CountingStorage {
            fn open_input(&self, name: &str) -> Result<Box<dyn crate::storage::StorageInput>> {
                Ok(Box::new(CountingInput {
                    inner: self.inner.open_input(name)?,
                    bytes_read: self.bytes_read.clone(),
                }))
            }
            fn create_output(&self, name: &str) -> Result<Box<dyn crate::storage::StorageOutput>> {
                self.inner.create_output(name)
            }
            fn create_output_append(
                &self,
                name: &str,
            ) -> Result<Box<dyn crate::storage::StorageOutput>> {
                self.inner.create_output_append(name)
            }
            fn delete_file(&self, name: &str) -> Result<()> {
                self.inner.delete_file(name)
            }
            fn file_exists(&self, name: &str) -> bool {
                self.inner.file_exists(name)
            }
            fn list_files(&self) -> Result<Vec<String>> {
                self.inner.list_files()
            }
            fn file_size(&self, name: &str) -> Result<u64> {
                self.inner.file_size(name)
            }
            fn rename_file(&self, from: &str, to: &str) -> Result<()> {
                self.inner.rename_file(from, to)
            }
            fn metadata(&self, name: &str) -> Result<crate::storage::FileMetadata> {
                self.inner.metadata(name)
            }
            fn create_temp_output(
                &self,
                prefix: &str,
            ) -> Result<(String, Box<dyn crate::storage::StorageOutput>)> {
                self.inner.create_temp_output(prefix)
            }
            fn sync(&self) -> Result<()> {
                self.inner.sync()
            }
            fn close(&mut self) -> Result<()> {
                Ok(())
            }
        }

        let bytes_read = Arc::new(AtomicU64::new(0));
        let inner: Arc<dyn Storage> = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let storage: Arc<dyn Storage> = Arc::new(CountingStorage {
            inner: inner.clone(),
            bytes_read: bytes_read.clone(),
        });

        let segment_name = "segment_lazy".to_string();
        let huge_text: String = "x".repeat(1_000_000);
        write_fixture(
            &inner,
            &segment_name,
            vec![
                ("huge", vec![(0, DataValue::Text(huge_text))]),
                ("small", vec![(0, DataValue::Int64(42))]),
            ],
        );

        let reader = DocValuesReader::load(storage, &segment_name).unwrap();
        let bytes_for_load = bytes_read.load(Ordering::Relaxed);
        assert!(
            bytes_for_load < 1_000,
            "load() read {bytes_for_load} bytes -- it must read only the header \
             and directory, not the huge field's ~1MB payload"
        );

        // Reset so what follows isolates the cost of materializing "small".
        bytes_read.store(0, Ordering::Relaxed);
        let value = reader.get_value("small", 0).unwrap();
        assert_eq!(value, Some(crate::data::DataValue::Int64(42)));
        let bytes_for_small_field = bytes_read.load(Ordering::Relaxed);
        assert!(
            bytes_for_small_field < 1_000,
            "materializing the small field read {bytes_for_small_field} bytes -- \
             the huge field's ~1MB payload must not have been touched"
        );

        // The huge field's payload is read once it is actually requested
        // -- laziness defers the cost, it does not eliminate it.
        let huge_value = reader.get_value("huge", 0).unwrap();
        assert!(matches!(huge_value, Some(crate::data::DataValue::Text(_))));
        let bytes_for_huge_field = bytes_read.load(Ordering::Relaxed) - bytes_for_small_field;
        assert!(
            bytes_for_huge_field > 500_000,
            "materializing the huge field only read {bytes_for_huge_field} bytes -- \
             expected roughly its ~1MB payload"
        );
    }
}
