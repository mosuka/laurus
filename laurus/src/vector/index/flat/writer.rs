//! Flat vector index builder for exact search.

use std::collections::HashSet;
use std::sync::Arc;

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use crate::error::{LaurusError, Result};
use crate::storage::Storage;
use crate::util::alloc_bounds::checked_capacity;
use crate::vector::core::field::{VectorIndexKind, quantizer_support_error};
use crate::vector::core::quantization::QuantizationMethod;
use crate::vector::core::vector::Vector;
use crate::vector::index::FlatIndexConfig;
use crate::vector::index::f16_storage::{f16_row_size, write_f16_row};
use crate::vector::index::field::LegacyVectorFieldWriter;
use crate::vector::index::format::{
    QuantHeader, VERSION_FIELD_DICT, VectorSegmentHeader, build_field_dict, record_prefix_size,
};
use crate::vector::index::quantized_io::{
    quantize_into, quantized_record_payload_size, read_dequantized_vector,
    train_quant_params_or_neutral, write_quantized_record,
};
use crate::vector::index::rerank_sidecar::write_sidecar_streaming;
use crate::vector::index::row::{Row, check_vector, rows_of};
use crate::vector::writer::{VectorIndexWriter, VectorIndexWriterConfig};

/// Builder for flat vector indexes (exact search).
#[derive(Debug)]
pub struct FlatIndexWriter {
    index_config: FlatIndexConfig,
    writer_config: VectorIndexWriterConfig,
    storage: Option<Arc<dyn Storage>>,
    path: String,
    vectors: Vec<(u64, String, Vector)>,
    /// The doc ids present in `vectors`, so that `delete_document` only
    /// scans the buffer when the id is actually buffered. The store
    /// deletes before every add, almost always with a fresh id (#1405).
    buffered_ids: HashSet<u64>,
    is_finalized: bool,
    total_vectors_to_add: Option<usize>,
    next_vec_id: u64,
}

impl FlatIndexWriter {
    /// Create a new flat vector index builder.
    pub fn new(
        index_config: FlatIndexConfig,
        writer_config: VectorIndexWriterConfig,
        path: impl Into<String>,
    ) -> Result<Self> {
        Ok(Self {
            index_config,
            writer_config,
            storage: None,
            path: path.into(),
            vectors: Vec::new(),
            buffered_ids: HashSet::new(),
            is_finalized: false,
            total_vectors_to_add: None,
            next_vec_id: 0,
        })
    }

    /// Create a new flat vector index builder with storage.
    /// Create a new flat vector index builder with storage.
    ///
    /// If an existing index file is found on disk, its vectors are loaded
    /// into the writer so that the next commit preserves them. This
    /// prevents data loss across multiple commit cycles.
    pub fn with_storage(
        index_config: FlatIndexConfig,
        writer_config: VectorIndexWriterConfig,
        path: impl Into<String>,
        storage: Arc<dyn Storage>,
    ) -> Result<Self> {
        let path = path.into();
        let file_name = format!("{}.flat", path);
        if storage.try_file_exists(&file_name)? {
            return Self::load(index_config, writer_config, storage, &path);
        }

        Ok(Self {
            index_config,
            writer_config,
            storage: Some(storage),
            path,
            vectors: Vec::new(),
            buffered_ids: HashSet::new(),
            is_finalized: false,
            total_vectors_to_add: None,
            next_vec_id: 0,
        })
    }

    /// Convert this writer into a doc-centric field writer adapter.
    pub fn into_field_writer(self, field_name: impl Into<String>) -> LegacyVectorFieldWriter<Self> {
        LegacyVectorFieldWriter::new(field_name, self)
    }

    /// Load an existing flat vector index from storage.
    pub fn load(
        index_config: FlatIndexConfig,
        writer_config: VectorIndexWriterConfig,
        storage: Arc<dyn Storage>,
        path: &str,
    ) -> Result<Self> {
        use std::io::{Read, Seek};

        // Open the index file
        let file_name = format!("{}.flat", path);
        let mut input = storage.open_input(&file_name)?;

        // Ground truth for bounding allocations sized from unverified header
        // counts below (Issue #806). Unlike the reader, this writer load path
        // runs no checksum verification at all, so every count is unverified.
        let file_size = input.size()?;

        // Read metadata
        let mut num_vectors_buf = [0u8; 4];
        input.read_exact(&mut num_vectors_buf)?;
        let num_vectors = u32::from_le_bytes(num_vectors_buf) as usize;

        let mut dimension_buf = [0u8; 4];
        input.read_exact(&mut dimension_buf)?;
        let dimension = u32::from_le_bytes(dimension_buf) as usize;

        if dimension != index_config.dimension {
            return Err(LaurusError::InvalidOperation(format!(
                "Dimension mismatch: expected {}, found {}",
                index_config.dimension, dimension
            )));
        }

        // Read the Issue #481 Stage 1 vector segment header (LVS1).
        // Pre-Stage-1 segments are rejected with IncompatibleFormat.
        // Matched by reference so `header` (version + field dictionary,
        // Issue #633) stays alive for the record parse below.
        // Issue #921: pass the bytes physically left in the file so the
        // header's PQ codebook allocation is bounded before it reserves.
        let header_available =
            file_size.saturating_sub(input.stream_position().map_err(LaurusError::Io)?);
        let header = VectorSegmentHeader::read_from(&mut input, header_available)?;
        // `None` = Float16 (Issue #623), which has no params.
        let params = match &header.quant {
            QuantHeader::Scalar8Bit(p) => Some(*p),
            QuantHeader::Float16 => None,
            QuantHeader::ProductQuantization { .. } => {
                return Err(crate::error::LaurusError::NotImplemented(
                    "Product quantization (Issue #481 Stage 3) is HNSW-only; \
                     the Flat writer does not support PQ segments yet"
                        .to_string(),
                ));
            }
            #[cfg(feature = "pq-fastscan")]
            QuantHeader::ProductQuantizationFastScan { .. } => {
                return Err(crate::error::LaurusError::NotImplemented(
                    "PQ FastScan (#695) is HNSW-only; the Flat writer does not \
                     support PQ FastScan segments"
                        .to_string(),
                ));
            }
        };

        // Read quantized vectors, dequantizing back to f32 so the
        // in-memory writer state stays compatible with downstream
        // operations (delete_document, vectors() accessor, etc.).
        // Bytes left for the per-vector records section (Issue #806). Each
        // record is at least doc_id (8) + field_name_len (4) + the fixed
        // quantized payload (dim int8 + 8 meta).
        let records_remaining =
            file_size.saturating_sub(input.stream_position().map_err(LaurusError::Io)?);
        let payload_size = match params {
            Some(_) => quantized_record_payload_size(dimension),
            None => crate::vector::index::f16_storage::f16_row_size(dimension),
        };
        let record_stride = record_prefix_size(header.version) + payload_size as u64;
        checked_capacity(
            num_vectors,
            record_stride,
            records_remaining,
            "flat num_vectors",
        )?;
        let mut vectors = Vec::with_capacity(num_vectors);
        for _ in 0..num_vectors {
            let mut doc_id_buf = [0u8; 8];
            input.read_exact(&mut doc_id_buf)?;
            let doc_id = u64::from_le_bytes(doc_id_buf);

            // Field reference: dictionary id (v3+) or inline name.
            let field_name =
                header.read_record_field(&mut input, records_remaining, "flat field_name_len")?;

            // Read the payload and decode it to f32.
            let values = match &params {
                Some(params) => read_dequantized_vector(&mut input, dimension, params)?,
                None => crate::vector::index::f16_storage::read_f16_row(&mut input, dimension)?,
            };

            vectors.push((doc_id, field_name, Vector::new(values)));
        }

        // Calculate next_vec_id from loaded vectors
        let max_id = vectors.iter().map(|(id, _, _)| *id).max().unwrap_or(0);
        let next_vec_id = if num_vectors > 0 { max_id + 1 } else { 0 };
        let buffered_ids = vectors.iter().map(|(id, _, _)| *id).collect();

        Ok(Self {
            index_config,
            writer_config,
            storage: Some(storage),
            path: path.to_string(),
            vectors,
            buffered_ids,
            is_finalized: true,
            total_vectors_to_add: Some(num_vectors),
            next_vec_id,
        })
    }

    /// Set the expected total number of vectors (for progress tracking).
    pub fn set_expected_vector_count(&mut self, count: usize) {
        self.total_vectors_to_add = Some(count);
    }

    /// Get the stored vectors (for testing/debugging).
    pub fn vectors(&self) -> &[(u64, String, Vector)] {
        &self.vectors
    }

    /// Validate vectors before adding them.
    fn validate_vectors(&self, vectors: &[(u64, String, Vector)]) -> Result<()> {
        vectors.iter().try_for_each(|(doc_id, _, vector)| {
            check_vector(*doc_id, &vector.data, self.index_config.dimension)
        })
    }

    /// Normalize vectors if configured to do so.
    fn normalize_vectors(&self, vectors: &mut [(u64, String, Vector)]) {
        if !self.index_config.normalize_vectors {
            return;
        }

        #[cfg(not(target_arch = "wasm32"))]
        if self.writer_config.parallel_build && vectors.len() > 100 {
            vectors.par_iter_mut().for_each(|(_, _, vector)| {
                vector.normalize();
            });
            return;
        }

        for (_, _, vector) in vectors {
            vector.normalize();
        }
    }

    /// Check for memory limits.
    fn check_memory_limit(&self) -> Result<()> {
        if let Some(limit) = self.writer_config.memory_limit {
            let current_usage = self.estimated_memory_usage();
            if current_usage > limit {
                return Err(LaurusError::ResourceExhausted(format!(
                    "Memory usage {current_usage} bytes exceeds limit {limit} bytes"
                )));
            }
        }
        Ok(())
    }

    /// Sort vectors by document ID and field name for better cache locality.
    fn sort_vectors(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        if self.writer_config.parallel_build && self.vectors.len() as u64 > 10000 {
            self.vectors
                .par_sort_by(|(doc_id_a, field_a, _), (doc_id_b, field_b, _)| {
                    doc_id_a.cmp(doc_id_b).then_with(|| field_a.cmp(field_b))
                });
            return;
        }

        self.vectors
            .sort_by(|(doc_id_a, field_a, _), (doc_id_b, field_b, _)| {
                doc_id_a.cmp(doc_id_b).then_with(|| field_a.cmp(field_b))
            });
    }

    /// Remove duplicate vectors (keeping the last one).
    fn deduplicate_vectors(&mut self) {
        if self.vectors.is_empty() {
            return;
        }

        // Sort first to group duplicates
        self.sort_vectors();

        // Remove duplicates, keeping the last occurrence
        let mut unique_vectors = Vec::new();
        let mut last_key: Option<(u64, String)> = None;

        for (doc_id, field_name, vector) in std::mem::take(&mut self.vectors) {
            let current_key = (doc_id, field_name.clone());
            if last_key.as_ref() != Some(&current_key) {
                unique_vectors.push((doc_id, field_name, vector));
                last_key = Some(current_key);
            } else {
                // Replace with newer vector
                if let Some((_, _, last_vector)) = unique_vectors.last_mut() {
                    *last_vector = vector;
                }
            }
        }

        self.vectors = unique_vectors;
    }
}

#[async_trait::async_trait]
impl VectorIndexWriter for FlatIndexWriter {
    fn next_vector_id(&self) -> u64 {
        self.next_vec_id
    }

    fn build(&mut self, mut vectors: Vec<(u64, String, Vector)>) -> Result<()> {
        if self.is_finalized {
            self.is_finalized = false;
        }

        self.validate_vectors(&vectors)?;
        self.normalize_vectors(&mut vectors);

        // Update next_vec_id
        if let Some(max_id) = vectors.iter().map(|(id, _, _)| *id).max()
            && max_id >= self.next_vec_id
        {
            self.next_vec_id = max_id + 1;
        }

        self.buffered_ids = vectors.iter().map(|(id, _, _)| *id).collect();
        self.vectors = vectors;
        self.total_vectors_to_add = Some(self.vectors.len());

        self.check_memory_limit()?;
        Ok(())
    }

    fn add_vectors(&mut self, mut vectors: Vec<(u64, String, Vector)>) -> Result<()> {
        if self.is_finalized {
            self.is_finalized = false;
        }

        self.validate_vectors(&vectors)?;
        self.normalize_vectors(&mut vectors);

        // Update next_vec_id
        if let Some(max_id) = vectors.iter().map(|(id, _, _)| *id).max()
            && max_id >= self.next_vec_id
        {
            self.next_vec_id = max_id + 1;
        }

        self.buffered_ids
            .extend(vectors.iter().map(|(id, _, _)| *id));
        self.vectors.extend(vectors);
        self.check_memory_limit()?;
        Ok(())
    }

    fn finalize(&mut self) -> Result<()> {
        if self.is_finalized {
            return Ok(());
        }

        // Remove duplicates and sort
        self.deduplicate_vectors();
        self.sort_vectors();

        self.is_finalized = true;
        Ok(())
    }

    fn progress(&self) -> f32 {
        if let Some(total) = self.total_vectors_to_add {
            if total == 0 {
                if self.is_finalized { 1.0 } else { 0.0 }
            } else {
                let current = self.vectors.len() as u64 as f32;
                let progress = current / total as f32;
                if self.is_finalized {
                    1.0
                } else {
                    progress.min(0.99) // Never report 100% until finalized
                }
            }
        } else if self.is_finalized {
            1.0
        } else {
            0.0
        }
    }

    fn estimated_memory_usage(&self) -> usize {
        let vector_memory = self.vectors.len()
            * (
                8 + // doc_id
            self.index_config.dimension * 4 + // f32 values
            std::mem::size_of::<Vector>()
                // Vector struct overhead
            );

        let metadata_memory = self.vectors.len() * 64; // Rough estimate for metadata

        vector_memory + metadata_memory
    }

    fn vectors(&self) -> &[(u64, String, Vector)] {
        &self.vectors
    }

    fn write(&self) -> Result<()> {
        if !self.is_finalized {
            return Err(LaurusError::InvalidOperation(
                "Index must be finalized before writing".to_string(),
            ));
        }
        let storage = self
            .storage
            .as_ref()
            .ok_or_else(|| LaurusError::InvalidOperation("No storage configured".to_string()))?;

        Self::write_segment(
            storage.as_ref(),
            &self.path,
            &self.index_config,
            &rows_of(&self.vectors),
        )
    }

    fn has_storage(&self) -> bool {
        self.storage.is_some()
    }

    fn delete_document(&mut self, doc_id: u64) -> Result<()> {
        if self.is_finalized {
            self.is_finalized = false;
        }

        if self.buffered_ids.remove(&doc_id) {
            self.vectors.retain(|(id, _, _)| *id != doc_id);
        }
        Ok(())
    }

    fn delete_documents(&mut self, _field: &str, _value: &str) -> Result<usize> {
        if self.is_finalized {
            return Err(LaurusError::InvalidOperation(
                "Cannot delete documents from finalized index".to_string(),
            ));
        }

        // Vectors no longer carry metadata; field-based deletion is not supported.
        // Use delete_document(doc_id) for document-level deletion.
        Ok(0)
    }

    fn rollback(&mut self) -> Result<()> {
        // Clear pending vectors and reset state
        self.vectors.clear();
        self.buffered_ids.clear();
        self.is_finalized = false;
        self.next_vec_id = 0;
        Ok(())
    }

    fn pending_docs(&self) -> u64 {
        if self.is_finalized {
            0
        } else {
            self.vectors.len() as u64
        }
    }

    fn close(&mut self) -> Result<()> {
        // Clear all data and mark as closed
        self.vectors.clear();
        self.buffered_ids.clear();
        self.is_finalized = true;
        Ok(())
    }

    fn is_closed(&self) -> bool {
        // Consider closed if finalized and no pending vectors
        self.is_finalized && self.vectors.is_empty()
    }

    fn build_reader(&self) -> Result<Arc<dyn crate::vector::reader::VectorIndexReader>> {
        use crate::vector::index::flat::reader::FlatVectorIndexReader;

        let storage = self.storage.as_ref().ok_or_else(|| {
            LaurusError::InvalidOperation("Cannot build reader: storage not configured".to_string())
        })?;

        let reader = FlatVectorIndexReader::load(
            storage.clone(),
            &self.path,
            self.index_config.distance_metric,
        )?;

        Ok(Arc::new(reader))
    }
}

impl FlatIndexWriter {
    /// Write a segment of vectors that are not in a writer's buffer (Issue
    /// #2076).
    ///
    /// # Arguments
    ///
    /// * `storage` - Where to write the segment.
    /// * `path` - Its name, without an extension.
    /// * `config` - The config of the field.
    /// * `rows` - Its vectors, one per document and field, normalized if the
    ///   config says so.
    ///
    /// # Errors
    ///
    /// Returns an error if a Flat index does not support the quantizer of
    /// the field, there are more rows than a `u32` can count, or the storage
    /// fails.
    pub(crate) fn write_rows(
        storage: &dyn Storage,
        path: &str,
        config: &FlatIndexConfig,
        mut rows: Vec<Row<'_>>,
    ) -> Result<()> {
        rows.sort_by(|a, b| (a.doc_id, a.field).cmp(&(b.doc_id, b.field)));
        Self::write_segment(storage, path, config, &rows)
    }

    /// Write a segment, and its f32 sidecar if the field has one.
    ///
    /// # Arguments
    ///
    /// * `storage` - Where to write it.
    /// * `path` - Its name, without an extension.
    /// * `config` - The config of the field.
    /// * `rows` - Its vectors, in the order to write them in.
    ///
    /// # Errors
    ///
    /// Returns an error if a Flat index does not support the quantizer of
    /// the field, there are more rows than a `u32` can count, or the storage
    /// fails.
    fn write_segment(
        storage: &dyn Storage,
        path: &str,
        config: &FlatIndexConfig,
        rows: &[Row<'_>],
    ) -> Result<()> {
        use std::io::Write;

        // Field definitions reject this (Issue #1457); refuse here as well so
        // a config built directly cannot store int8 under a PQ quantizer.
        if let Some(reason) =
            quantizer_support_error(VectorIndexKind::Flat, config.quantization_method)
        {
            return Err(LaurusError::InvalidOperation(reason));
        }

        // Write to a temp file and atomically rename into place (Issue #889,
        // matching HNSW's #784 pattern) so a crash mid-write leaves the
        // previously committed `.flat` intact instead of a truncated,
        // unreadable segment.
        let file_name = format!("{path}.flat");
        let tmp_name = format!("{path}.flat.tmp");
        let mut output = storage.create_output(&tmp_name)?;

        // Write metadata
        let vector_count: u32 = rows.len().try_into().map_err(|_| {
            LaurusError::InvalidOperation(format!("Vector count {} exceeds u32::MAX", rows.len()))
        })?;
        output.write_all(&vector_count.to_le_bytes())?;
        output.write_all(&(config.dimension as u32).to_le_bytes())?;

        // Per-segment field-name dictionary (Issue #633): ids assigned in
        // first-appearance order over the exact emission order below.
        let (field_dict, field_ids) = build_field_dict(rows.iter().map(|row| row.field))?;
        let dimension = config.dimension;

        if config.quantization_method == QuantizationMethod::Float16 {
            // Issue #623: nothing to train; each record is the binary16 row.
            VectorSegmentHeader::float16()
                .with_field_dict(field_dict)
                .write_to(&mut output)?;
            let mut scratch = Vec::with_capacity(f16_row_size(dimension));
            for row in rows {
                output.write_all(&row.doc_id.to_le_bytes())?;
                output.write_all(&field_ids[row.field].to_le_bytes())?;
                write_f16_row(&mut output, dimension, row.values, &mut scratch)?;
            }
        } else {
            // Issue #481 Stage 1, Step 7: train per-segment SQ params on
            // the f32 vectors and emit the LVS1 quantized format. Empty
            // segments fall back to neutral (0.0, 1.0) params so the
            // header is still emitted (test_put_document_* exercise this
            // path). Only Scalar8Bit reaches here: PQ was refused above.
            //
            // Issue #1151: quantizes and writes each record immediately as
            // the segment is walked, instead of collecting a
            // `Vec<QuantizedRecord>` (one heap allocation per vector) up
            // front just to zip it back with this same iteration order.
            let params = train_quant_params_or_neutral(rows.iter().map(|row| row.values))?;
            VectorSegmentHeader::scalar_8bit(params)
                .with_version(VERSION_FIELD_DICT)
                .with_field_dict(field_dict)
                .write_to(&mut output)?;

            // Write vectors with dictionary field ids and quantized records.
            let mut scratch = Vec::with_capacity(dimension);
            for row in rows {
                output.write_all(&row.doc_id.to_le_bytes())?;
                output.write_all(&field_ids[row.field].to_le_bytes())?;

                // Write quantized payload (dim int8 + sum_q + norm_q).
                let meta = quantize_into(&params, dimension, row.values, &mut scratch)?;
                write_quantized_record(&mut output, &scratch, meta)?;
            }
        }

        // Close with an fsync BEFORE the rename (mirrors HNSW's #882 review
        // fix): a flush alone leaves the content in the page cache, so a
        // power loss could surface a published-but-hollow segment file.
        output.close()?;
        storage.rename_file(&tmp_name, &file_name)?;

        // Stage 2 (Issue #481, extended to Flat by #650 PR-2 / #932): emit
        // the optional LRS1 rerank sidecar alongside the main int8 segment.
        // The payload follows `rows` — the exact record emission
        // order above — so the reader's (sidecar position) -> (record
        // position) mapping is the identity, mirroring HNSW.
        if let Some(rerank_kind) = config.rerank_storage {
            let sidecar_name = format!("{}.f32", file_name);
            let sidecar_tmp = format!("{}.f32.tmp", file_name);
            let mut sidecar_out = storage.create_output(&sidecar_tmp)?;
            write_sidecar_streaming(
                &mut sidecar_out,
                rerank_kind,
                config.dimension as u32,
                rows.iter().map(|row| row.values),
            )?;
            // Close with an fsync BEFORE the rename, same as the main
            // segment file above (Issue #1348): a flush alone leaves the
            // content in the page cache, so a power loss could surface a
            // published-but-hollow sidecar.
            sidecar_out.close()?;
            storage.rename_file(&sidecar_tmp, &sidecar_name)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

    fn config() -> FlatIndexConfig {
        FlatIndexConfig {
            dimension: 2,
            normalize_vectors: false,
            ..Default::default()
        }
    }

    fn writer() -> FlatIndexWriter {
        FlatIndexWriter::new(config(), VectorIndexWriterConfig::default(), "test").unwrap()
    }

    fn vector(doc_id: u64, x: f32) -> (u64, String, Vector) {
        (doc_id, "v".to_string(), Vector::new(vec![x, 1.0]))
    }

    /// (doc id, first component) of every buffered vector, in buffer order.
    fn buffered(writer: &FlatIndexWriter) -> Vec<(u64, f32)> {
        writer
            .vectors
            .iter()
            .map(|(id, _, v)| (*id, v.data[0]))
            .collect()
    }

    /// `buffered_ids` must name exactly the doc ids in `vectors`.
    fn assert_ids_in_step(writer: &FlatIndexWriter) {
        let expected: HashSet<u64> = writer.vectors.iter().map(|(id, _, _)| *id).collect();
        assert_eq!(writer.buffered_ids, expected);
    }

    /// Issue #1457: a PQ config is refused instead of being written as
    /// Scalar8Bit, and nothing is left in storage.
    #[test]
    fn write_refuses_product_quantization() {
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = FlatIndexConfig {
            quantization_method: QuantizationMethod::ProductQuantization { subvector_count: 1 },
            ..config()
        };
        let mut writer = FlatIndexWriter::with_storage(
            config,
            VectorIndexWriterConfig::default(),
            "test",
            storage.clone(),
        )
        .unwrap();
        writer
            .add_vectors(vec![vector(1, 1.0), vector(2, 2.0)])
            .unwrap();
        writer.finalize().unwrap();

        let err = writer.write().unwrap_err();
        assert!(
            matches!(&err, LaurusError::InvalidOperation(m)
                if m.starts_with("Flat does not support quantizer ProductQuantization")),
            "unexpected error: {err:?}"
        );
        assert!(!storage.file_exists("test.flat"));
        assert!(!storage.file_exists("test.flat.tmp"));
    }

    #[test]
    fn delete_removes_a_vector_added_by_add_vectors() {
        let mut writer = writer();
        writer
            .add_vectors(vec![vector(1, 1.0), vector(2, 2.0), vector(3, 3.0)])
            .unwrap();
        writer.delete_document(2).unwrap();
        assert_eq!(buffered(&writer), vec![(1, 1.0), (3, 3.0)]);
        assert_ids_in_step(&writer);
    }

    #[test]
    fn delete_removes_a_vector_added_by_build() {
        let mut writer = writer();
        writer.build(vec![vector(1, 1.0), vector(2, 2.0)]).unwrap();
        writer.delete_document(1).unwrap();
        assert_eq!(buffered(&writer), vec![(2, 2.0)]);
        assert_ids_in_step(&writer);
    }

    #[test]
    fn delete_removes_a_vector_loaded_from_storage() {
        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let mut writer = FlatIndexWriter::with_storage(
            config(),
            VectorIndexWriterConfig::default(),
            "test",
            storage.clone(),
        )
        .unwrap();
        writer
            .add_vectors(vec![vector(1, 1.0), vector(2, 2.0)])
            .unwrap();
        writer.finalize().unwrap();
        writer.write().unwrap();

        let mut loaded = FlatIndexWriter::load(
            config(),
            VectorIndexWriterConfig::default(),
            storage,
            "test",
        )
        .unwrap();
        assert_ids_in_step(&loaded);
        loaded.delete_document(1).unwrap();
        let ids: Vec<u64> = loaded.vectors.iter().map(|(id, _, _)| *id).collect();
        assert_eq!(ids, vec![2]);
        assert_ids_in_step(&loaded);
    }

    /// `add_vectors` buffers the vectors before it checks the memory limit,
    /// so a vector stays buffered after the error and a delete must still
    /// find it.
    #[test]
    fn delete_removes_a_vector_buffered_before_a_memory_limit_error() {
        let writer_config = VectorIndexWriterConfig {
            memory_limit: Some(1),
            ..Default::default()
        };
        let mut writer = FlatIndexWriter::new(config(), writer_config, "test").unwrap();
        assert!(writer.add_vectors(vec![vector(1, 1.0)]).is_err());
        assert_eq!(buffered(&writer), vec![(1, 1.0)]);
        writer.delete_document(1).unwrap();
        assert!(writer.vectors.is_empty());
        assert_ids_in_step(&writer);
    }

    #[test]
    fn deleting_an_unbuffered_id_unfinalizes_the_writer() {
        let mut writer = writer();
        writer.add_vectors(vec![vector(1, 1.0)]).unwrap();
        writer.finalize().unwrap();
        writer.delete_document(99).unwrap();
        assert!(!writer.is_finalized);
        assert_eq!(writer.pending_docs(), 1);
    }

    /// The store's upsert (delete, then add) on a buffered document leaves
    /// one copy, the latest, and keeps the other documents in order.
    #[test]
    fn reput_of_a_buffered_vector_keeps_only_the_latest_copy() {
        let mut writer = writer();
        writer
            .add_vectors(vec![vector(1, 1.0), vector(2, 2.0), vector(3, 3.0)])
            .unwrap();
        writer.delete_document(2).unwrap();
        writer.add_vectors(vec![vector(2, 20.0)]).unwrap();
        assert_eq!(buffered(&writer), vec![(1, 1.0), (3, 3.0), (2, 20.0)]);
        assert_ids_in_step(&writer);

        writer.finalize().unwrap();
        assert_eq!(buffered(&writer), vec![(1, 1.0), (2, 20.0), (3, 3.0)]);
        assert_ids_in_step(&writer);
    }

    #[test]
    fn buffered_ids_follow_build_rollback_and_close() {
        let mut writer = writer();
        writer
            .add_vectors(vec![vector(1, 1.0), vector(2, 2.0)])
            .unwrap();
        writer.build(vec![vector(3, 3.0)]).unwrap();
        assert_ids_in_step(&writer);
        writer.rollback().unwrap();
        assert_ids_in_step(&writer);
        writer.add_vectors(vec![vector(4, 4.0)]).unwrap();
        writer.close().unwrap();
        assert_ids_in_step(&writer);
    }
}
