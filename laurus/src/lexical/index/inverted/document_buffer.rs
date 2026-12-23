//! A lexical writer's buffered documents, as one value that can write itself
//! as a segment (Issue #2057).
//!
//! The writer adds documents to a [`DocumentBuffer`] and removes them until
//! it is full. From then on the buffer does not change: writing it needs
//! only a storage and the writer's configuration, not the writer, so that it
//! can happen on another thread while the writer fills the next buffer
//! ([`SegmentWrite`](super::segment_write::SegmentWrite)). A merge replays
//! its sources into a writer's buffer and writes it the same way.

use std::collections::BTreeMap;

use ahash::{AHashMap, AHashSet};

use crate::error::{LaurusError, Result};
use crate::lexical::core::analyzed::{AnalyzedDocument, AnalyzedTerm, BufferedDocument};
use crate::lexical::index::inverted::core::posting_blocks::{EncodeScratch, PostingColumns};
use crate::lexical::index::inverted::point_columns::{PointColumn, PointColumns};
use crate::lexical::index::inverted::posting_buffer::{MAX_ENTRIES, PostingBuffer};
use crate::lexical::index::inverted::writer::InvertedIndexWriterConfig;
use crate::lexical::index::structures::bkd_tree::BKDWriter;
use crate::lexical::index::structures::dictionary::{
    BLOCK_SIZE, BlockMax, TermDictionaryBuilder, TermInfo,
};
use crate::lexical::index::structures::doc_id_set::{DOC_ID_SET_SUFFIX, write_doc_id_set};
use crate::lexical::index::structures::doc_values;
use crate::lexical::index::structures::highlight_offsets::{
    HIGHLIGHT_OFFSETS_SUFFIX, HighlightOffsetsBuilder,
};
use crate::lexical::index::structures::norms::{NormsBuilder, TermTotals};
use crate::lexical::index::structures::readings::{READINGS_SUFFIX, ReadingCounts};
use crate::storage::Storage;
use crate::storage::structured::StructWriter;

/// What the postings of a written segment came to.
#[derive(Debug, Default)]
pub(crate) struct WrittenPostings {
    /// Each field's term totals (Issue #2004), for the segment's `.norms`.
    pub(crate) term_totals: BTreeMap<String, TermTotals>,
    /// Terms with a posting.
    pub(crate) terms: u64,
    /// Postings left out, as their entries were removed.
    pub(crate) removed_postings: u64,
}

/// The documents a writer added since its last flush. See the
/// [module docs](self).
#[derive(Debug, Default)]
pub(crate) struct DocumentBuffer {
    /// The buffered documents' postings, each tagged with its entry's
    /// [`BufferedDocument::seq`] (Issue #2055). Like [`Self::point_columns`],
    /// also holds those of entries removed since the buffer was made,
    /// which the `_id` lookups and the flush skip.
    pub(crate) postings: PostingBuffer,

    /// The documents with their assigned doc IDs. Their analyzed terms
    /// are already in [`Self::postings`] and are not kept here (Issue
    /// #1168). Sorted by [`BufferedDocument::seq`]: an entry is only ever
    /// appended, and removing one keeps the others' order.
    pub(crate) docs: Vec<(u64, BufferedDocument)>,
    /// Running estimate of the heap `docs` occupies (#557).
    ///
    /// Maintained incrementally because the writer consults it on every
    /// document; walking the buffer instead would make ingestion quadratic.
    docs_bytes: usize,

    /// Membership index of the doc IDs currently in [`Self::docs`].
    ///
    /// Kept perfectly in sync with `docs` so [`Self::remove`] can answer
    /// "is this id buffered?" in O(1). Without it the upsert path scanned the
    /// whole buffer on every call — `O(N)` per upsert, `O(N²)` over an
    /// `add × N` ingest, since newly assigned doc IDs are never already
    /// buffered yet still paid the full scan (Issue #570).
    doc_ids: AHashSet<u64>,

    /// The buffered documents' BKD points, as per-field columns (Issue
    /// #1165), each tagged with its entry's [`BufferedDocument::seq`]. Also
    /// holds the points of entries removed since the buffer was made:
    /// removing an entry leaves its points in place, and the write skips them
    /// because the entry has no doc id in [`Self::entry_doc_ids`] any more.
    point_columns: PointColumns,

    /// The reading counts of the segment being buffered (Issue #2019), of
    /// every field that records readings, added up as documents arrive and
    /// as a merge adds its sources' counts. Kept for the whole segment
    /// rather than per document, so the buffer grows with the fields'
    /// vocabulary, not with the documents.
    pub(crate) reading_counts: ReadingCounts,

    /// The doc id of each entry buffered since the buffer was made,
    /// by its [`BufferedDocument::seq`], and `None` for one removed since, or
    /// refused part way. The postings and points of an entry are those of the
    /// document it gives here (Issue #2055).
    pub(crate) entry_doc_ids: Vec<Option<u64>>,
}

impl DocumentBuffer {
    /// Add a document, whatever version of `doc_id` the buffer holds.
    ///
    /// # Arguments
    ///
    /// * `doc_id` - The document's id.
    /// * `analyzed_doc` - The analyzed document.
    /// * `config` - Which fields store term positions.
    ///
    /// # Errors
    ///
    /// Returns an error if the buffer cannot number or address more. The
    /// document is then not in the buffer.
    pub(crate) fn push(
        &mut self,
        doc_id: u64,
        analyzed_doc: AnalyzedDocument,
        config: &InvertedIndexWriterConfig,
    ) -> Result<()> {
        // Checked before anything changes, so a writer that has buffered
        // `MAX_ENTRIES` entries since its last flush rejects the document
        // whole. Unreachable in practice: that many entries would need tens
        // of gigabytes of buffer, even with every document removed again.
        let seq = self.entry_doc_ids.len() as u32;
        if seq >= MAX_ENTRIES {
            return Err(LaurusError::index(format!(
                "Writer buffered {MAX_ENTRIES} entries since its last flush; \
                 flush before adding more"
            )));
        }

        // Destructured in full so a new `AnalyzedDocument` field cannot be
        // silently dropped here: it must be either indexed or buffered.
        let AnalyzedDocument {
            field_terms,
            stored_fields,
            field_lengths,
            point_values,
            highlight_tokens,
            term_readings,
        } = analyzed_doc;

        // Without a doc id until it is buffered: the postings may fail part
        // way, and the lookups and the flush then skip what they left.
        self.entry_doc_ids.push(None);

        // The postings are the only consumer of the analyzed terms, so they
        // are dropped once indexed rather than buffered too (Issue #1168).
        self.push_postings(seq, &field_terms, config)?;
        drop(field_terms);

        // Points go to the per-field columns, tagged with this entry's
        // sequence number (Issue #1165). Nothing fallible runs between here
        // and the push below, so the columns never hold points of an entry
        // that was not buffered.
        for (field, points) in point_values {
            self.point_columns.append(field, seq, points);
        }

        // The readings go to the segment's counts (Issue #2019). A version
        // of the document removed before the flush keeps its counts, as a
        // deleted document does in a merge, if the flush writes a segment.
        for (field, readings) in &term_readings {
            self.reading_counts.add_document(field, readings);
        }

        // Buffer the rest with the assigned ID
        let buffered = BufferedDocument {
            stored_fields,
            field_lengths,
            highlight_tokens,
            seq,
        };
        self.docs_bytes = self
            .docs_bytes
            .saturating_add(Self::estimate_document_size(&buffered));
        self.docs.push((doc_id, buffered));
        self.doc_ids.insert(doc_id);
        self.entry_doc_ids[seq as usize] = Some(doc_id);

        Ok(())
    }

    /// Add the analyzed terms of the entry numbered `seq` to the buffered
    /// postings.
    ///
    /// `field_terms` holds one [`AnalyzedTerm`] per occurrence, which
    /// [`PostingBuffer::add`] counts: an occurrence's own frequency is a
    /// running count, except that of a term with a single occurrence and no
    /// position, which a segment merge's replay uses to pass a whole posting's
    /// frequency (Issue #1234).
    ///
    /// # Errors
    ///
    /// Returns an error when the buffer cannot address more postings.
    fn push_postings(
        &mut self,
        seq: u32,
        field_terms: &AHashMap<String, Vec<AnalyzedTerm>>,
        config: &InvertedIndexWriterConfig,
    ) -> Result<()> {
        let postings = &mut self.postings;
        let docs = &self.entry_doc_ids;
        field_terms.iter().try_for_each(|(field, terms)| {
            let store_positions = config.stores_term_positions(field);
            terms.iter().try_for_each(|term| {
                let position = store_positions.then_some(term.position);
                postings.add(field, &term.term, seq, position, term.frequency, docs)
            })
        })
    }

    /// Remove the document with the given ID, if the buffer holds it.
    ///
    /// Its postings and points stay where they are, tagged with an entry
    /// that is gone: the lookups and the write skip them.
    ///
    /// # Returns
    ///
    /// Whether the buffer held it.
    pub(crate) fn remove(&mut self, doc_id: u64) -> bool {
        // O(1) membership probe. Newly assigned doc IDs (the common `add`
        // case) are never already buffered, so this returns early and skips
        // the full-buffer scan below — turning the per-upsert
        // cost from O(N) into O(1) and the `add × N` ingest from O(N²) into
        // O(N) (Issue #570). `remove` also drops the id, keeping the set in
        // sync with the `retain` that follows.
        if !self.doc_ids.remove(&doc_id) {
            return false;
        }

        // Drop the removed documents' footprint from the running total
        // before they go (#557). Summed over every match, because `retain`
        // below removes all of them, and computed first so the immutable
        // borrow ends before `docs_bytes` is written.
        let mut removed_bytes = 0;
        for (_, doc) in self.docs.iter().filter(|(id, _)| *id == doc_id) {
            removed_bytes += Self::estimate_document_size(doc);
            self.entry_doc_ids[doc.seq as usize] = None;
        }
        self.docs_bytes = self.docs_bytes.saturating_sub(removed_bytes);
        self.docs.retain(|(id, _)| *id != doc_id);

        true
    }

    /// Whether no document is in the buffer. It may still hold what removed
    /// ones left.
    pub(crate) fn is_empty(&self) -> bool {
        self.docs.is_empty()
    }

    /// Doc-ID range `(min, max)` of the documents, `(0, 0)` when there are
    /// none.
    pub(crate) fn doc_id_range(&self) -> (u64, u64) {
        let min_id = self.docs.iter().map(|(id, _)| *id).min().unwrap_or(0);
        let max_id = self.docs.iter().map(|(id, _)| *id).max().unwrap_or(0);
        (min_id, max_id)
    }

    /// The ids of the documents that hold the term `field:term`, in ascending
    /// order.
    pub(crate) fn doc_ids_by_term(&self, field: &str, term: &str) -> Vec<u64> {
        self.postings.doc_ids(field, term, &self.entry_doc_ids)
    }

    /// The estimated memory the buffer takes.
    ///
    /// None of the parts walks the buffered documents or postings: this runs
    /// for every document, so doing so would make
    /// ingestion quadratic. The buffered-document part is a running total
    /// maintained by [`Self::push`] and [`Self::remove`]. The
    /// posting buffer counts its own heap (Issue #1168): postings grow with
    /// every term occurrence, not with the vocabulary, so a per-distinct-term
    /// constant undercounts long text by a wide margin. The point columns
    /// are summed from their capacities, one step per point field (Issue
    /// #1165). Postings and points of removed documents stay counted,
    /// because their memory is not returned before the buffer is dropped.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.docs_bytes
            + self.entry_doc_ids.capacity() * std::mem::size_of::<Option<u64>>()
            + self.postings.heap_bytes()
            + self.point_columns.heap_bytes()
    }

    /// Estimate the heap a [`BufferedDocument`] occupies while buffered.
    ///
    /// Deliberately an estimate, not an exact accounting: it exists to keep
    /// `max_buffer_memory` proportional to what a document actually costs, so
    /// stored-payload-heavy documents cannot slip past the flush budget
    /// (#557). Stored values scale with document content; field lengths and
    /// the buffer entry itself are a fixed cost per field and per document.
    /// Analyzed terms and BKD points are not buffered per document (Issues
    /// #1168, #1165): the posting buffer and the point columns count their
    /// own heap instead (see [`Self::heap_bytes`]).
    pub(crate) fn estimate_document_size(doc: &BufferedDocument) -> usize {
        /// Per-field overhead: the name plus its slot in each of the maps.
        const FIELD_OVERHEAD: usize = 64;

        let mut bytes = std::mem::size_of::<(u64, BufferedDocument)>();

        for name in doc.field_lengths.keys() {
            bytes += FIELD_OVERHEAD + name.len();
        }

        for (name, value) in &doc.stored_fields {
            bytes += FIELD_OVERHEAD + name.len() + Self::estimate_value_size(value);
        }

        // The `.hlo` records (Issue #596) stay buffered until the flush too.
        for (name, record) in &doc.highlight_tokens {
            bytes += FIELD_OVERHEAD + name.len() + record.capacity();
        }

        bytes
    }

    /// Estimate the heap a stored [`DataValue`](crate::data::DataValue)
    /// occupies.
    fn estimate_value_size(value: &crate::data::DataValue) -> usize {
        use crate::data::DataValue;

        let inline = std::mem::size_of::<DataValue>();
        let heap = match value {
            DataValue::Text(s) => s.len(),
            DataValue::Bytes(b, mime) => b.len() + mime.as_ref().map_or(0, String::len),
            DataValue::Vector(v) => v.len() * std::mem::size_of::<f32>(),
            DataValue::Int64Array(v) => v.len() * std::mem::size_of::<i64>(),
            DataValue::Float64Array(v) => v.len() * std::mem::size_of::<f64>(),
            DataValue::GeoArray(v) => v.len() * std::mem::size_of::<crate::data::GeoPoint>(),
            DataValue::GeoEcefArray(v) => {
                v.len() * std::mem::size_of::<crate::data::GeoEcefPoint>()
            }
            DataValue::DateTimeArray(v) => {
                v.len() * std::mem::size_of::<chrono::DateTime<chrono::Utc>>()
            }
            DataValue::BoolArray(v) => v.len(),
            DataValue::TextArray(v) => {
                v.iter().map(String::len).sum::<usize>() + v.len() * std::mem::size_of::<String>()
            }
            DataValue::BytesArray(v) => {
                v.iter()
                    .map(|(data, mime)| data.len() + mime.as_ref().map_or(0, String::len))
                    .sum::<usize>()
                    + v.len() * std::mem::size_of::<(Vec<u8>, Option<String>)>()
            }
            DataValue::VectorArray(v) => {
                v.iter()
                    .map(|vector| vector.len() * std::mem::size_of::<f32>())
                    .sum::<usize>()
                    + v.len() * std::mem::size_of::<Vec<f32>>()
            }
            // The remaining variants are fixed-size and already covered by
            // `size_of::<DataValue>()`.
            _ => 0,
        };
        inline + heap
    }

    /// Whether a stored value is worth a DocValues column (#1047).
    ///
    /// DocValues serves sorting and faceting only, and both fall back to
    /// reading the stored document when a column is absent
    /// ([`TopFieldCollector::get_field_value`], `FacetCollector::collect_doc`)
    /// — so excluding a value from DocValues costs a stored-document decode
    /// per hit, not correctness (#1053). `Vector` values genuinely have no
    /// ordering ([`sort_type_rank`] gives every `Vector` the same rank, so
    /// they always compare as ties regardless of where the value comes
    /// from); `Bytes` *does* order lexicographically (`compare_sort_key`'s
    /// explicit `Bytes` arm) but is excluded anyway, purely because copying
    /// it into a second on-disk structure doubles what the segment writes
    /// for no benefit — a thumbnail or a small blob is often the largest
    /// value in the document, and the stored-document fallback already
    /// recovers correct ordering when one is needed.
    ///
    /// [`sort_type_rank`]: crate::lexical::query::collector
    /// [`TopFieldCollector::get_field_value`]: crate::lexical::query::collector::TopFieldCollector
    pub(crate) fn is_doc_values_candidate(value: &crate::data::DataValue) -> bool {
        !matches!(
            value,
            crate::data::DataValue::Bytes(_, _)
                | crate::data::DataValue::Vector(_)
                | crate::data::DataValue::VectorArray(_)
        )
    }

    /// Check that the documents can form a segment, as far as that depends on
    /// them: the points of each field have one dimensionality, and the doc ids
    /// of those with terms fit in a posting list. A writer checks this while
    /// it can still remove the document at fault.
    ///
    /// # Errors
    ///
    /// Returns the error that writing the segment would.
    pub(crate) fn check_writable(&self) -> Result<()> {
        self.live_point_columns()?;
        let (_, max_id) = self.doc_id_range();
        if max_id > u64::from(u32::MAX) {
            // Only the postings tell which documents have terms.
            let (mut words, mut postings) = (Vec::new(), PostingColumns::default());
            for term in self.postings.sorted_terms() {
                self.postings
                    .gather(&term, &self.entry_doc_ids, &mut words, &mut postings)?;
            }
        }
        Ok(())
    }

    /// The point columns that hold a point of a document in the buffer.
    fn live_point_columns(&self) -> Result<Vec<(&str, &PointColumn)>> {
        self.point_columns
            .flush_columns(|seq| self.entry_doc_ids[seq as usize].is_some())
    }

    /// Write every file of a segment holding the buffer's documents.
    ///
    /// Shared by the writer's flushes and by merges (Issue #753), so both
    /// produce an identical, complete, typed segment. Changes nothing in the
    /// buffer, so a write that failed can be made again.
    ///
    /// # Arguments
    ///
    /// * `storage` - Where the files go.
    /// * `config` - The layout, and which fields have DocValues.
    /// * `segment_name` - Name the segment's files are written under.
    ///
    /// # Returns
    ///
    /// The written file paths, and what the postings came to.
    ///
    /// # Errors
    ///
    /// Returns an error if a file cannot be written, or if the documents
    /// cannot form a segment ([`Self::check_writable`]).
    pub(crate) fn write_segment(
        &self,
        storage: &dyn Storage,
        config: &InvertedIndexWriterConfig,
        segment_name: &str,
    ) -> Result<(Vec<String>, WrittenPostings)> {
        // Which entries' points to write: those still buffered. Worked out
        // before anything is created, together with the column list, which
        // fails on a field whose live points have two dimensionalities and
        // so must not leave a partial segment behind.
        let point_columns = self.live_point_columns()?;
        // Data files only (#1024): a segment becomes discoverable through
        // the manifest at publication, never through its files — which is
        // also what makes a crash mid-write harmless (the sweep reclaims
        // unreferenced files at the next open).
        //
        // The same orchestration serves both layouts (#554): loose files
        // (one create per part) or one compound container (`.cfs` — one
        // create, one fsync). The parts themselves cannot tell the
        // difference: the sink hands them a `StorageOutput` either way.
        let mut sink = if config.use_compound {
            PartSink::Compound(super::compound::CompoundSegmentWriter::create(
                storage,
                segment_name,
            )?)
        } else {
            PartSink::Loose {
                storage,
                segment_name: segment_name.to_string(),
                paths: Vec::new(),
            }
        };
        // Built once and shared by `write_inverted_index` (BM25 score-bound
        // precomputation) and `write_norms` (the `.norms` part itself) —
        // #555 Phase 3. A single instance is what guarantees the two agree
        // on the same decoded (quantised-then-decoded) length; two
        // independent traversals of the documents (as `.lens`/`.fstats`
        // did) is how the score bound and the on-disk length could
        // silently diverge once quantisation was introduced.
        let mut norms = NormsBuilder::from_buffered(&self.docs);
        let mut written = self.write_inverted_index(&mut sink, &norms)?;
        // Each field's term totals, counted as the dictionary was written,
        // go in `.norms` (Issue #2004).
        norms.set_term_totals(std::mem::take(&mut written.term_totals));
        self.write_stored_documents(&mut sink)?;
        // `.lens`/`.fstats` are no longer written (#555 Phase 5); `.norms`
        // is the sole field-length/statistics source. A segment that still
        // carries `.lens`/`.fstats` instead is refused with a rebuild error
        // (#1121).
        self.write_norms(&mut sink, &norms)?;
        // The same sorted, deduplicated ids the `.norms` slot map records.
        self.write_doc_ids(&mut sink, norms.doc_ids())?;
        self.write_doc_values(&mut sink, config)?;
        self.write_bkd_trees(&mut sink, &point_columns)?;
        self.write_highlight_offsets(&mut sink, norms.doc_ids())?;
        self.write_readings(&mut sink)?;
        Ok((sink.finish()?, written))
    }

    /// Write the `.post` and `.dict` parts, the terms by their keys and each
    /// term's postings by doc id, leaving out those of removed entries.
    ///
    /// # Arguments
    ///
    /// * `sink` - The segment being written.
    /// * `norms` - The field lengths the score bounds are computed from.
    fn write_inverted_index(
        &self,
        sink: &mut PartSink<'_>,
        norms: &NormsBuilder,
    ) -> Result<WrittenPostings> {
        // Write posting lists
        let posting_output = sink.part("post")?;
        let mut posting_writer = StructWriter::new(posting_output);

        let mut term_dict_builder = TermDictionaryBuilder::new();
        let mut written = WrittenPostings::default();

        // Reused from term to term.
        let mut words = Vec::new();
        let mut postings = PostingColumns::default();
        let mut scratch = EncodeScratch::default();
        let mut encoded = Vec::new();
        for term in self.postings.sorted_terms() {
            written.removed_postings +=
                self.postings
                    .gather(&term, &self.entry_doc_ids, &mut words, &mut postings)?;
            if postings.doc_ids().is_empty() {
                // Only removed entries held the term.
                continue;
            }
            written.terms += 1;
            let start_offset = posting_writer.position();

            // Write posting list in format v5, whose blocks a reader
            // decodes one at a time (Issue #589). Every posting here has
            // the default weight, which v5 does not store (#553). The
            // `.dict` records version 5.
            encoded.clear();
            postings.encode_v5(term.key, &mut encoded, &mut scratch);
            posting_writer.write_raw(&encoded)?;

            let length = posting_writer.position() - start_offset;
            let total_frequency = postings.total_frequency();

            // The term's field for its totals (Issue #2004): the longest
            // field name with lengths that the key starts with, since a
            // field name may hold `:`. A field with no lengths has no
            // `.norms` column to keep totals in.
            if let Some(field_name) = norms.field_of_term_key(term.key) {
                match written.term_totals.get_mut(field_name) {
                    Some(totals) => totals.add_term(total_frequency),
                    None => {
                        let mut totals = TermTotals::default();
                        totals.add_term(total_frequency);
                        written.term_totals.insert(field_name.to_string(), totals);
                    }
                }
            }
            // The internal term key is `"<field>:<term>"`; split on
            // the first `:` to recover the field name. Terms that
            // somehow lack a field prefix get a `0.0` factor and
            // the BM25 scorer will fall back to the loose bound.
            let (max_score_factor, block_max) = match term.key.split_once(':') {
                Some((field_name, _)) => Self::score_bounds(&postings, field_name, norms),
                None => (0.0_f32, Vec::new()),
            };

            // Add to term dictionary
            let term_info = TermInfo::with_block_max(
                start_offset,
                length,
                postings.doc_ids().len() as u64,
                total_frequency,
                max_score_factor,
                block_max,
            );
            term_dict_builder.add_term(term.key.to_string(), term_info);
        }

        posting_writer.close()?;
        sink.seal()?;

        // Write term dictionary
        let dict_output = sink.part("dict")?;
        let mut dict_writer = StructWriter::new(dict_output);

        let term_dict = term_dict_builder.build()?;
        term_dict.write_to_storage(&mut dict_writer)?;
        dict_writer.close()?;
        sink.seal()?;

        Ok(written)
    }

    /// The tightest upper bounds of the BM25 TF component over a term's
    /// postings, with the default parameters `k1 = 1.2` and `b = 0.75` and
    /// the segment's average length of the field: one for the whole term
    /// (#403 PR-B2), and one for each block of [`BLOCK_SIZE`] postings, for
    /// block-max pruning (#403 PR-C).
    ///
    /// A bound is the maximum of
    /// `(tf · (k1 + 1)) / (tf + k1 · (1 - b + b · (L / avg_L)))`
    /// over the postings. `L` is the decoded length
    /// ([`NormsBuilder::decoded_length`]), the same quantised-then-decoded
    /// value the reader will substitute back in at search time (#555), not
    /// the exact length, so this stays a true upper bound once `.norms` is
    /// what the reader consults.
    pub(crate) fn score_bounds(
        postings: &PostingColumns,
        field_name: &str,
        norms: &NormsBuilder,
    ) -> (f32, Vec<BlockMax>) {
        const K1: f32 = 1.2;
        const B: f32 = 0.75;

        let avg_field_length = norms.avg_length_f32(field_name);
        let factor = |doc_id: u32, frequency: u32| {
            let tf = frequency as f32;
            if tf == 0.0 {
                return 0.0;
            }
            let field_len = norms
                .decoded_length(u64::from(doc_id), field_name)
                .unwrap_or(0) as f32;
            let len_ratio = if avg_field_length > 0.0 {
                field_len / avg_field_length
            } else {
                1.0
            };
            let denom = tf + K1 * (1.0 - B + B * len_ratio);
            if denom == 0.0 {
                return 0.0;
            }
            (tf * (K1 + 1.0)) / denom
        };

        let blocks: Vec<BlockMax> = postings
            .doc_ids()
            .chunks(BLOCK_SIZE)
            .zip(postings.frequencies().chunks(BLOCK_SIZE))
            .map(|(doc_ids, frequencies)| BlockMax {
                last_doc_id: u64::from(doc_ids[doc_ids.len() - 1]),
                max_factor: doc_ids
                    .iter()
                    .zip(frequencies)
                    .map(|(&doc_id, &frequency)| factor(doc_id, frequency))
                    .fold(0.0, f32::max),
            })
            .collect();
        let term = blocks.iter().map(|b| b.max_factor).fold(0.0, f32::max);
        (term, blocks)
    }

    /// Write stored documents to storage, chunked and LZ4-compressed
    /// (Issue #548). See
    /// [`crate::lexical::index::structures::stored_fields`] for the format.
    fn write_stored_documents(&self, sink: &mut PartSink<'_>) -> Result<()> {
        let stored_output = sink.part("docs")?;
        let mut stored_writer = StructWriter::new(stored_output);
        crate::lexical::index::structures::stored_fields::StoredFieldsWriter::write_to(
            &mut stored_writer,
            &self.docs,
        )?;
        stored_writer.close()?;
        sink.seal()?;
        Ok(())
    }

    /// Write the `.norms` segment part (Issue #555): a columnar,
    /// 1-byte-quantised field-length column that replaces the old
    /// `.lens`/`.fstats` files.
    fn write_norms(&self, sink: &mut PartSink<'_>, norms: &NormsBuilder) -> Result<()> {
        let norms_output = sink.part("norms")?;
        let mut norms_writer = StructWriter::new(norms_output);
        norms.write_to(&mut norms_writer)?;
        norms_writer.close()?;
        sink.seal()?;
        Ok(())
    }

    /// Write the `.ids` part: exactly the doc ids this segment holds, which
    /// a deletion consults before marking a document in it (Issue #1210).
    fn write_doc_ids(&self, sink: &mut PartSink<'_>, doc_ids: &[u64]) -> Result<()> {
        let output = sink.part(DOC_ID_SET_SUFFIX)?;
        write_doc_id_set(output, doc_ids)?;
        sink.seal()?;
        Ok(())
    }

    /// Write the `.dv` part.
    ///
    /// Each column is built from the buffer here, at flush time, and one
    /// column is collected, serialized and dropped before the next (Issue
    /// #1168). Building every column at upsert time instead, as a
    /// writer-wide DocValues buffer used to, kept a second copy of every
    /// eligible value alive until the flush — and the flush is the peak.
    /// The filter is the one the upsert path used to apply
    /// (`is_doc_values_candidate` and `stores_doc_values`); see
    /// `InvertedIndexWriter::pin_field_doc_values` for why applying it at flush time
    /// gives the same columns.
    fn write_doc_values(
        &self,
        sink: &mut PartSink<'_>,
        config: &InvertedIndexWriterConfig,
    ) -> Result<()> {
        // Pass 1: which columns exist, and how many values each holds.
        let mut column_sizes: BTreeMap<&str, usize> = BTreeMap::new();
        for (_, doc) in &self.docs {
            for (field_name, value) in &doc.stored_fields {
                if Self::is_doc_values_candidate(value) && config.stores_doc_values(field_name) {
                    *column_sizes.entry(field_name.as_str()).or_default() += 1;
                }
            }
        }

        // Pass 2, lazily: one column at a time, in field-name order.
        let columns = column_sizes.into_iter().map(|(field_name, size)| {
            let mut values = Vec::with_capacity(size);
            // Newest first, so that after the stable sort `dedup_by_key`
            // keeps the value buffered last for a doc_id — the
            // last-write-wins a doc_id-keyed map used to give.
            for (doc_id, doc) in self.docs.iter().rev() {
                if let Some(value) = doc.stored_fields.get(field_name)
                    && Self::is_doc_values_candidate(value)
                {
                    values.push((*doc_id, value.clone()));
                }
            }
            values.sort_by_key(|(doc_id, _)| *doc_id);
            values.dedup_by_key(|(doc_id, _)| *doc_id);
            (field_name, values)
        });

        let mut output = sink.part("dv")?;
        doc_values::write_columns(&mut output, columns)?;
        output.flush()?;
        sink.seal()?;
        Ok(())
    }

    /// Write one BKD tree per point-bearing field, in field-name order, from
    /// `columns` (see [`PointColumns::flush_columns`]), skipping every point
    /// whose entry has no doc id in [`Self::entry_doc_ids`].
    ///
    /// Each column holds a field's points in arrival order, which is the
    /// order entries were pushed onto [`Self::docs`], with each
    /// entry's points in document order (Issue #1165). Points carry their
    /// entry's sequence number, resolved to a doc id here, at the only
    /// stage that needs one. [`BKDWriter::write_sorted_by_doc_id`] then
    /// feeds the live points to the builder stably sorted by doc id, the
    /// order the writer used to copy them into a flat buffer in, so the
    /// trees are byte-identical to that copy's without making it. A doc id
    /// buffered twice (Issue #1210) contributes both entries' points, in
    /// push order.
    fn write_bkd_trees(
        &self,
        sink: &mut PartSink<'_>,
        columns: &[(&str, &PointColumn)],
    ) -> Result<()> {
        for (field, column) in columns {
            let seqs = column.seqs();
            // Removed entries take 0: their points are skipped, so it is
            // never read.
            let doc_ids: Vec<u64> = seqs
                .iter()
                .map(|&seq| self.entry_doc_ids[seq as usize].unwrap_or(0))
                .collect();
            let output = sink.part(&format!("{field}.bkd"))?;
            let mut writer = BKDWriter::new(output, column.dims() as u32);
            writer.write_sorted_by_doc_id(column.values(), &doc_ids, |i| {
                self.entry_doc_ids[seqs[i] as usize].is_some()
            })?;
            writer.finish()?;
            sink.seal()?;
        }
        Ok(())
    }

    /// Write the `.hlo` part (Issue #596): the tokens of every field that
    /// stores them, over the segment's doc ids. A segment none of whose
    /// documents stores any gets no part.
    fn write_highlight_offsets(&self, sink: &mut PartSink<'_>, doc_ids: &[u64]) -> Result<()> {
        let Some(builder) = HighlightOffsetsBuilder::from_buffered(doc_ids, &self.docs) else {
            return Ok(());
        };
        let output = sink.part(HIGHLIGHT_OFFSETS_SUFFIX)?;
        let mut writer = StructWriter::new(output);
        builder.write_to(&mut writer)?;
        writer.close()?;
        sink.seal()?;
        Ok(())
    }

    /// Write the `.rdg` part (Issue #2019): the reading counts of every
    /// field that records them. A segment with none gets no part.
    fn write_readings(&self, sink: &mut PartSink<'_>) -> Result<()> {
        if self.reading_counts.is_empty() {
            return Ok(());
        }
        let output = sink.part(READINGS_SUFFIX)?;
        let mut writer = StructWriter::new(output);
        self.reading_counts.write_to(&mut writer)?;
        writer.close()?;
        sink.seal()?;
        Ok(())
    }
}

/// Where a flushing segment's parts are written (#554).
///
/// The part-writing functions receive a `StorageOutput` per part and
/// cannot tell the layouts apart: `Loose` hands out one real file per
/// part (each closed by its `StructWriter`), `Compound` hands out
/// [`super::compound::PartOutput`] views over one shared container
/// (whose `close` is a no-op; the container fsyncs once in `finish`).
enum PartSink<'a> {
    /// One file per part: `{segment_name}.{suffix}`.
    Loose {
        storage: &'a dyn crate::storage::Storage,
        segment_name: String,
        paths: Vec<String>,
    },
    /// One `.cfs` container for every part.
    Compound(super::compound::CompoundSegmentWriter),
}

impl PartSink<'_> {
    /// Open the output for the next part.
    fn part(&mut self, suffix: &str) -> crate::Result<Box<dyn crate::storage::StorageOutput>> {
        match self {
            PartSink::Loose {
                storage,
                segment_name,
                paths,
            } => {
                let name = format!("{segment_name}.{suffix}");
                paths.push(name.clone());
                storage.create_output(&name)
            }
            PartSink::Compound(writer) => Ok(Box::new(writer.begin_part(suffix)?)),
        }
    }

    /// Seal the part opened by the last [`Self::part`]. Must be called
    /// after the part's writer has finished (its `close` included).
    fn seal(&mut self) -> crate::Result<()> {
        match self {
            PartSink::Loose { .. } => Ok(()),
            PartSink::Compound(writer) => writer.end_part(),
        }
    }

    /// Finish the layout and return the written file paths.
    fn finish(self) -> crate::Result<Vec<String>> {
        match self {
            PartSink::Loose { paths, .. } => Ok(paths),
            PartSink::Compound(writer) => {
                let container = writer.container_name_owned();
                writer.finish()?;
                Ok(vec![container])
            }
        }
    }
}
