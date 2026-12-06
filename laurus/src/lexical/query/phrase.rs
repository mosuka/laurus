//! Phrase query implementation for exact phrase matching.

use std::collections::HashMap;
use std::fmt::Debug;

use crate::error::Result;
use crate::lexical::query::matcher::{EmptyMatcher, Matcher};
use crate::lexical::query::scorer::{BM25Scorer, Scorer};
use crate::lexical::query::{HighlightTerm, Query};
use crate::lexical::reader::{LexicalIndexReader, PostingIterator};

/// A matcher that finds documents containing phrase matches.
#[derive(Debug)]
pub struct PhraseMatcher {
    /// Matching document IDs with phrase frequencies.
    matches: Vec<PhraseMatch>,
    /// Current position in the matches.
    current_index: usize,
    /// Current document ID.
    current_doc_id: u64,
}

/// A phrase match in a specific document.
#[derive(Debug, Clone)]
pub struct PhraseMatch {
    /// Document ID.
    pub doc_id: u64,
    /// Number of phrase occurrences in this document.
    pub phrase_freq: u32,
    /// Positions where the phrase occurs.
    pub positions: Vec<u64>,
}

impl PhraseMatcher {
    /// Create a new phrase matcher.
    ///
    /// `positions` lists the phrase's positions in order, each with the
    /// terms any of which may appear there (see [`PhraseQuery::positions`]).
    pub fn new(
        reader: &dyn LexicalIndexReader,
        field: &str,
        positions: &[Vec<String>],
        slop: u32,
    ) -> Result<Self> {
        let matches = Self::find_phrase_matches(reader, field, positions, slop)?;
        Ok(Self::from_matches(matches))
    }

    /// Create a matcher over matches already found, sorted by document ID.
    pub(crate) fn from_matches(matches: Vec<PhraseMatch>) -> Self {
        let current_doc_id = if matches.is_empty() {
            u64::MAX // Invalid state when no matches
        } else {
            matches[0].doc_id
        };

        PhraseMatcher {
            matches,
            current_index: 0,
            current_doc_id,
        }
    }

    /// Find all documents containing the phrase, in document order.
    ///
    /// A term missing from the index only drops that alternative; the
    /// phrase can match nothing only when every alternative at some
    /// position is missing.
    ///
    /// The phrase positions' posting iterators are intersected first
    /// (Issue #579): they leapfrog to the documents that hold a term of
    /// every position, the position with the fewest documents leading, and
    /// only there are positions read, into one buffer per position reused
    /// across documents. A document indexed without positions, whose
    /// postings carry none, does not match.
    pub fn find_phrase_matches(
        reader: &dyn LexicalIndexReader,
        field: &str,
        positions: &[Vec<String>],
        slop: u32,
    ) -> Result<Vec<PhraseMatch>> {
        #[cfg(test)]
        test_hooks::record_matches_found();
        match positions {
            [] => return Ok(Vec::new()),
            [alternatives] if alternatives.len() == 1 => {
                return Self::find_single_term_matches(reader, field, &alternatives[0]);
            }
            _ => {}
        }

        let mut slots = Vec::with_capacity(positions.len());
        for alternatives in positions {
            match PhraseSlot::new(reader, field, alternatives)? {
                Some(slot) => slots.push(slot),
                None => return Ok(Vec::new()),
            }
        }
        // The order the slots are aligned in: the fewest documents first,
        // so the others skip furthest.
        let mut order: Vec<usize> = (0..slots.len()).collect();
        order.sort_by_key(|&slot| slots[slot].cost);

        let mut buffers: Vec<Vec<u64>> = vec![Vec::new(); slots.len()];
        let mut phrase_matches = Vec::new();
        let mut target = slots[order[0]].doc();
        while target != u64::MAX {
            // Move every slot to `target` or past it; a slot past it moves
            // the target, and the alignment starts over from there.
            let mut aligned = true;
            for &slot in &order {
                let doc = slots[slot].advance_to(target)?;
                if doc != target {
                    target = doc;
                    aligned = false;
                    break;
                }
            }
            if !aligned {
                continue;
            }

            // A slot without positions here (a document indexed without
            // them) rules the document out; the rest are not read.
            let mut complete = true;
            for (slot, buffer) in slots.iter().zip(&mut buffers) {
                slot.positions_into(target, buffer)?;
                if buffer.is_empty() {
                    complete = false;
                    break;
                }
            }
            if complete {
                let phrase_positions = Self::find_phrase_positions(&buffers, slop);
                if !phrase_positions.is_empty() {
                    phrase_matches.push(PhraseMatch {
                        doc_id: target,
                        phrase_freq: phrase_positions.len() as u32,
                        positions: phrase_positions,
                    });
                }
            }
            target = match target.checked_add(1) {
                Some(next) => slots[order[0]].advance_to(next)?,
                None => u64::MAX,
            };
        }
        Ok(phrase_matches)
    }

    /// Match a one-term phrase straight from the term's posting list.
    ///
    /// A single term has no adjacency to check, so every document holding
    /// it matches, `term_freq` times. Requiring positions instead would
    /// find nothing in a field indexed with `term_vectors: false` (#1247),
    /// whose `positions` stay empty. Where positions are stored, their
    /// count is the term frequency, so the phrase frequency, and therefore
    /// the score, is the same either way.
    fn find_single_term_matches(
        reader: &dyn LexicalIndexReader,
        field: &str,
        term: &str,
    ) -> Result<Vec<PhraseMatch>> {
        let Some(mut iter) = reader.postings(field, term)? else {
            return Ok(Vec::new());
        };

        let mut matches = Vec::new();
        while iter.next()? {
            let doc_id = iter.doc_id();
            if doc_id == u64::MAX {
                break;
            }
            matches.push(PhraseMatch {
                doc_id,
                phrase_freq: u32::try_from(iter.term_freq()).unwrap_or(u32::MAX),
                positions: iter.positions()?,
            });
        }
        Ok(matches)
    }

    /// Find valid phrase positions within a document.
    ///
    /// `slots` holds, per phrase position, the sorted positions of its
    /// alternatives in this document. Returns the starting positions of
    /// valid phrases.
    fn find_phrase_positions(slots: &[Vec<u64>], slop: u32) -> Vec<u64> {
        let Some((first, rest)) = slots.split_first() else {
            return Vec::new();
        };
        first
            .iter()
            .copied()
            .filter(|&start_pos| Self::is_valid_phrase_at_position(rest, start_pos, slop))
            .collect()
    }

    /// Check if the phrase positions after the first (`rest`) follow a
    /// phrase starting at `start_pos`: each must occur at the first
    /// position within `slop` after the previous one's.
    fn is_valid_phrase_at_position(rest: &[Vec<u64>], start_pos: u64, slop: u32) -> bool {
        let mut previous = start_pos;
        for positions in rest {
            match next_in_window(positions, previous, slop) {
                Some(position) => previous = position,
                None => return false,
            }
        }
        true
    }
}

/// One phrase position's alternatives, read together (Issue #579): the
/// slot is on the smallest document any of its alternatives is on.
#[derive(Debug)]
struct PhraseSlot {
    /// The posting iterator of each alternative, while it has postings
    /// left; each is on a posting.
    alternatives: Vec<Box<dyn PostingIterator>>,
    /// The alternatives' postings, which order the slots' alignment.
    cost: u64,
}

impl PhraseSlot {
    /// The slot of `alternatives`, each on its first posting, or `None`
    /// when none of them has a posting in the index: the phrase then
    /// matches nothing.
    fn new(
        reader: &dyn LexicalIndexReader,
        field: &str,
        alternatives: &[String],
    ) -> Result<Option<Self>> {
        let mut iterators = Vec::with_capacity(alternatives.len());
        for term in alternatives {
            let Some(mut iterator) = reader.postings(field, term)? else {
                continue;
            };
            if iterator.next()? && iterator.doc_id() != u64::MAX {
                iterators.push(iterator);
            }
        }
        if iterators.is_empty() {
            return Ok(None);
        }
        let cost = iterators.iter().map(|iterator| iterator.cost()).sum();
        Ok(Some(PhraseSlot {
            alternatives: iterators,
            cost,
        }))
    }

    /// The document the slot is on, or `u64::MAX` once every alternative
    /// is exhausted.
    fn doc(&self) -> u64 {
        self.alternatives
            .iter()
            .map(|iterator| iterator.doc_id())
            .min()
            .unwrap_or(u64::MAX)
    }

    /// Move every alternative before `target` to `target` or past it,
    /// dropping the ones that run out, and return [`Self::doc`].
    fn advance_to(&mut self, target: u64) -> Result<u64> {
        let mut index = 0;
        while index < self.alternatives.len() {
            let iterator = &mut self.alternatives[index];
            if iterator.doc_id() < target
                && !(iterator.skip_to(target)? && iterator.doc_id() != u64::MAX)
            {
                self.alternatives.swap_remove(index);
                continue;
            }
            index += 1;
        }
        Ok(self.doc())
    }

    /// Put the slot's positions in `doc`, which it must be on, into `out`
    /// in place of what `out` held: the positions of every alternative on
    /// `doc`, sorted, each once, as stacked alternatives (synonyms) share
    /// positions.
    fn positions_into(&self, doc: u64, out: &mut Vec<u64>) -> Result<()> {
        out.clear();
        let mut on_doc = 0;
        for iterator in &self.alternatives {
            if iterator.doc_id() == doc {
                iterator.positions_into(out)?;
                on_doc += 1;
            }
        }
        if on_doc > 1 || !out.is_sorted() {
            out.sort_unstable();
        }
        out.dedup();
        Ok(())
    }
}

/// Counts what a test asks about phrase matching (Issue #579).
#[cfg(test)]
pub(crate) mod test_hooks {
    use std::cell::Cell;

    thread_local! {
        static MATCHES_FOUND: Cell<usize> = const { Cell::new(0) };
    }

    /// Count one call of `PhraseMatcher::find_phrase_matches`.
    pub(super) fn record_matches_found() {
        MATCHES_FOUND.with(|count| count.set(count.get() + 1));
    }

    /// Calls of `PhraseMatcher::find_phrase_matches` on this thread so far.
    pub(crate) fn matches_found() -> usize {
        MATCHES_FOUND.with(Cell::get)
    }
}

/// The next phrase position's occurrence after one at `previous`: the
/// first of the sorted `occurrences` in `previous + 1 ..= previous + 1 +
/// slop`. A phrase always continues from the earliest one.
pub(crate) fn next_in_window(occurrences: &[u64], previous: u64, slop: u32) -> Option<u64> {
    let expected = previous + 1;
    let index = occurrences.partition_point(|&position| position < expected);
    occurrences
        .get(index)
        .copied()
        .filter(|&position| position <= expected + u64::from(slop))
}

impl Matcher for PhraseMatcher {
    fn doc_id(&self) -> u64 {
        if self.current_index >= self.matches.len() {
            u64::MAX
        } else {
            self.current_doc_id
        }
    }

    fn next(&mut self) -> Result<bool> {
        if self.current_index >= self.matches.len() {
            return Ok(false);
        }

        self.current_index += 1;

        if self.current_index >= self.matches.len() {
            self.current_doc_id = u64::MAX;
            Ok(false)
        } else {
            self.current_doc_id = self.matches[self.current_index].doc_id;
            Ok(true)
        }
    }

    fn skip_to(&mut self, target: u64) -> Result<bool> {
        if self.matches.is_empty() {
            return Ok(false);
        }

        // Find the first match >= target
        while self.current_index < self.matches.len()
            && self.matches[self.current_index].doc_id < target
        {
            self.current_index += 1;
        }

        if self.current_index >= self.matches.len() {
            self.current_doc_id = u64::MAX;
            Ok(false)
        } else {
            self.current_doc_id = self.matches[self.current_index].doc_id;
            Ok(true)
        }
    }

    fn is_exhausted(&self) -> bool {
        self.current_index >= self.matches.len()
    }

    fn cost(&self) -> u64 {
        self.matches.len() as u64
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// A scorer specialized for phrase queries.
#[derive(Debug, Clone)]
pub struct PhraseScorer {
    /// Each matching document's phrase frequency: its number of phrase
    /// matches, or for a weighted graph phrase the sum of their weights
    /// (Issue #1704).
    phrase_doc_freq: HashMap<u64, f32>,
    /// Total number of documents.
    total_docs: u64,
    /// Average field length.
    avg_field_length: f64,
    /// Boost factor.
    boost: f32,
    /// BM25 parameters.
    k1: f32,
    b: f32,
}

impl PhraseScorer {
    /// Create a new phrase scorer with phrase match information.
    pub fn new(
        phrase_matches: &[PhraseMatch],
        total_docs: u64,
        avg_field_length: f64,
        boost: f32,
    ) -> Self {
        Self::from_phrase_freqs(
            phrase_matches
                .iter()
                .map(|phrase_match| (phrase_match.doc_id, phrase_match.phrase_freq as f32)),
            total_docs,
            avg_field_length,
            boost,
        )
    }

    /// Create a phrase scorer over each matching document's phrase
    /// frequency, which may be fractional: a weighted graph phrase weighs
    /// each of its matches by its path's token boosts (Issue #1704).
    pub(crate) fn from_phrase_freqs(
        phrase_freqs: impl IntoIterator<Item = (u64, f32)>,
        total_docs: u64,
        avg_field_length: f64,
        boost: f32,
    ) -> Self {
        PhraseScorer {
            phrase_doc_freq: phrase_freqs.into_iter().collect(),
            total_docs,
            avg_field_length,
            boost,
            k1: 1.2,
            b: 0.75,
        }
    }

    /// Calculate IDF for the phrase.
    fn phrase_idf(&self) -> f32 {
        let phrase_doc_count = self.phrase_doc_freq.len() as f32;
        if phrase_doc_count == 0.0 || self.total_docs == 0 {
            return 0.0;
        }

        let n = self.total_docs as f32;
        let df = phrase_doc_count;

        // Modified IDF calculation for phrases (typically more selective)
        // Ensure the calculation never produces NaN by clamping values
        let base_idf = ((n - df + 0.5) / (df + 0.5)).ln();
        let epsilon = 0.1;

        // Check for NaN and clamp to valid range
        if base_idf.is_nan() || base_idf.is_infinite() {
            return epsilon * 1.2;
        }

        (base_idf + epsilon).max(epsilon) * 1.2 // Boost phrase IDF
    }

    /// Calculate TF component for phrase frequency.
    fn phrase_tf(&self, phrase_freq: f32, field_length: f32) -> f32 {
        if phrase_freq == 0.0 {
            return 0.0;
        }

        let avg_len = self.avg_field_length.max(1.0) as f32; // Ensure avg_len is at least 1
        let field_len = field_length.max(1.0); // Ensure field_length is at least 1
        let norm_factor = 1.0 - self.b + self.b * (field_len / avg_len);

        // Ensure norm_factor is never zero or negative
        let norm_factor = norm_factor.max(0.1);

        // Phrase TF calculation - phrases are more valuable than individual terms
        let enhanced_phrase_freq = phrase_freq * 1.5; // Boost phrase frequency
        let tf = (enhanced_phrase_freq * (self.k1 + 1.0))
            / (enhanced_phrase_freq + self.k1 * norm_factor);

        // Check for NaN and return safe value
        if tf.is_nan() || tf.is_infinite() {
            return 1.0;
        }

        tf
    }
}

impl Scorer for PhraseScorer {
    fn score(&self, doc_id: u64, _term_freq: f32, _field_length: Option<f32>) -> Result<f32> {
        // Use phrase frequency instead of term frequency
        let phrase_freq = self.phrase_doc_freq.get(&doc_id).copied().unwrap_or(0.0);

        if phrase_freq == 0.0 {
            return Ok(0.0);
        }

        let idf = self.phrase_idf();
        let field_length = self.avg_field_length as f32; // Simplified - would be per-document in full implementation
        let tf = self.phrase_tf(phrase_freq, field_length);

        let score = self.boost * idf * tf;

        // Final check: ensure score is never NaN
        if score.is_nan() || score.is_infinite() {
            // Return a reasonable default score for phrase matches
            return Ok(self.boost * 1.0);
        }

        Ok(score)
    }

    fn boost(&self) -> f32 {
        self.boost
    }

    fn set_boost(&mut self, boost: f32) {
        self.boost = boost;
    }

    fn max_score(&self) -> f32 {
        if self.phrase_doc_freq.is_empty() {
            return 0.0;
        }

        let idf = self.phrase_idf();
        let max_tf = self.k1 + 1.0;
        self.boost * idf * max_tf
    }

    fn name(&self) -> &'static str {
        "PhraseScorer"
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// A query that matches documents containing an exact phrase.
///
/// A phrase query finds documents where the specified terms appear
/// in the exact order with no other terms between them.
///
/// Each phrase position may also hold several alternative terms, any of
/// which matches there (Lucene's `MultiPhraseQuery`). The query parser
/// builds such a phrase when the analyzer stacks synonyms on a word.
#[derive(Debug, Clone)]
pub struct PhraseQuery {
    /// The field to search in.
    field: String,
    /// The phrase's positions, in order, each with its alternative terms.
    positions: Vec<Vec<String>>,
    /// The boost factor for this query.
    boost: f32,
    /// Optional slop - maximum allowed distance between terms (0 = exact phrase).
    slop: u32,
}

impl PhraseQuery {
    /// Create a new phrase query with one term per position.
    pub fn new<S: Into<String>>(field: S, terms: Vec<String>) -> Self {
        Self::from_positions(field, terms.into_iter().map(|term| vec![term]).collect())
    }

    /// Create a phrase query whose positions each hold the given
    /// alternative terms.
    pub(crate) fn from_positions<S: Into<String>>(field: S, positions: Vec<Vec<String>>) -> Self {
        PhraseQuery {
            field: field.into(),
            positions,
            boost: 1.0,
            slop: 0,
        }
    }

    /// Create a phrase query from a phrase string.
    pub fn from_phrase<S: Into<String>>(field: S, phrase: &str) -> Self {
        let terms: Vec<String> = phrase.split_whitespace().map(|s| s.to_string()).collect();
        Self::new(field, terms)
    }

    /// Set the boost factor for this query.
    pub fn with_boost(mut self, boost: f32) -> Self {
        self.boost = boost;
        self
    }

    /// Set the slop (maximum distance between terms).
    ///
    /// A slop of 0 means exact phrase match.
    /// A slop of 1 allows one word between phrase terms.
    pub fn with_slop(mut self, slop: u32) -> Self {
        self.slop = slop;
        self
    }

    /// Get the field name.
    pub fn field(&self) -> &str {
        &self.field
    }

    /// Get the phrase's positions, in order, each with its alternative
    /// terms. A phrase built by [`Self::new`] has one term per position.
    pub fn positions(&self) -> &[Vec<String>] {
        &self.positions
    }

    /// Get the slop value.
    pub fn slop(&self) -> u32 {
        self.slop
    }
}

impl PhraseQuery {
    /// The scorer of `phrase_matches`, this phrase's matches in `reader`,
    /// which must hold documents.
    fn phrase_scorer(
        &self,
        reader: &dyn LexicalIndexReader,
        phrase_matches: &[PhraseMatch],
    ) -> Result<PhraseScorer> {
        // A field with no statistics already gets a default average; an error
        // (a corrupt or pre-`.norms` segment) must reach the caller instead.
        let avg_field_length = reader.field_statistics(&self.field)?.avg_field_length;

        // Apply boost multiplier for phrase queries (phrases are generally more valuable)
        let phrase_boost = self.boost * (1.0 + 0.2 * (self.positions.len() as f32 - 1.0));

        // Create specialized phrase scorer
        Ok(PhraseScorer::new(
            phrase_matches,
            reader.doc_count(),
            avg_field_length,
            phrase_boost,
        ))
    }
}

impl Query for PhraseQuery {
    fn matcher(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Matcher>> {
        if self.positions.is_empty() {
            return Ok(Box::new(EmptyMatcher::new()));
        }

        // Create a proper phrase matcher that checks position adjacency
        let phrase_matcher = PhraseMatcher::new(reader, &self.field, &self.positions, self.slop)?;
        Ok(Box::new(phrase_matcher))
    }

    fn scorer(&self, reader: &dyn LexicalIndexReader) -> Result<Box<dyn Scorer>> {
        if self.positions.is_empty() {
            return Ok(Box::new(BM25Scorer::new(0, 0, 0, 1.0, 1, self.boost)));
        }

        let total_docs = reader.doc_count();
        if total_docs == 0 {
            return Ok(Box::new(BM25Scorer::new(0, 0, 0, 1.0, 1, self.boost)));
        }

        // Get actual phrase matches to create accurate scorer
        let phrase_matches =
            PhraseMatcher::find_phrase_matches(reader, &self.field, &self.positions, self.slop)?;
        Ok(Box::new(self.phrase_scorer(reader, &phrase_matches)?))
    }

    /// Find the phrase's matches once, for its matcher and its scorer both
    /// (Issue #579), as the geo queries share their candidates (#996): the
    /// default builds each on its own and finds them twice.
    fn matcher_scorer(
        &self,
        reader: &dyn LexicalIndexReader,
    ) -> Result<(Box<dyn Matcher>, Box<dyn Scorer>)> {
        if self.positions.is_empty() || reader.doc_count() == 0 {
            return Ok((self.matcher(reader)?, self.scorer(reader)?));
        }
        let phrase_matches =
            PhraseMatcher::find_phrase_matches(reader, &self.field, &self.positions, self.slop)?;
        let scorer = self.phrase_scorer(reader, &phrase_matches)?;
        Ok((
            Box::new(PhraseMatcher::from_matches(phrase_matches)),
            Box::new(scorer),
        ))
    }

    fn boost(&self) -> f32 {
        self.boost
    }

    fn set_boost(&mut self, boost: f32) {
        self.boost = boost;
    }

    fn description(&self) -> String {
        format!(
            "PhraseQuery(field:{}, positions:{:?}, slop:{})",
            self.field, self.positions, self.slop
        )
    }

    fn clone_box(&self) -> Box<dyn Query> {
        Box::new(self.clone())
    }

    fn is_empty(&self, _reader: &dyn LexicalIndexReader) -> Result<bool> {
        Ok(self.positions.is_empty())
    }

    fn cost(&self, _reader: &dyn LexicalIndexReader) -> Result<u64> {
        let terms: usize = self.positions.iter().map(Vec::len).sum();
        Ok(terms as u64 * 100) // Rough estimate
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn field(&self) -> Option<&str> {
        Some(&self.field)
    }

    fn collect_positional_field_refs(&self, out: &mut std::collections::HashSet<String>) {
        if self.positions.len() >= 2 {
            out.insert(self.field.clone());
        }
    }

    fn collect_highlight_terms(&self, field: Option<&str>, out: &mut Vec<HighlightTerm>) {
        if !self.positions.is_empty() && field.is_none_or(|f| f == self.field) {
            out.push(HighlightTerm::Phrase {
                positions: self.positions.clone(),
                slop: self.slop,
            });
        }
    }

    fn cache_key(&self) -> Option<String> {
        // Field + ordered positions + slop determine the matched set; boost
        // is score-only and excluded. `{:?}` on the nested vectors is
        // unambiguous.
        Some(format!(
            "phrase|{:?}|{:?}|{}",
            self.field, self.positions, self.slop
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::analysis::analyzer::analyzer::Analyzer;
    use crate::analysis::analyzer::pipeline::PipelineAnalyzer;
    use crate::analysis::synonym::dictionary::SynonymDictionary;
    use crate::analysis::token_filter::synonym_graph::SynonymGraphFilter;
    use crate::analysis::tokenizer::whitespace::WhitespaceTokenizer;
    use crate::data::Document;
    use crate::lexical::index::LexicalIndex;
    use crate::lexical::index::config::InvertedIndexConfig;
    use crate::lexical::index::inverted::InvertedIndex;
    use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

    fn whitespace_analyzer() -> PipelineAnalyzer {
        PipelineAnalyzer::new(Arc::new(WhitespaceTokenizer::new()))
    }

    /// Index each text as one document of field `body`; doc ids follow the
    /// order of `texts`.
    fn index(analyzer: Arc<dyn Analyzer>, texts: &[&str]) -> Arc<dyn LexicalIndexReader> {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexConfig {
            analyzer,
            ..Default::default()
        };
        let index = InvertedIndex::create(storage, config).unwrap();
        let mut writer = index.writer().unwrap();
        for text in texts {
            writer
                .add_document(Document::builder().add_text("body", *text).build())
                .unwrap();
        }
        writer.commit().unwrap();
        index.reader().unwrap()
    }

    fn slots(positions: &[&[&str]]) -> Vec<Vec<String>> {
        positions
            .iter()
            .map(|alternatives| alternatives.iter().map(|t| t.to_string()).collect())
            .collect()
    }

    fn matches(
        reader: &dyn LexicalIndexReader,
        positions: &[&[&str]],
        slop: u32,
    ) -> Vec<(u64, u32)> {
        PhraseMatcher::find_phrase_matches(reader, "body", &slots(positions), slop)
            .unwrap()
            .into_iter()
            .map(|m| (m.doc_id, m.phrase_freq))
            .collect()
    }

    const DOGS: &[&str] = &[
        "a big dog",
        "a large dog",
        "a huge cat",
        "a big cat",
        "a very large dog",
    ];

    /// The matching before Issue #579, kept as the reference the new one
    /// must agree with: every posting of every alternative, gathered per
    /// document in a map, then sorted, deduplicated and checked.
    fn reference_matches(
        reader: &dyn LexicalIndexReader,
        field: &str,
        positions: &[Vec<String>],
        slop: u32,
    ) -> Vec<(u64, u32, Vec<u64>)> {
        if let [alternatives] = positions
            && alternatives.len() == 1
        {
            let Some(mut iter) = reader.postings(field, &alternatives[0]).unwrap() else {
                return Vec::new();
            };
            let mut matches = Vec::new();
            while iter.next().unwrap() {
                matches.push((
                    iter.doc_id(),
                    u32::try_from(iter.term_freq()).unwrap_or(u32::MAX),
                    iter.positions().unwrap(),
                ));
            }
            return matches;
        }
        let mut doc_candidates: HashMap<u64, Vec<Vec<u64>>> = HashMap::new();
        for (slot, alternatives) in positions.iter().enumerate() {
            let mut any_indexed = false;
            for term in alternatives {
                let Some(mut iter) = reader.postings(field, term).unwrap() else {
                    continue;
                };
                any_indexed = true;
                while iter.next().unwrap() {
                    doc_candidates
                        .entry(iter.doc_id())
                        .or_insert_with(|| vec![Vec::new(); positions.len()])[slot]
                        .extend(iter.positions().unwrap());
                }
            }
            if !any_indexed {
                return Vec::new();
            }
        }
        let mut matches = Vec::new();
        for (doc_id, mut slots) in doc_candidates {
            if slots.iter().any(Vec::is_empty) {
                continue;
            }
            for slot in &mut slots {
                slot.sort_unstable();
                slot.dedup();
            }
            let found = PhraseMatcher::find_phrase_positions(&slots, slop);
            if !found.is_empty() {
                matches.push((doc_id, found.len() as u32, found));
            }
        }
        matches.sort_by_key(|m| m.0);
        matches
    }

    /// A small seeded generator for the random documents.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }
    }

    /// Issue #579: the phrase matches are the reference's, document by
    /// document, with the same phrase frequencies and positions, on random
    /// documents of five common words and a rare one, in ten segments (the
    /// merged posting iterator's heap) with deleted documents: for phrases
    /// of one to four positions, slop 0 to 3, a repeated term, alternatives
    /// at a position (one of them absent from the index, or all of them,
    /// or one rare and one common, so that one runs out before the other),
    /// and synonyms stacked at index time, which give an alternative's
    /// positions twice. The new matching reads through a reader that fails
    /// on a call its posting iterators' trait does not allow.
    #[test]
    fn phrase_matches_equal_the_reference_on_random_documents() {
        let vocabulary = ["a", "b", "c", "d", "e"];
        let word = |rng: &mut Lcg| -> &'static str {
            if rng.next().is_multiple_of(40) {
                "z"
            } else {
                ["a", "b", "c", "d", "e"][(rng.next() % 5) as usize]
            }
        };
        let mut dict = SynonymDictionary::new(None).unwrap();
        dict.add_synonym_group(vec!["b".to_string(), "bee".to_string()]);
        let analyzer =
            whitespace_analyzer().add_filter(Arc::new(SynonymGraphFilter::new(dict, true)));
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let config = InvertedIndexConfig {
            analyzer: Arc::new(analyzer),
            ..Default::default()
        };
        let index = InvertedIndex::create(storage, config).unwrap();
        let mut rng = Lcg(579);
        for _segment in 0..10 {
            let mut writer = index.writer().unwrap();
            let mut ids = Vec::new();
            for _ in 0..30 {
                let len = rng.next() % 25;
                let text: Vec<&str> = (0..len).map(|_| word(&mut rng)).collect();
                ids.push(
                    writer
                        .add_document(Document::builder().add_text("body", text.join(" ")).build())
                        .unwrap(),
                );
            }
            writer.commit().unwrap();
            let mut writer = index.writer().unwrap();
            for id in ids.iter().step_by(7) {
                writer.delete_document(*id).unwrap();
            }
            writer.commit().unwrap();
        }
        let reader = index.reader().unwrap();
        let checked = CountingReader::new(Arc::clone(&reader));

        let mut phrases: Vec<Vec<Vec<String>>> = vec![
            slots(&[&["a"], &["a"]]),
            slots(&[&["b", "c"], &["d"]]),
            slots(&[&["a"], &["b", "zebra"], &["c"]]),
            slots(&[&["a"], &["zebra", "yak"]]),
            slots(&[&["bee"], &["a"]]),
            slots(&[&["b", "bee"], &["e"]]),
            slots(&[&["b", "c"]]),
            slots(&[&["c"]]),
            slots(&[&["z"], &["a"]]),
            slots(&[&["z", "a"], &["b"]]),
        ];
        for _ in 0..80 {
            let n = 2 + (rng.next() % 3) as usize;
            phrases.push(
                (0..n)
                    .map(|_| {
                        let mut alternatives = vec![word(&mut rng).to_string()];
                        if rng.next().is_multiple_of(4) {
                            alternatives.push(vocabulary[(rng.next() % 5) as usize].to_string());
                        }
                        alternatives
                    })
                    .collect(),
            );
        }
        let mut wrong = Vec::new();
        let mut with_matches = 0;
        for phrase in &phrases {
            for slop in 0..=3 {
                let found: Vec<(u64, u32, Vec<u64>)> =
                    PhraseMatcher::find_phrase_matches(&checked, "body", phrase, slop)
                        .unwrap()
                        .into_iter()
                        .map(|m| (m.doc_id, m.phrase_freq, m.positions))
                        .collect();
                let expected = reference_matches(reader.as_ref(), "body", phrase, slop);
                if found != expected {
                    wrong.push(format!("{phrase:?} slop {slop}"));
                }
                if !expected.is_empty() {
                    with_matches += 1;
                }
            }
        }
        assert!(wrong.is_empty(), "{} differ: {wrong:?}", wrong.len());
        // The comparison is not between empty results: most phrases match,
        // the stacked synonym among them.
        assert!(with_matches >= 200, "{with_matches} of 360 with matches");
        for phrase in [slots(&[&["bee"], &["a"]]), slots(&[&["z"], &["a"]])] {
            assert!(
                !reference_matches(reader.as_ref(), "body", &phrase, 0).is_empty(),
                "{phrase:?} matches"
            );
        }
    }

    /// Issue #579: a phrase search finds its matches once, for its matcher
    /// and its scorer both. Inside a Boolean it finds them twice: once for
    /// the Boolean's matcher, and once for its `BooleanScorer`, which moves
    /// its own clause matchers.
    #[test]
    fn a_phrase_finds_its_matches_once_per_search() {
        use crate::lexical::query::{BooleanQuery, TermQuery};

        let reader = index(Arc::new(whitespace_analyzer()), DOGS);
        let phrase = || PhraseQuery::new("body", vec!["big".into(), "dog".into()]);

        let before = test_hooks::matches_found();
        let (mut matcher, _scorer) = phrase().matcher_scorer(reader.as_ref()).unwrap();
        assert_eq!(test_hooks::matches_found() - before, 1, "a phrase alone");
        assert_eq!(matcher.doc_id(), 0);
        assert!(!matcher.next().unwrap());

        let mut boolean = BooleanQuery::new();
        boolean.add_must(Box::new(TermQuery::new("body", "a")));
        boolean.add_must(Box::new(phrase()));
        let before = test_hooks::matches_found();
        boolean.matcher_scorer(reader.as_ref()).unwrap();
        assert_eq!(test_hooks::matches_found() - before, 2, "inside a Boolean");
    }

    /// A posting iterator that counts its moves and the reads of its
    /// positions, and fails when it is moved after it returned `false`,
    /// `skip_to` targets a document at or before the one it is on, or it is
    /// read while it is not on a posting, which its trait asks no caller to
    /// do.
    #[derive(Debug)]
    struct CountingPositions {
        inner: Box<dyn crate::lexical::reader::PostingIterator>,
        counts: Arc<TermCounts>,
        done: bool,
        on: Option<u64>,
    }

    /// One term's counts, over every iterator a [`CountingReader`] handed
    /// out for it.
    #[derive(Debug, Default)]
    struct TermCounts {
        reads: std::sync::atomic::AtomicUsize,
        moves: std::sync::atomic::AtomicUsize,
    }

    impl CountingPositions {
        fn step(
            &mut self,
            target: Option<u64>,
            step: impl FnOnce(&mut dyn crate::lexical::reader::PostingIterator) -> Result<bool>,
        ) -> Result<bool> {
            assert!(
                !self.done,
                "a posting iterator was moved after it returned false"
            );
            if let (Some(target), Some(on)) = (target, self.on) {
                assert!(
                    target > on,
                    "skip_to({target}) on an iterator already on {on}"
                );
            }
            self.counts
                .moves
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let more = step(self.inner.as_mut())?;
            self.done = !more;
            self.on = more.then(|| self.inner.doc_id());
            Ok(more)
        }
    }

    impl crate::lexical::reader::PostingIterator for CountingPositions {
        fn doc_id(&self) -> u64 {
            assert!(
                self.on.is_some(),
                "doc_id() of an iterator not on a posting"
            );
            self.inner.doc_id()
        }
        fn term_freq(&self) -> u64 {
            self.inner.term_freq()
        }
        fn positions(&self) -> Result<Vec<u64>> {
            assert!(
                self.on.is_some(),
                "positions() of an iterator not on a posting"
            );
            self.counts
                .reads
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.positions()
        }
        fn positions_into(&self, out: &mut Vec<u64>) -> Result<()> {
            assert!(
                self.on.is_some(),
                "positions_into() of an iterator not on a posting"
            );
            self.counts
                .reads
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.positions_into(out)
        }
        fn next(&mut self) -> Result<bool> {
            self.step(None, |inner| inner.next())
        }
        fn skip_to(&mut self, target: u64) -> Result<bool> {
            self.step(Some(target), |inner| inner.skip_to(target))
        }
        fn cost(&self) -> u64 {
            self.inner.cost()
        }
    }

    /// A reader that hands out its postings as [`CountingPositions`],
    /// counting the moves and position reads by term.
    #[derive(Debug)]
    struct CountingReader {
        inner: Arc<dyn LexicalIndexReader>,
        counts: std::sync::Mutex<HashMap<String, Arc<TermCounts>>>,
    }

    impl CountingReader {
        fn new(inner: Arc<dyn LexicalIndexReader>) -> Self {
            CountingReader {
                inner,
                counts: std::sync::Mutex::new(HashMap::new()),
            }
        }

        fn count(
            &self,
            term: &str,
            field: fn(&TermCounts) -> &std::sync::atomic::AtomicUsize,
        ) -> usize {
            self.counts.lock().unwrap().get(term).map_or(0, |counts| {
                field(counts).load(std::sync::atomic::Ordering::Relaxed)
            })
        }

        fn reads(&self, term: &str) -> usize {
            self.count(term, |counts| &counts.reads)
        }

        fn moves(&self, term: &str) -> usize {
            self.count(term, |counts| &counts.moves)
        }
    }

    impl LexicalIndexReader for CountingReader {
        fn doc_count(&self) -> u64 {
            self.inner.doc_count()
        }
        fn max_doc(&self) -> u64 {
            self.inner.max_doc()
        }
        fn is_deleted(&self, doc_id: u64) -> bool {
            self.inner.is_deleted(doc_id)
        }
        fn document(
            &self,
            doc_id: u64,
        ) -> Result<Option<crate::lexical::core::document::Document>> {
            self.inner.document(doc_id)
        }
        fn term_info(
            &self,
            field: &str,
            term: &str,
        ) -> Result<Option<crate::lexical::reader::ReaderTermInfo>> {
            self.inner.term_info(field, term)
        }
        fn postings(
            &self,
            field: &str,
            term: &str,
        ) -> Result<Option<Box<dyn crate::lexical::reader::PostingIterator>>> {
            let counts = Arc::clone(
                self.counts
                    .lock()
                    .unwrap()
                    .entry(term.to_string())
                    .or_default(),
            );
            Ok(self.inner.postings(field, term)?.map(|inner| {
                Box::new(CountingPositions {
                    inner,
                    counts,
                    done: false,
                    on: None,
                }) as Box<dyn crate::lexical::reader::PostingIterator>
            }))
        }
        fn field_stats(&self, field: &str) -> Result<Option<crate::lexical::reader::FieldStats>> {
            self.inner.field_stats(field)
        }
        fn close(&mut self) -> Result<()> {
            Ok(())
        }
        fn is_closed(&self) -> bool {
            false
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// Issue #579: the phrase intersects its terms' documents before it
    /// reads positions, so a common term's positions are read only in the
    /// documents that also hold the rare one, whichever comes first in the
    /// phrase, and the matches are the same either way.
    #[test]
    fn positions_are_read_only_where_every_term_occurs() {
        let mut texts: Vec<String> = (0..40).map(|i| format!("common word{i}")).collect();
        texts[5] = "rare common".to_string();
        texts[17] = "common rare common".to_string();
        texts[30] = "rare".to_string();
        let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
        let reader = CountingReader::new(index(Arc::new(whitespace_analyzer()), &texts));
        for (phrase, expected) in [
            (vec!["rare", "common"], vec![(5, 1), (17, 1)]),
            (vec!["common", "rare"], vec![(17, 1)]),
        ] {
            let before_common = reader.reads("common");
            let before_rare = reader.reads("rare");
            let positions: Vec<Vec<String>> =
                phrase.iter().map(|term| vec![term.to_string()]).collect();
            let found: Vec<(u64, u32)> =
                PhraseMatcher::find_phrase_matches(&reader, "body", &positions, 0)
                    .unwrap()
                    .into_iter()
                    .map(|m| (m.doc_id, m.phrase_freq))
                    .collect();
            assert_eq!(found, expected, "{phrase:?}");
            assert_eq!(
                reader.reads("common") - before_common,
                2,
                "{phrase:?}: common's positions in the two documents that hold rare too"
            );
            assert_eq!(
                reader.reads("rare") - before_rare,
                2,
                "{phrase:?}: rare's positions in the same two"
            );
        }
    }

    /// Issue #579: the phrase position with the fewest postings leads the
    /// intersection, wherever it is in the phrase: the common term's
    /// iterator moves once per document of the rare term, not once per
    /// document of its own.
    #[test]
    fn the_position_with_the_fewest_postings_leads() {
        let mut texts: Vec<String> = (0..40).map(|i| format!("common word{i}")).collect();
        texts[5] = "rare common".to_string();
        texts[17] = "common rare common".to_string();
        texts[30] = "rare".to_string();
        let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
        let reader = CountingReader::new(index(Arc::new(whitespace_analyzer()), &texts));
        for phrase in [vec!["rare", "common"], vec!["common", "rare"]] {
            let before = reader.moves("common");
            let positions: Vec<Vec<String>> =
                phrase.iter().map(|term| vec![term.to_string()]).collect();
            PhraseMatcher::find_phrase_matches(&reader, "body", &positions, 0).unwrap();
            let moves = reader.moves("common") - before;
            assert!(
                moves <= 4,
                "{phrase:?}: common moved {moves} times for rare's 3 documents"
            );
        }
    }

    /// #1252: a position may hold alternatives (stacked synonyms), any of
    /// which matches there.
    #[test]
    fn any_alternative_matches_at_its_position() {
        let reader = index(Arc::new(whitespace_analyzer()), DOGS);
        assert_eq!(
            matches(reader.as_ref(), &[&["a"], &["big", "large"], &["dog"]], 0),
            vec![(0, 1), (1, 1)]
        );
        assert_eq!(
            matches(reader.as_ref(), &[&["a"], &["big", "large"], &["dog"]], 1),
            vec![(0, 1), (1, 1), (4, 1)]
        );
    }

    /// An alternative missing from the index does not rule the phrase out;
    /// only a position whose alternatives are all missing does.
    #[test]
    fn a_position_matches_nothing_only_when_every_alternative_is_missing() {
        let reader = index(Arc::new(whitespace_analyzer()), DOGS);
        assert_eq!(
            matches(
                reader.as_ref(),
                &[&["a"], &["big", "enormous"], &["dog"]],
                0
            ),
            vec![(0, 1)]
        );
        assert!(
            matches(
                reader.as_ref(),
                &[&["a"], &["enormous", "tiny"], &["dog"]],
                0
            )
            .is_empty()
        );
    }

    /// With synonyms stacked at index time, "big" and "large" share one
    /// position; the phrase occurs once there, not once per alternative.
    #[test]
    fn stacked_alternatives_count_one_occurrence() {
        let mut dict = SynonymDictionary::new(None).unwrap();
        dict.add_synonym_group(vec!["big".to_string(), "large".to_string()]);
        let analyzer =
            whitespace_analyzer().add_filter(Arc::new(SynonymGraphFilter::new(dict, true)));
        let reader = index(Arc::new(analyzer), &["a big dog", "a large dog"]);

        let found = PhraseMatcher::find_phrase_matches(
            reader.as_ref(),
            "body",
            &slots(&[&["a"], &["big", "large"], &["dog"]]),
            0,
        )
        .unwrap();
        let found: Vec<(u64, u32, Vec<u64>)> = found
            .into_iter()
            .map(|m| (m.doc_id, m.phrase_freq, m.positions))
            .collect();
        assert_eq!(found, vec![(0, 1, vec![0]), (1, 1, vec![0])]);
    }

    /// A position count, not a term count, decides whether positions are
    /// needed and how the phrase is described.
    #[test]
    fn alternatives_are_one_position() {
        let query = PhraseQuery::from_positions("body", slots(&[&["big", "large"], &["dog"]]));
        let mut fields = std::collections::HashSet::new();
        query.collect_positional_field_refs(&mut fields);
        assert!(fields.contains("body"));

        let single = PhraseQuery::from_positions("body", slots(&[&["big", "large"]]));
        let mut fields = std::collections::HashSet::new();
        single.collect_positional_field_refs(&mut fields);
        assert!(fields.is_empty(), "one position needs no positions");

        assert_ne!(query.cache_key(), single.cache_key());
        let mut highlight = Vec::new();
        query.collect_highlight_terms(None, &mut highlight);
        match highlight.as_slice() {
            [HighlightTerm::Phrase { positions, slop: 0 }] => {
                assert_eq!(positions, &slots(&[&["big", "large"], &["dog"]]))
            }
            other => panic!("expected one Phrase, got {other:?}"),
        }
    }

    #[test]
    fn test_phrase_query_creation() {
        let query = PhraseQuery::new("content", vec!["hello".to_string(), "world".to_string()]);

        assert_eq!(query.field(), "content");
        assert_eq!(query.positions(), slots(&[&["hello"], &["world"]]));
        assert_eq!(query.slop(), 0);
        assert_eq!(query.boost(), 1.0);
    }

    #[test]
    fn test_phrase_query_from_phrase() {
        let query = PhraseQuery::from_phrase("content", "hello world test");

        assert_eq!(query.field(), "content");
        assert_eq!(
            query.positions(),
            slots(&[&["hello"], &["world"], &["test"]])
        );
    }

    #[test]
    fn test_phrase_query_with_boost() {
        let query = PhraseQuery::new("content", vec!["hello".to_string()]).with_boost(2.5);

        assert_eq!(query.boost(), 2.5);
    }

    #[test]
    fn test_phrase_query_with_slop() {
        let query = PhraseQuery::new("content", vec!["hello".to_string(), "world".to_string()])
            .with_slop(2);

        assert_eq!(query.slop(), 2);
    }
}
