//! The segments a writer has flushed since its last commit, and how it finds
//! documents in them by a term (Issues #1016, #2059).
//!
//! No other reader knows these segments yet, so the writer looks the `_id` of
//! every put up in them, to find the versions the put replaces. Their number
//! grows with every flush until the commit, so an `_id` is not looked up in
//! each: one filter over all their `_id` keys answers for an id that none of
//! them holds, and each segment's own filter for the segments that do not
//! hold it.

use parking_lot::Mutex;

use crate::error::Result;
use crate::lexical::index::inverted::id_filter::{GrowingIdFilter, ID_FIELD, id_key_hash};
use crate::lexical::index::inverted::reader::SegmentReader;
use crate::lexical::index::structures::dictionary::term_key;

/// A term to look up in several segments.
#[derive(Debug)]
pub(crate) struct TermLookup<'a> {
    pub(crate) field: &'a str,
    pub(crate) term: &'a str,
    /// What the filters over `_id` keys are asked with; `None` in any other
    /// field.
    id_hash: Option<u64>,
}

impl<'a> TermLookup<'a> {
    /// The lookup of the term `field:term`.
    pub(crate) fn new(field: &'a str, term: &'a str) -> Self {
        let id_hash = (field == ID_FIELD).then(|| id_key_hash(&term_key(field, term)));
        TermLookup {
            field,
            term,
            id_hash,
        }
    }

    /// The ids of the documents of `segment` that hold the term, in ascending
    /// order.
    ///
    /// # Errors
    ///
    /// Returns an error if reading the segment fails.
    pub(crate) fn doc_ids_in(&self, segment: &SegmentReader) -> Result<Vec<u64>> {
        #[cfg(test)]
        test_hooks::record_asked();
        if let Some(id_hash) = self.id_hash
            && let Some(filter) = segment.id_filter()?
            && !filter.may_contain(id_hash)
        {
            return Ok(Vec::new());
        }
        #[cfg(test)]
        test_hooks::record_lookup();
        let mut doc_ids = Vec::new();
        if let Some(mut postings) = segment.postings(self.field, self.term)? {
            while postings.next()? {
                doc_ids.push(postings.doc_id());
            }
        }
        Ok(doc_ids)
    }
}

/// The segments, in the order they were flushed, with a filter over their
/// `_id` keys. See the [module docs](self).
#[derive(Debug, Default)]
pub(crate) struct FlushedSegments {
    segments: Vec<SegmentReader>,
    ids: Mutex<CoveredIds>,
}

/// The filter over the `_id` keys of the first `segments` segments.
///
/// It takes those of a segment at the first `_id` lookup after the flush, not
/// at the flush: a commit flushes a segment only to let go of it.
#[derive(Debug, Default)]
struct CoveredIds {
    filter: GrowingIdFilter,
    segments: usize,
    /// The positions of those among them without a term dictionary, which may
    /// hold any id (Issue #1196).
    without_dictionary: Vec<usize>,
}

impl CoveredIds {
    /// Take the keys of the segments that are not covered yet.
    fn cover(&mut self, segments: &[SegmentReader]) -> Result<()> {
        while let Some(segment) = segments.get(self.segments) {
            // After an error the segment is not covered, and the next lookup
            // tries again. The keys taken before it do no harm.
            match segment.term_dictionary()? {
                Some(dictionary) => self.filter.add_keys_of(&dictionary)?,
                None => self.without_dictionary.push(self.segments),
            }
            self.segments += 1;
        }
        Ok(())
    }
}

impl FlushedSegments {
    /// Add a segment just flushed.
    pub(crate) fn push(&mut self, segment: SegmentReader) {
        self.segments.push(segment);
    }

    /// Let go of all segments: a commit published them, or a rollback
    /// discarded them.
    pub(crate) fn clear(&mut self) {
        *self = Self::default();
    }

    /// The documents that hold a term, deleted ones included.
    ///
    /// # Arguments
    ///
    /// * `lookup` - The term.
    ///
    /// # Returns
    ///
    /// Each document's segment id and doc id, in the order of the segments
    /// and ascending in each.
    ///
    /// # Errors
    ///
    /// Returns an error if reading a segment fails.
    pub(crate) fn doc_ids_by_term(&self, lookup: &TermLookup<'_>) -> Result<Vec<(&str, u64)>> {
        let mut found = Vec::new();
        let mut look_into = |segment| -> Result<()> {
            let segment_id = segment_id(segment);
            let doc_ids = lookup.doc_ids_in(segment)?;
            found.extend(doc_ids.into_iter().map(|doc_id| (segment_id, doc_id)));
            Ok(())
        };
        match self.unfiltered(lookup)? {
            Some(positions) => positions
                .into_iter()
                .try_for_each(|position| look_into(&self.segments[position]))?,
            None => self.segments.iter().try_for_each(look_into)?,
        }
        Ok(found)
    }

    /// For an `_id` that the filter has never seen, the positions of the
    /// segments it does not answer for, usually none. `None` when every
    /// segment is to be asked.
    fn unfiltered(&self, lookup: &TermLookup<'_>) -> Result<Option<Vec<usize>>> {
        let Some(id_hash) = lookup.id_hash else {
            return Ok(None);
        };
        let mut ids = self.ids.lock();
        ids.cover(&self.segments)?;
        let absent = !ids.filter.may_contain(id_hash);
        Ok(absent.then(|| ids.without_dictionary.clone()))
    }
}

fn segment_id(segment: &SegmentReader) -> &str {
    &segment.segment_info().segment_id
}

#[cfg(test)]
pub(crate) mod test_hooks {
    use std::cell::Cell;

    thread_local! {
        static ASKED: Cell<usize> = const { Cell::new(0) };
        static LOOKUPS: Cell<usize> = const { Cell::new(0) };
    }

    /// A segment asked for a term: its own filter first, in the case of an
    /// `_id`.
    pub(super) fn record_asked() {
        ASKED.with(|count| count.set(count.get() + 1));
    }

    /// A term looked up in a segment, past the filters.
    pub(super) fn record_lookup() {
        LOOKUPS.with(|count| count.set(count.get() + 1));
    }

    /// How many segments were asked for a term on this thread since the last
    /// call, which resets the counts, and in how many it was looked up.
    pub(crate) fn take_counts() -> (usize, usize) {
        let asked = ASKED.with(|count| count.replace(0));
        (asked, LOOKUPS.with(|count| count.replace(0)))
    }
}
