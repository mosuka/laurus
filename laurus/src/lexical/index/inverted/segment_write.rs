//! The write of a full buffer as a segment, on a thread of its own while the
//! writer fills the next buffer (Issue #2057). At most two are written at a time
//! (Issue #2067).
//!
//! Until the segment is written, what the writer needs to know of its
//! documents comes from the buffer, which does not change any more. The
//! thread drops the buffer once a reader over the segment replaces it. A
//! write that fails keeps it: the writer makes the write again when it next
//! waits for it ([`SegmentWrite::finish`]), so no document is lost.
//!
//! The thread is not one of rayon's: the writer may itself run on one, and
//! would then wait for a task that no thread is left to run.

use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::thread::JoinHandle;

use parking_lot::Mutex;

use crate::error::{LaurusError, Result};
use crate::lexical::index::inverted::document_buffer::{DocumentBuffer, WrittenPostings};
use crate::lexical::index::inverted::flushed_segments::TermLookup;
use crate::lexical::index::inverted::reader::SegmentReader;
use crate::lexical::index::inverted::segment::SegmentInfo;
use crate::lexical::index::inverted::writer::InvertedIndexWriterConfig;
use crate::storage::Storage;

/// How far a write is.
#[derive(Debug)]
enum State {
    /// Not written yet: the thread is at it, failed with an error, or
    /// panicked, or there is none.
    Buffered(Arc<DocumentBuffer>, Option<LaurusError>),
    /// Written, with a reader over the segment.
    Written(Box<SegmentReader>, WrittenPostings),
}

/// What the write needs, shared with its thread.
#[derive(Debug)]
struct Job {
    info: SegmentInfo,
    storage: Arc<dyn Storage>,
    config: Arc<InvertedIndexWriterConfig>,
    state: Mutex<State>,
}

/// A buffer being written as a segment. See the [module docs](self).
///
/// Dropping it waits for the thread, so nothing writes to the storage once
/// the writer that started it is gone. What the thread wrote stays, for the
/// next open to sweep.
#[derive(Debug)]
pub(crate) struct SegmentWrite {
    job: Arc<Job>,
    #[cfg(not(target_arch = "wasm32"))]
    thread: Option<JoinHandle<()>>,
}

impl SegmentWrite {
    /// Start to write `buffer` as the segment that `info` describes. Where
    /// there is no thread to be had, [`Self::finish`] writes it.
    ///
    /// # Arguments
    ///
    /// * `buffer` - The documents.
    /// * `info` - The segment's description, with its name.
    /// * `storage` - Where the segment goes.
    /// * `config` - The configuration of the writer that filled the buffer.
    pub(crate) fn start(
        buffer: DocumentBuffer,
        info: SegmentInfo,
        storage: Arc<dyn Storage>,
        config: Arc<InvertedIndexWriterConfig>,
    ) -> Self {
        let job = Arc::new(Job {
            info,
            storage,
            config,
            state: Mutex::new(State::Buffered(Arc::new(buffer), None)),
        });
        #[cfg(not(target_arch = "wasm32"))]
        let thread = {
            let shared = job.clone();
            std::thread::Builder::new()
                .name("laurus-flush".to_string())
                .spawn(move || shared.run())
                .inspect_err(|e| log::warn!("no thread to write a segment on: {e}"))
                .ok()
        };
        SegmentWrite {
            job,
            #[cfg(not(target_arch = "wasm32"))]
            thread,
        }
    }

    /// The segment's description.
    pub(crate) fn info(&self) -> &SegmentInfo {
        &self.job.info
    }

    /// The buffer, or `None` once the segment is written and its files hold
    /// the documents.
    pub(crate) fn buffer(&self) -> Option<Arc<DocumentBuffer>> {
        match &*self.job.state.lock() {
            State::Buffered(buffer, _) => Some(buffer.clone()),
            State::Written(..) => None,
        }
    }

    /// The ids of the documents that hold a term, deleted ones included, in
    /// ascending order.
    ///
    /// # Errors
    ///
    /// Returns an error if reading the written segment fails.
    pub(crate) fn doc_ids_by_term(&self, lookup: &TermLookup<'_>) -> Result<Vec<u64>> {
        match &*self.job.state.lock() {
            State::Buffered(buffer, _) => Ok(buffer.doc_ids_by_term(lookup.field, lookup.term)),
            State::Written(reader, _) => lookup.doc_ids_in(reader),
        }
    }

    /// Wait for the segment to be written. If the thread did not manage to,
    /// write it on this one.
    ///
    /// # Errors
    ///
    /// Returns the error of this thread's write. The documents are kept, and
    /// calling this again makes the write once more.
    ///
    /// # Panics
    ///
    /// If this thread's write panics. The documents are kept then too.
    pub(crate) fn finish(&mut self) -> Result<()> {
        self.join();
        let state = &self.job.state;
        let (buffer, error) = match &mut *state.lock() {
            State::Written(..) => return Ok(()),
            State::Buffered(buffer, error) => (buffer.clone(), error.take()),
        };
        if let Some(error) = error {
            log::warn!(
                "writing segment {} failed, writing it again: {error}",
                self.job.info.segment_id
            );
        }
        let (reader, written) = self.job.write(&buffer)?;
        *state.lock() = State::Written(reader, written);
        Ok(())
    }

    /// The reader over the segment, its description, and what its postings
    /// came to.
    ///
    /// # Panics
    ///
    /// If [`Self::finish`] did not succeed before.
    pub(crate) fn into_written(self) -> (SegmentReader, SegmentInfo, WrittenPostings) {
        let job = self.job.clone();
        // The thread is done, and drops its share of the job at the latest
        // when it is joined.
        drop(self);
        let job = Arc::into_inner(job).expect("nothing else holds a finished write");
        match job.state.into_inner() {
            State::Written(reader, written) => (*reader, job.info, written),
            State::Buffered(..) => unreachable!("the write is finished"),
        }
    }

    /// Wait for the thread, if there is one.
    fn join(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(thread) = self.thread.take() {
            // One that panicked left the buffer, as a failed one does.
            let _ = thread.join();
        }
    }
}

impl Drop for SegmentWrite {
    fn drop(&mut self) {
        self.join();
    }
}

impl Job {
    /// Write the segment and leave the outcome in `state`.
    #[cfg(not(target_arch = "wasm32"))]
    fn run(&self) {
        let buffer = match &*self.state.lock() {
            State::Buffered(buffer, _) => buffer.clone(),
            State::Written(..) => return,
        };
        let outcome = match self.write(&buffer) {
            Ok((reader, written)) => State::Written(reader, written),
            Err(error) => State::Buffered(buffer.clone(), Some(error)),
        };
        let replaced = std::mem::replace(&mut *self.state.lock(), outcome);
        // The last of a written buffer goes here, out of the lock.
        drop((replaced, buffer));
    }

    fn write(&self, buffer: &DocumentBuffer) -> Result<(Box<SegmentReader>, WrittenPostings)> {
        let (_, written) =
            buffer.write_segment(self.storage.as_ref(), &self.config, &self.info.segment_id)?;
        let reader = SegmentReader::open(self.info.clone(), self.storage.clone())?
            // `_id` lookups against this segment take the `.post`-less
            // scan only if the part is lost, but keep the analyzer
            // invariant uniform (Issue #1196).
            .with_analyzer(self.config.analyzer.clone());
        // Built here so that the puts to come do not wait for it (Issue
        // #2059). It only saves work, so the segment counts as written without
        // it: the next lookup builds it, or reports why it cannot.
        if let Err(error) = reader.id_filter() {
            log::warn!(
                "no filter over the ids of segment {} yet: {error}",
                self.info.segment_id
            );
        }
        Ok((Box::new(reader), written))
    }
}
