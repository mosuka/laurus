//! Issue #1921: a read of a vector segment that fails is not taken as the
//! part being absent.
//!
//! Since Issue #1905 the lexical segment reader returns the error of a part
//! that exists but fails to open, and Issue #1906 did the same for the
//! lexical search side. These tests check the vector side:
//!
//! - a segment loaded while one of its reads fails either fails to load, or
//!   loads the same reader as one whose reads all succeed;
//! - a field without a record in `segments.json` keeps no dimension that an
//!   open could not check against its segments' headers;
//! - `ManagedVectorIndex::reader` answers from the writer's vectors only when
//!   the written segment is absent.

use std::io::{Read, Seek, SeekFrom};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::error::{LaurusError, Result};
use crate::storage::manifest::test_support::FailOn;
use crate::storage::manifest::{load_checksummed_json, save_checksummed_json};
use crate::storage::memory::MemoryStorage;
use crate::storage::{
    FileMetadata, LoadingMode, LockManager, Storage, StorageInput, StorageOutput,
};
use crate::vector::core::distance::DistanceMetric;
use crate::vector::core::vector::Vector;
use crate::vector::index::config::{
    FlatIndexConfig, HnswIndexConfig, IvfIndexConfig, VectorIndexTypeConfig,
};
use crate::vector::index::flat::reader::FlatVectorIndexReader;
use crate::vector::index::flat::writer::FlatIndexWriter;
use crate::vector::index::hnsw::reader::HnswIndexReader;
use crate::vector::index::hnsw::searcher::HnswSearcher;
use crate::vector::index::hnsw::writer::HnswIndexWriter;
use crate::vector::index::ivf::reader::IvfIndexReader;
use crate::vector::index::ivf::writer::IvfIndexWriter;
use crate::vector::reader::VectorIndexReader;
use crate::vector::search::filter_set::FilterSet;
use crate::vector::search::searcher::{VectorIndexQuery, VectorIndexSearcher};
use crate::vector::writer::{VectorIndexWriter, VectorIndexWriterConfig};
use crate::{Document, Engine, FieldOption, HnswOption, Schema, TextOption};

const DIM: usize = 4;

/// A [`StorageInput`] that fails the `fail_at`-th non-empty `read` of every
/// input its storage opened, counting from 1, and counts the reads and the
/// failures. It cannot be cloned and exposes no slice, as a buffered
/// `FileInput` (`FileStorage` with `use_mmap: false`), the input whose reads
/// can fail after the open.
#[derive(Debug)]
pub(crate) struct FailReadInput {
    inner: Box<dyn StorageInput>,
    fail_at: usize,
    reads: Arc<AtomicUsize>,
    failures: Arc<AtomicUsize>,
}

impl FailReadInput {
    /// An input over `inner` that fails its `fail_at`-th non-empty read.
    pub(crate) fn new(inner: Box<dyn StorageInput>, fail_at: usize) -> Self {
        Self {
            inner,
            fail_at,
            reads: Arc::new(AtomicUsize::new(0)),
            failures: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl Read for FailReadInput {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if !buf.is_empty() {
            let read = self.reads.fetch_add(1, Ordering::SeqCst) + 1;
            if read == self.fail_at {
                self.failures.fetch_add(1, Ordering::SeqCst);
                return Err(std::io::Error::other("injected read failure"));
            }
        }
        self.inner.read(buf)
    }
}

impl Seek for FailReadInput {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.inner.seek(pos)
    }
}

impl StorageInput for FailReadInput {
    fn size(&self) -> Result<u64> {
        self.inner.size()
    }

    fn clone_input(&self) -> Result<Box<dyn StorageInput>> {
        Err(LaurusError::storage("a buffered input cannot be cloned"))
    }

    fn close(&mut self) -> Result<()> {
        self.inner.close()
    }
}

/// A [`Storage`] over `inner` whose inputs of the files whose name contains
/// `target` are [`FailReadInput`]s, loading as `mode`.
#[derive(Debug)]
struct FailRead {
    inner: Arc<dyn Storage>,
    target: &'static str,
    mode: LoadingMode,
    fail_at: usize,
    reads: Arc<AtomicUsize>,
    failures: Arc<AtomicUsize>,
}

impl FailRead {
    fn new(
        inner: Arc<dyn Storage>,
        target: &'static str,
        mode: LoadingMode,
        fail_at: usize,
    ) -> Self {
        Self {
            inner,
            target,
            mode,
            fail_at,
            reads: Arc::new(AtomicUsize::new(0)),
            failures: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl Storage for FailRead {
    fn loading_mode(&self) -> LoadingMode {
        self.mode
    }
    fn open_input(&self, name: &str) -> Result<Box<dyn StorageInput>> {
        let input = self.inner.open_input(name)?;
        if !name.contains(self.target) {
            return Ok(input);
        }
        Ok(Box::new(FailReadInput {
            inner: input,
            fail_at: self.fail_at,
            reads: Arc::clone(&self.reads),
            failures: Arc::clone(&self.failures),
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
    fn try_file_exists(&self, name: &str) -> Result<bool> {
        self.inner.try_file_exists(name)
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

fn memory_storage() -> Arc<dyn Storage> {
    Arc::new(MemoryStorage::new(Default::default()))
}

/// 32 vectors of field `f`, for doc ids 0 to 31.
fn vectors() -> Vec<(u64, String, Vector)> {
    (0..32u64)
        .map(|i| {
            let f = i as f32;
            (
                i,
                "f".to_string(),
                Vector::new(vec![f, f + 1.0, (f * 0.5).sin(), 1.0]),
            )
        })
        .collect()
}

/// The kinds of segment a field stores, each with its file name, a writer of
/// segment `seg` and a loader that describes the loaded reader: its vector
/// count and, for HNSW, whether it has a graph and what a search filtered to
/// documents 0 and 1 finds.
type Load = fn(Arc<dyn Storage>) -> Result<String>;
type Write = fn(Arc<dyn Storage>) -> Result<()>;

fn kinds() -> [(&'static str, Write, Load); 3] {
    fn write(mut writer: impl VectorIndexWriter) -> Result<()> {
        writer.add_vectors(vectors())?;
        writer.finalize()?;
        writer.write()
    }
    [
        (
            "seg.flat",
            |storage| {
                let config = FlatIndexConfig {
                    dimension: DIM,
                    ..Default::default()
                };
                write(FlatIndexWriter::with_storage(
                    config,
                    VectorIndexWriterConfig::default(),
                    "seg",
                    storage,
                )?)
            },
            |storage| {
                let reader = FlatVectorIndexReader::load(storage, "seg", DistanceMetric::Cosine)?;
                Ok(format!("{} vectors", reader.vector_count()))
            },
        ),
        (
            "seg.hnsw",
            |storage| {
                let config = HnswIndexConfig {
                    dimension: DIM,
                    m: 8,
                    ef_construction: 32,
                    ..Default::default()
                };
                write(HnswIndexWriter::with_storage(
                    config,
                    VectorIndexWriterConfig::default(),
                    "seg",
                    storage,
                )?)
            },
            |storage| {
                let reader = Arc::new(HnswIndexReader::load(
                    storage,
                    "seg",
                    DistanceMetric::Cosine,
                )?);
                let (count, graph) = (reader.vector_count(), reader.graph.is_some());
                // Near documents 30 and 31, filtered to documents 0 and 1.
                let mut query = VectorIndexQuery::new(Vector::new(vec![30.0, 31.0, 0.0, 1.0]));
                query.field_name = Some("f".to_string());
                query.params.top_k = 2;
                query.filter = Some(Arc::new(FilterSet::from_doc_ids(&[0, 1])));
                let mut hits: Vec<u64> = HnswSearcher::new(reader)?
                    .search(&query)?
                    .results
                    .iter()
                    .map(|hit| hit.doc_id)
                    .collect();
                hits.sort_unstable();
                Ok(format!(
                    "{count} vectors, graph {graph}, filtered search finds {hits:?}"
                ))
            },
        ),
        (
            "seg.ivf",
            |storage| {
                let config = IvfIndexConfig {
                    dimension: DIM,
                    n_clusters: 2,
                    n_probe: 1,
                    ..Default::default()
                };
                write(IvfIndexWriter::with_storage(
                    config,
                    VectorIndexWriterConfig::default(),
                    "seg",
                    storage,
                )?)
            },
            |storage| {
                let reader = IvfIndexReader::load(storage, "seg", DistanceMetric::Cosine)?;
                Ok(format!("{} vectors", reader.vector_count()))
            },
        ),
    ]
}

/// A segment loaded while one of its reads fails either fails to load, or
/// loads what a load whose reads all succeed loads: the same number of
/// vectors and, for HNSW, a graph. Before Issue #1921 a failed read of the
/// HNSW graph flag loaded a reader without its graph, which searches every
/// vector and applies no filter.
#[test]
fn a_failed_read_of_a_segment_loads_nothing_less() {
    let mut wrong = Vec::new();
    for (file, write, load) in kinds() {
        for mode in [LoadingMode::Eager, LoadingMode::Lazy] {
            let inner = memory_storage();
            write(Arc::clone(&inner)).unwrap();
            let counting = Arc::new(FailRead::new(Arc::clone(&inner), file, mode, usize::MAX));
            let expected = load(counting.clone()).unwrap();
            let reads = counting.reads.load(Ordering::SeqCst);
            assert!(reads > 0, "{file} {mode:?}: no read counted");
            for fail_at in 1..=reads {
                let failing = Arc::new(FailRead::new(Arc::clone(&inner), file, mode, fail_at));
                let loaded = load(failing.clone());
                let injected = failing.failures.load(Ordering::SeqCst);
                match loaded {
                    _ if injected != 1 => wrong.push(format!(
                        "{file} {mode:?} read {fail_at}: {injected} failures injected"
                    )),
                    Ok(loaded) if loaded != expected => wrong.push(format!(
                        "{file} {mode:?} read {fail_at}: loaded {loaded}, not {expected}"
                    )),
                    _ => {}
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

const MANIFEST: &str = "vector/vec/segments.json";

fn schema(dimension: usize) -> Schema {
    let mut schema = Schema::new();
    schema.fields.insert(
        "vec".to_string(),
        FieldOption::Hnsw(HnswOption::new(dimension)),
    );
    schema.fields.insert(
        "title".to_string(),
        FieldOption::Text(TextOption::default()),
    );
    schema
}

async fn engine(storage: Arc<dyn Storage>, dimension: usize) -> Result<Engine> {
    Engine::builder(storage, schema(dimension)).build().await
}

/// A field without a record in `segments.json` (an index written before
/// Issue #1547) is refused under another dimension than its segments'
/// headers give. An open during which a header could not be read keeps no
/// record of the dimension it could not check, so a later open under that
/// dimension is still refused.
#[tokio::test]
async fn a_field_without_a_record_keeps_no_dimension_it_could_not_check() {
    let inner = memory_storage();
    let written = engine(Arc::clone(&inner), 8).await.unwrap();
    for i in 0..8u64 {
        let vector: Vec<f32> = (0..8).map(|d| ((i * 7 + d) % 11) as f32 + 1.0).collect();
        let doc = Document::builder()
            .add_text("title", "rust")
            .add_vector("vec", vector)
            .build();
        written.put_document(&format!("d{i}"), doc).await.unwrap();
    }
    written.commit().await.unwrap();
    drop(written);

    let (mut manifest, _) =
        load_checksummed_json::<serde_json::Value>(inner.as_ref(), MANIFEST, None)
            .unwrap()
            .unwrap();
    assert!(manifest["field"].is_object(), "{manifest}");
    manifest.as_object_mut().unwrap().remove("field");
    save_checksummed_json(inner.as_ref(), MANIFEST, None, &manifest).unwrap();
    let refused = |result: Result<Engine>| {
        matches!(result, Err(LaurusError::InvalidArgument(ref message))
            if message.contains("written with dimension 8"))
    };
    assert!(refused(engine(Arc::clone(&inner), 4).await));

    // An open while the segment's file cannot be opened, then a commit.
    let failing = Arc::new(FailOn::open(Arc::clone(&inner), ".hnsw"));
    let opened = engine(failing.clone(), 4).await;
    let injected = failing.failures.load(Ordering::SeqCst);
    failing.armed.store(false, Ordering::SeqCst);
    let mut wrong = Vec::new();
    if injected == 0 {
        wrong.push("no failure injected".to_string());
    }
    if let Ok(opened) = opened {
        let doc = Document::builder().add_text("title", "go").build();
        opened.put_document("t0", doc).await.unwrap();
        opened.commit().await.unwrap();
        drop(opened);
    }
    let record = load_checksummed_json::<serde_json::Value>(inner.as_ref(), MANIFEST, None)
        .unwrap()
        .unwrap()
        .0
        .get("field")
        .cloned();
    if let Some(record) = record.filter(|record| record["dimension"] != 8) {
        wrong.push(format!("recorded {record}"));
    }
    let later = engine(Arc::clone(&inner), 4).await;
    if !refused(later) {
        wrong.push("a later open under dimension 4 is not refused".to_string());
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// `ManagedVectorIndex::reader` reads the written segment, and answers from
/// the writer's vectors only while it has not been written. A written
/// segment that fails to load is an error, not the writer's vectors.
#[test]
fn a_managed_index_reads_from_the_writer_only_before_it_writes() {
    let inner = memory_storage();
    let failing = Arc::new(FailOn::open(Arc::clone(&inner), "managed.hnsw"));
    let armed = |on: bool| failing.armed.store(on, Ordering::SeqCst);
    armed(false);
    let config = VectorIndexTypeConfig::HNSW(HnswIndexConfig {
        dimension: DIM,
        m: 8,
        ef_construction: 32,
        ..Default::default()
    });
    let mut index = super::ManagedVectorIndex::new(config, failing.clone(), "managed").unwrap();
    index.add_vectors(vectors()).unwrap();
    index.finalize().unwrap();

    let mut wrong = Vec::new();
    let is_hnsw = |reader: &Arc<dyn VectorIndexReader>| {
        reader.as_any().downcast_ref::<HnswIndexReader>().is_some()
    };
    // Not written: the writer's vectors.
    match index.reader() {
        Ok(reader) if reader.vector_count() == 32 && !is_hnsw(&reader) => {}
        Ok(reader) => wrong.push(format!(
            "before the write: {} vectors, an HNSW reader: {}",
            reader.vector_count(),
            is_hnsw(&reader)
        )),
        Err(e) => wrong.push(format!("before the write: Err({e})")),
    }
    index.write().unwrap();
    match index.reader() {
        Ok(reader) if is_hnsw(&reader) => {}
        Ok(_) => wrong.push("after the write: not an HNSW reader".to_string()),
        Err(e) => wrong.push(format!("after the write: Err({e})")),
    }
    armed(true);
    let failed = index.reader();
    let injected = failing.failures.load(Ordering::SeqCst);
    if injected == 0 || failed.is_ok() {
        wrong.push(format!(
            "a load that fails: {injected} failures injected, {}",
            match &failed {
                Ok(reader) => format!(
                    "Ok, {} vectors, an HNSW reader: {}",
                    reader.vector_count(),
                    is_hnsw(reader)
                ),
                Err(e) => format!("Err({e})"),
            }
        ));
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
