//! Issue #1853: a `Lazy` segment holds no rerank sidecar bytes on the heap.
//!
//! An HNSW segment with `rerank_storage: Some(F32)` is opened from mmap
//! (`Lazy`) and from buffered I/O (`Eager`), and the heap the open reader
//! keeps is counted by a `#[global_allocator]` that tracks live bytes. The
//! sidecar's share is the difference against the same segment without a
//! sidecar. Under `Eager` it holds the payload (`count × dim × 4` bytes)
//! and the lookup tables; under `Lazy` the lookup tables alone.
//!
//! The counter is process-wide, so this binary holds a single test. The
//! segment's shape can be raised for a measurement with
//! `SIDECAR_HEAP_DIM` and `SIDECAR_HEAP_COUNT` (128 and 2,000 by default);
//! `--nocapture` prints the numbers.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

use laurus::storage::file::FileStorageConfig;
use laurus::storage::{Storage, StorageConfig, StorageFactory};
use laurus::vector::core::distance::DistanceMetric;
use laurus::vector::core::rerank::RerankStorageKind;
use laurus::vector::core::vector::Vector;
use laurus::vector::index::VectorIndex;
use laurus::vector::index::config::HnswIndexConfig;
use laurus::vector::index::hnsw::HnswIndex;
use tempfile::TempDir;

/// Tracks the bytes currently allocated.
struct LiveBytes;

static LIVE: AtomicI64 = AtomicI64::new(0);

// SAFETY: forwards every call to the system allocator unchanged.
unsafe impl GlobalAlloc for LiveBytes {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LIVE.fetch_add(layout.size() as i64, Ordering::Relaxed);
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        LIVE.fetch_add(layout.size() as i64, Ordering::Relaxed);
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        LIVE.fetch_add(new_size as i64 - layout.size() as i64, Ordering::Relaxed);
        // SAFETY: same contract as the caller's.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as i64, Ordering::Relaxed);
        // SAFETY: same contract as the caller's.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: LiveBytes = LiveBytes;

const FIELD: &str = "embedding";

fn env_or(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn values(seed: u64, dim: usize) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..dim)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn config(dim: usize, sidecar: bool) -> HnswIndexConfig {
    HnswIndexConfig {
        dimension: dim,
        distance_metric: DistanceMetric::Cosine,
        rerank_storage: sidecar.then_some(RerankStorageKind::F32),
        ..Default::default()
    }
}

fn storage(dir: &TempDir, mmap: bool) -> Arc<dyn Storage> {
    let mut config = FileStorageConfig::new(dir.path());
    config.use_mmap = mmap;
    StorageFactory::create(StorageConfig::File(config)).unwrap()
}

/// Heap bytes an open reader of the segment in `dir` keeps.
fn held_by_reader(dir: &TempDir, mmap: bool, dim: usize, sidecar: bool) -> i64 {
    let storage = storage(dir, mmap);
    let before = LIVE.load(Ordering::SeqCst);
    let index = HnswIndex::open(storage, "hnsw", config(dim, sidecar)).unwrap();
    let reader = index.reader().unwrap();
    let held = LIVE.load(Ordering::SeqCst) - before;
    assert_eq!(reader.stats().dimension, dim);
    drop(reader);
    drop(index);
    held
}

#[test]
fn a_lazy_reader_holds_no_sidecar_bytes_on_the_heap() {
    let dim = env_or("SIDECAR_HEAP_DIM", 128);
    let count = env_or("SIDECAR_HEAP_COUNT", 2_000) as u64;
    let payload = count as i64 * dim as i64 * 4;

    // The same vectors, with and without a sidecar.
    let dirs: Vec<(bool, TempDir)> = [false, true]
        .into_iter()
        .map(|sidecar| {
            let dir = TempDir::new().unwrap();
            let index =
                HnswIndex::create(storage(&dir, true), "hnsw", config(dim, sidecar)).unwrap();
            let mut writer = index.writer().unwrap();
            writer
                .build(
                    (0..count)
                        .map(|i| (i, FIELD.to_string(), Vector::new(values(i, dim))))
                        .collect(),
                )
                .unwrap();
            writer.finalize().unwrap();
            writer.write().unwrap();
            (sidecar, dir)
        })
        .collect();

    let mut sidecar_share = Vec::new();
    for (mode, mmap) in [("Eager", false), ("Lazy", true)] {
        let held: Vec<i64> = dirs
            .iter()
            .map(|(sidecar, dir)| held_by_reader(dir, mmap, dim, *sidecar))
            .collect();
        eprintln!(
            "{mode}: a reader holds {} bytes without the sidecar, {} with it \
             ({count} vectors of {dim} dimensions; payload {payload} bytes)",
            held[0], held[1]
        );
        sidecar_share.push((mode, held[1] - held[0]));
    }
    let (eager, lazy) = (sidecar_share[0].1, sidecar_share[1].1);
    eprintln!("the sidecar's share: Eager {eager} bytes, Lazy {lazy} bytes");
    assert!(
        eager >= payload,
        "Eager copies the payload: {eager} bytes for a {payload}-byte payload"
    );
    assert!(
        lazy < payload / 4,
        "Lazy keeps only the lookup tables: {lazy} bytes for a {payload}-byte payload"
    );
}
