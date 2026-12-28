//! Issue #2076: the heap that building the index of a merged vector segment
//! takes.
//!
//! The counter is a process-wide `#[global_allocator]`, so the tests of
//! this binary run one at a time.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use laurus::storage::file::{FileStorage, FileStorageConfig};
use laurus::vector::core::quantization::{PqParams, QuantizationMethod};
use laurus::vector::core::vector::Vector;
use laurus::vector::index::config::{HnswIndexConfig, IvfIndexConfig};
use laurus::vector::index::hnsw::writer::HnswIndexWriter;
use laurus::vector::index::ivf::writer::IvfIndexWriter;
use laurus::vector::index::pq_codebook::SharedPqCodebook;
use laurus::vector::writer::{VectorIndexWriter, VectorIndexWriterConfig};

/// Counts the bytes allocated and not yet freed, and the most there were.
struct LiveBytes;

static LIVE: AtomicI64 = AtomicI64::new(0);
static PEAK: AtomicI64 = AtomicI64::new(0);

fn grow(bytes: i64) {
    let live = LIVE.fetch_add(bytes, Ordering::Relaxed) + bytes;
    PEAK.fetch_max(live, Ordering::Relaxed);
}

// SAFETY: forwards every call to the system allocator unchanged.
unsafe impl GlobalAlloc for LiveBytes {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        grow(layout.size() as i64);
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        grow(layout.size() as i64);
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        grow(new_size as i64 - layout.size() as i64);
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

/// Runs this binary's tests one at a time, since they read one counter.
fn serial() -> MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The most bytes alive while `run` runs, beyond those alive before it.
fn peak_rise(run: impl FnOnce()) -> i64 {
    let before = LIVE.load(Ordering::SeqCst);
    PEAK.store(before, Ordering::SeqCst);
    run();
    PEAK.load(Ordering::SeqCst) - before
}

/// `count` vectors of pseudo-random values in `[-1, 1)`.
fn vectors(count: u64, dimension: usize) -> Vec<(u64, String, Vector)> {
    let mut state = 0x1234_5678_9ABC_DEF0_u64;
    let mut value = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    };
    (0..count)
        .map(|id| {
            let values = (0..dimension).map(|_| value()).collect();
            (id, "v".to_string(), Vector::new(values))
        })
        .collect()
}

/// Writing a segment with product quantization makes the codes of one vector
/// at a time.
#[test]
fn product_quantization_does_not_hold_the_codes() {
    const DIMENSION: usize = 128;
    const COUNT: u64 = 10_000;
    const CODES: i64 = COUNT as i64 * DIMENSION as i64;

    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let storage = FileStorage::new(dir.path(), FileStorageConfig::new(dir.path())).unwrap();
    // A code for each component, of 256 values from -1 to 1. Nothing is
    // trained.
    let codebook = SharedPqCodebook {
        params: PqParams::new(DIMENSION as u16, 256, 1).unwrap(),
        codebook: (0..DIMENSION * 256)
            .map(|i| (i % 256) as f32 / 128.0 - 1.0)
            .collect(),
    };
    let config = HnswIndexConfig {
        dimension: DIMENSION,
        m: 4,
        ef_construction: 16,
        quantization_method: QuantizationMethod::ProductQuantization {
            subvector_count: DIMENSION,
        },
        pq_codebook: Some(Arc::new(codebook)),
        ..Default::default()
    };
    let writer_config = VectorIndexWriterConfig::default();
    let mut writer =
        HnswIndexWriter::with_storage(config, writer_config, "heap", Arc::new(storage)).unwrap();
    writer.add_vectors(vectors(COUNT, DIMENSION)).unwrap();
    writer.finalize().unwrap();

    let rise = peak_rise(|| writer.write().unwrap());
    println!("rise {rise}, codes {CODES}");
    assert!(
        rise < CODES,
        "writing took {rise} bytes, with {CODES} in the codes"
    );
}

/// Clustering holds the centroids of the last round and the new ones, not a
/// table of sums for each part the vectors are split into.
#[test]
fn clustering_holds_one_table_of_sums() {
    const DIMENSION: usize = 256;
    const CLUSTERS: usize = 300;
    const TABLE: i64 = (CLUSTERS * DIMENSION * size_of::<f32>()) as i64;

    let _serial = serial();
    let config = IvfIndexConfig {
        dimension: DIMENSION,
        n_clusters: CLUSTERS,
        ..Default::default()
    };
    let mut writer =
        IvfIndexWriter::new(config, VectorIndexWriterConfig::default(), "heap").unwrap();
    writer.add_vectors(vectors(1200, DIMENSION)).unwrap();

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .unwrap();
    // The first allocations of the threads themselves.
    pool.broadcast(|_| ());
    let rise = pool.install(|| peak_rise(|| writer.finalize().unwrap()));
    println!("rise {rise}, table {TABLE}");
    assert!(
        rise < 3 * TABLE,
        "clustering took {rise} bytes, with {TABLE} in the centroids"
    );
}
