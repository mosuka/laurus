//! Issue #550: a loaded term dictionary keeps no term in memory.
//!
//! Loading a `.dict` keeps its bytes and a block index of 24 bytes per
//! 128-term block, and no per-term `String` or `TermInfo`, so the heap the
//! loaded dictionary holds is bounded by the file's size plus the block
//! index and a constant. Before Issue #550 it also held every term and its
//! `TermInfo`, several times the file's size.
//!
//! The counter is a process-wide `#[global_allocator]`, so this binary
//! holds a single test.

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

use laurus::lexical::index::structures::dictionary::{
    BlockTermDictionary, TermDictionaryBuilder, TermInfo,
};
use laurus::storage::Storage;
use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};
use laurus::storage::structured::{StructReader, StructWriter};

/// Counts the bytes allocated and not yet freed.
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

/// `n` distinct segment keys, `body:` and 5 to 10 letters, ascending.
fn keys(n: usize) -> Vec<String> {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as usize
    };
    let mut set = BTreeSet::new();
    while set.len() < n {
        let len = 5 + next() % 6;
        let word: String = (0..len)
            .map(|_| (b'a' + (next() % 26) as u8) as char)
            .collect();
        set.insert(format!("body:{word}"));
    }
    set.into_iter().collect()
}

#[test]
fn a_loaded_dictionary_holds_its_bytes_and_a_block_index_but_no_term() {
    const TERMS: usize = 200_000;
    /// Room for the dictionary's own structs, the `Arc`s and the FST's.
    const CONSTANT: i64 = 64 * 1024;

    let keys = keys(TERMS);
    let mut builder = TermDictionaryBuilder::new();
    for (i, key) in keys.iter().enumerate() {
        builder.add_term(key.clone(), TermInfo::new(i as u64 * 16, 16, 1, 1));
    }
    let built = builder.build().unwrap();
    let blocks = i64::from(built.block_count());
    let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
    let mut writer = StructWriter::new(storage.create_output("terms.dict").unwrap());
    built.write_to_storage(&mut writer).unwrap();
    writer.close().unwrap();
    drop(built);
    let file_size = storage.file_size("terms.dict").unwrap() as i64;

    let before = LIVE.load(Ordering::SeqCst);
    let mut reader = StructReader::new(storage.open_input("terms.dict").unwrap()).unwrap();
    let loaded = BlockTermDictionary::read_from_storage(&mut reader).unwrap();
    drop(reader);
    let held = LIVE.load(Ordering::SeqCst) - before;

    let bound = file_size + 24 * blocks + CONSTANT;
    assert!(
        held <= bound,
        "the loaded dictionary holds {held} bytes, more than its {file_size}-byte file, \
         {blocks} blocks of index and {CONSTANT} bytes ({bound})"
    );
    // The bytes are held, so the dictionary still answers.
    assert_eq!(loaded.len(), TERMS as u64);
    for (i, key) in keys.iter().enumerate().step_by(997) {
        assert_eq!(
            loaded.get(key),
            Some(TermInfo::new(i as u64 * 16, 16, 1, 1))
        );
    }
    assert!(!loaded.contains_key("body:"));
}
