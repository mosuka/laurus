//! Microbenchmark for decoding a whole posting list (Issue #589).
//!
//! `posting/decode_all` compares the two on-disk formats on the same list:
//!
//! - `v4`: `PostingList::decode_soa_v4`, the section-by-section format
//!   segments are written in today, read from a reader that lends its
//!   bytes in place, as a mapped segment does.
//! - `v5`: `PostingBlocks::open` and `decode_all`, the block format of
//!   Issue #589, over the same bytes held as `Bytes`.
//!
//! Each list has random doc-id gaps and frequencies, with and without
//! positions, so that block bit widths vary. A search decodes the whole list
//! today; with format v5 it can decode only the blocks it reaches, which
//! this benchmark does not measure. It checks that decoding everything is
//! not slower in the new format, as merge replay and cache-filling reads do.
//!
//! `posting/iterate` compares walking a list already decoded, as a search
//! walks a cached list, between the flat iterator over a whole decoded list
//! (`flat`, `InvertedIndexPostingIterator`) and the block iterator over a
//! shared list whose blocks are all decoded (`blocks`,
//! `BlockPostingIterator`): every posting with `next`, every posting with
//! `fill_block` into 128-entry buffers, and `skip_to` calls `d` postings
//! ahead of the cursor.

use std::hint::black_box;
use std::io::SeekFrom;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};

use laurus::lexical::index::inverted::block_postings::BlockPostingList;
use laurus::lexical::index::inverted::core::posting::{DecodedPostingList, Posting, PostingList};
use laurus::lexical::index::inverted::core::posting_blocks::{EncodeScratch, PostingBlocks};
use laurus::lexical::index::inverted::reader::InvertedIndexPostingIterator;
use laurus::lexical::reader::PostingIterator;
use laurus::storage::Storage;
use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};
use laurus::storage::structured::{StructReader, StructWriter};

/// A deterministic xorshift generator.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

/// A list of `n` postings: mostly small doc-id gaps, frequencies of 1 to 4
/// with an occasional larger one, and, with `positions`, that many
/// positions per posting.
fn list(n: usize, positions: bool) -> PostingList {
    let mut rng = Rng(589);
    let mut list = PostingList::new("body:term".to_string());
    let mut doc = 0u64;
    for _ in 0..n {
        doc += 1 + if rng.below(16) == 0 {
            rng.below(1000)
        } else {
            rng.below(8)
        };
        let max_freq = if rng.below(16) == 0 { 40 } else { 4 };
        let freq = 1 + rng.below(max_freq) as u32;
        let posting = if positions {
            let mut at = rng.below(10) as u32;
            let p = (0..freq)
                .map(|_| {
                    at += 1 + rng.below(30) as u32;
                    at
                })
                .collect();
            Posting::with_positions(doc, p)
        } else {
            Posting::with_frequency(doc, freq)
        };
        list.add_posting(posting);
    }
    list
}

fn bench_decode_all(c: &mut Criterion) {
    let storage = MemoryStorage::new(MemoryStorageConfig::default());
    let mut group = c.benchmark_group("posting/decode_all");
    group.measurement_time(Duration::from_secs(5));
    for &n in &[1_000usize, 100_000] {
        for positions in [false, true] {
            let list = list(n, positions);
            let label = format!("{n}/{}", if positions { "positions" } else { "freqs" });
            group.throughput(Throughput::Elements(n as u64));

            let name = format!("v4_{label}");
            let mut writer = StructWriter::new(storage.create_output(&name).unwrap());
            list.encode_v4(&mut writer).unwrap();
            writer.close().unwrap();
            let mut reader = StructReader::new(storage.open_input(&name).unwrap()).unwrap();
            group.bench_with_input(BenchmarkId::new("v4", &label), &n, |b, _| {
                b.iter(|| {
                    reader.seek(SeekFrom::Start(0)).unwrap();
                    black_box(PostingList::decode_soa_v4(&mut reader).unwrap())
                })
            });

            let mut out = Vec::new();
            list.encode_v5(&mut out, &mut EncodeScratch::default())
                .unwrap();
            let bytes = Bytes::from(out);
            group.bench_with_input(BenchmarkId::new("v5", &label), &n, |b, _| {
                b.iter(|| {
                    let blocks = PostingBlocks::open(bytes.clone(), black_box(n as u64)).unwrap();
                    black_box(blocks.decode_all().unwrap())
                })
            });
        }
    }
    group.finish();
}

/// The two iterators over the same list, warm: the flat one over the whole
/// decoded list, and the block one over a shared list whose every block has
/// been decoded.
fn iterators(list: &PostingList) -> (Arc<DecodedPostingList>, Arc<BlockPostingList>) {
    let flat = Arc::new(DecodedPostingList::from_posting_list(list));
    let mut out = Vec::new();
    list.encode_v5(&mut out, &mut EncodeScratch::default())
        .unwrap();
    let blocks = PostingBlocks::open(Bytes::from(out), u64::MAX).unwrap();
    let shared = Arc::new(BlockPostingList::new(blocks, true));
    let mut warm = shared.iter();
    while warm.next().unwrap() {}
    (flat, shared)
}

fn bench_iterate(c: &mut Criterion) {
    let n = 1_000_000;
    let list = list(n, false);
    let ids: Vec<u64> = list.postings.iter().map(|p| p.doc_id).collect();
    let (flat, shared) = iterators(&list);
    let flat_iter = || InvertedIndexPostingIterator::from_decoded_soa_arc(Arc::clone(&flat));
    let mut group = c.benchmark_group("posting/iterate");
    group.measurement_time(Duration::from_secs(5));
    group.throughput(Throughput::Elements(n as u64));

    fn walk(mut iter: Box<dyn PostingIterator>) -> u64 {
        let mut sum = 0u64;
        while iter.next().unwrap() {
            sum = sum.wrapping_add(iter.doc_id() ^ iter.term_freq());
        }
        sum
    }
    group.bench_function(BenchmarkId::new("next", "flat"), |b| {
        b.iter(|| black_box(walk(Box::new(flat_iter()))))
    });
    group.bench_function(BenchmarkId::new("next", "blocks"), |b| {
        b.iter(|| black_box(walk(Box::new(shared.iter()))))
    });

    fn fill(mut iter: Box<dyn PostingIterator>) -> u64 {
        let mut docs = [0u64; 128];
        let mut tfs = [0f32; 128];
        let mut sum = 0u64;
        if !iter.next().unwrap() {
            return 0;
        }
        loop {
            let (got, more) = iter.fill_block(&mut docs, &mut tfs).unwrap();
            sum = sum.wrapping_add(docs[..got].iter().sum::<u64>());
            if !more {
                return sum;
            }
        }
    }
    group.bench_function(BenchmarkId::new("fill_block", "flat"), |b| {
        b.iter(|| black_box(fill(Box::new(flat_iter()))))
    });
    group.bench_function(BenchmarkId::new("fill_block", "blocks"), |b| {
        b.iter(|| black_box(fill(Box::new(shared.iter()))))
    });

    for d in [1usize, 16, 256, 4096] {
        let targets: Vec<u64> = ids.iter().step_by(d).copied().collect();
        group.throughput(Throughput::Elements(targets.len() as u64));
        let seek = |mut iter: Box<dyn PostingIterator>| {
            let mut sum = 0u64;
            for &t in &targets {
                if !iter.skip_to(black_box(t)).unwrap() {
                    break;
                }
                sum = sum.wrapping_add(iter.doc_id());
            }
            sum
        };
        group.bench_function(BenchmarkId::new(format!("skip_to_{d}"), "flat"), |b| {
            b.iter(|| black_box(seek(Box::new(flat_iter()))))
        });
        group.bench_function(BenchmarkId::new(format!("skip_to_{d}"), "blocks"), |b| {
            b.iter(|| black_box(seek(Box::new(shared.iter()))))
        });
    }
    group.finish();
}

criterion_group!(benches, bench_decode_all, bench_iterate);
criterion_main!(benches);
