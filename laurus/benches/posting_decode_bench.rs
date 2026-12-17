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

use std::hint::black_box;
use std::io::SeekFrom;
use std::time::Duration;

use bytes::Bytes;
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};

use laurus::lexical::index::inverted::core::posting::{Posting, PostingList};
use laurus::lexical::index::inverted::core::posting_blocks::{EncodeScratch, PostingBlocks};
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

criterion_group!(benches, bench_decode_all);
criterion_main!(benches);
