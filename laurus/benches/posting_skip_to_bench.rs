//! Microbenchmark for `PostingIterator::skip_to` (#503, Issue #1854).
//!
//! Bypasses the full search engine to measure the skip_to cost in
//! isolation, in two groups.
//!
//! `posting/skip_to` compares two implementations on identical inputs:
//!
//! - `old_find_block_linear`: the pre-#503 linear-walk `block_cache`
//!   style — scans block-min/max metadata sequentially from index 0 on
//!   every call, then linear-scans within the matching block. This is
//!   the exact algorithm the iterator used before the multi-level skip
//!   table landed.
//! - `skip_to`: the live `InvertedIndexPostingIterator::skip_to`, which
//!   since Issue #1854 gallops over the decoded doc ids from its cursor
//!   (it descended the multi-level skip table of #503 before).
//!
//! The workload simulates an AND-conjunction matcher: a "dense" side
//! with `N` postings (= the iterator under test) is repeatedly
//! `skip_to`-advanced past a "rare" side's doc ids. The rare side has
//! roughly 6 % of N postings — the same shape `lexical/seek_skewed`
//! uses but without the engine machinery, so the measured time is
//! dominated by the seek itself.
//!
//! `posting/skip_to_distance` walks a list of 1,000,000 postings with
//! `skip_to` calls each `d` postings ahead of the cursor, for `d` from 1
//! to 262,144, so that a near and a far seek are measured apart.
//!
//! The posting list is decoded once per size and shared; each sample
//! takes a fresh iterator over it, which only resets the cursor.

use std::sync::Arc;
use std::time::Duration;

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};

use laurus::lexical::index::inverted::core::posting::{DecodedPostingList, build_skip_levels};
use laurus::lexical::index::inverted::reader::InvertedIndexPostingIterator;
use laurus::lexical::reader::PostingIterator;

/// One block of the legacy single-level skip cache. Mirrors the
/// removed `reader::PostingBlock` so the microbench can drive the
/// pre-#503 algorithm on the same input the new iterator uses.
#[derive(Debug, Clone)]
struct OldBlock {
    min_doc_id: u64,
    max_doc_id: u64,
    start_position: usize,
}

fn make_old_blocks(doc_ids: &[u32], block_size: usize) -> Vec<OldBlock> {
    let mut blocks = Vec::new();
    let mut start = 0;
    while start < doc_ids.len() {
        let end = (start + block_size).min(doc_ids.len());
        blocks.push(OldBlock {
            min_doc_id: doc_ids[start] as u64,
            max_doc_id: doc_ids[end - 1] as u64,
            start_position: start,
        });
        start = end;
    }
    blocks
}

/// Exact replica of the pre-#503 `find_block` linear scan, kept here
/// so the microbench compares apples-to-apples against the live code.
fn old_find_block(blocks: &[OldBlock], target: u64) -> Option<usize> {
    for (i, block) in blocks.iter().enumerate() {
        if target >= block.min_doc_id && target <= block.max_doc_id {
            return Some(i);
        }
        if target < block.min_doc_id {
            return Some(i);
        }
    }
    if !blocks.is_empty() {
        Some(blocks.len() - 1)
    } else {
        None
    }
}

/// Exact replica of the pre-#503 `skip_to` algorithm: find_block
/// linearly + tail linear scan inside the block. Operates on raw
/// `doc_ids` so this bench does not depend on the now-deleted
/// `PostingBlock` type.
fn old_skip_to(doc_ids: &[u32], blocks: &[OldBlock], position: &mut usize, target: u64) -> bool {
    if let Some(block_idx) = old_find_block(blocks, target) {
        *position = blocks[block_idx].start_position;
    }
    while *position < doc_ids.len() {
        if doc_ids[*position] as u64 >= target {
            return true;
        }
        *position += 1;
    }
    false
}

/// Build a "dense" doc_id list of `n` entries with stride 3 — this is
/// the same shape as the seek_skewed engine bench's `search` posting
/// list at the algorithmic level.
fn build_dense_doc_ids(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| i.saturating_mul(3) + 7).collect()
}

/// Pick rare-side targets at roughly 6 % the density of the dense
/// side. With `n = 1_000_000` and `rare_ratio = 16` this produces
/// 62_500 targets — comparable to a real `lattice`-vs-`search`
/// conjunction at 1 M docs.
fn build_rare_targets(dense: &[u32], rare_ratio: usize) -> Vec<u64> {
    dense
        .iter()
        .step_by(rare_ratio)
        .map(|&v| v as u64)
        .collect()
}

/// The decoded posting list over `doc_ids`, as a segment's decoder
/// yields it, shared by every iterator of a bench.
fn decoded_list(doc_ids: &[u32]) -> Arc<DecodedPostingList> {
    Arc::new(DecodedPostingList {
        term: "dense".to_string(),
        doc_ids: doc_ids.to_vec(),
        frequencies: vec![1; doc_ids.len()],
        weights: Vec::new(),
        positions: None,
        skip_levels: build_skip_levels(doc_ids),
        total_frequency: doc_ids.len() as u64,
        doc_frequency: doc_ids.len() as u64,
    })
}

fn bench_skip_to(c: &mut Criterion) {
    let mut group = c.benchmark_group("posting/skip_to");
    // Bench each posting-list size at a few corpus scales — at 100k
    // both algorithms fit in L2 so the difference is small; at ≥ 1M
    // the legacy linear `find_block` walk falls out of cache.
    let sizes: &[usize] = &[100_000, 1_000_000];
    let rare_ratio: usize = 16;
    group.measurement_time(Duration::from_secs(5));
    group.sample_size(20);

    for &n in sizes {
        let doc_ids = build_dense_doc_ids(n);
        let targets = build_rare_targets(&doc_ids, rare_ratio);
        let blocks = make_old_blocks(&doc_ids, 64);
        let shared = decoded_list(&doc_ids);

        group.bench_with_input(BenchmarkId::new("old_find_block_linear", n), &n, |b, _| {
            b.iter(|| {
                let mut position = 0usize;
                let mut hits = 0u64;
                for &target in &targets {
                    if old_skip_to(&doc_ids, &blocks, &mut position, target) {
                        hits += 1;
                    }
                }
                black_box(hits)
            });
        });

        group.bench_with_input(BenchmarkId::new("skip_to", n), &n, |b, _| {
            // A fresh iterator per sample resets its cursor, as the OLD
            // arm's `let mut position = 0` does; it shares the decoded
            // list, so the sample does not pay for decoding it.
            b.iter(|| {
                let mut iter =
                    InvertedIndexPostingIterator::from_decoded_soa_arc(Arc::clone(&shared));
                let mut hits = 0u64;
                for &target in &targets {
                    if iter.skip_to(target).unwrap_or(false) {
                        hits += 1;
                    }
                }
                black_box(hits)
            });
        });

        // Sanity: the two arms land on the same doc id for every
        // target, so the bench compares correct algorithms, not
        // coincidentally identical timings on divergent outputs.
        let mut old_pos = 0usize;
        let mut iter = InvertedIndexPostingIterator::from_decoded_soa_arc(Arc::clone(&shared));
        for &target in &targets {
            let old_hit = old_skip_to(&doc_ids, &blocks, &mut old_pos, target);
            let new_hit = iter.skip_to(target).unwrap_or(false);
            let old_doc = doc_ids.get(old_pos).map_or(u64::MAX, |&d| d as u64);
            assert_eq!(
                (old_hit, old_doc),
                (new_hit, iter.doc_id()),
                "old vs new disagree at n={n} target={target}"
            );
        }
    }

    group.finish();
}

fn bench_skip_to_distance(c: &mut Criterion) {
    let mut group = c.benchmark_group("posting/skip_to_distance");
    group.measurement_time(Duration::from_secs(3));
    group.sample_size(20);

    let n = 1_000_000usize;
    let doc_ids = build_dense_doc_ids(n);
    let shared = decoded_list(&doc_ids);
    for d in [1u64, 4, 16, 64, 256, 1_024, 4_096, 16_384, 65_536, 262_144] {
        // Doc ids step by 3, so `current + 3 * d` is the posting `d`
        // ahead of the cursor; the walk makes about `n / d` calls.
        let calls = (n as u64).div_ceil(d);
        group.throughput(Throughput::Elements(calls));
        group.bench_with_input(BenchmarkId::from_parameter(d), &d, |b, &d| {
            b.iter(|| {
                let mut iter =
                    InvertedIndexPostingIterator::from_decoded_soa_arc(Arc::clone(&shared));
                iter.next().unwrap();
                let mut seeks = 0u64;
                while iter
                    .skip_to(iter.doc_id() + black_box(d) * 3)
                    .unwrap_or(false)
                {
                    seeks += 1;
                }
                black_box(seeks)
            });
        });
    }

    group.finish();
}

criterion_group!(benches, bench_skip_to, bench_skip_to_distance);
criterion_main!(benches);
