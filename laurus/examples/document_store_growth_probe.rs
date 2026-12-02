//! Issue #1791: how the costs of an engine grow with the number of document
//! segments, one per commit.
//!
//! Builds an engine with a text field and a 4-dimension Flat vector field on
//! a new directory, as `commit_latency_probe` does, then repeats `--commits`
//! times: put one document, and time `commit()`. Each commit adds one
//! `doc_segment_<id>.docs` to `documents/`, which the document store merges
//! since Issue #1798.
//!
//! At each of `--checkpoints`, it prints one line of `key=value` pairs:
//!
//! - `commit_median_us`, `commit_p90_us`, `commit_max_us`: the commits since
//!   the previous checkpoint. The largest is a commit that merges.
//! - `manifest_bytes`: the size of `documents/segments.json`.
//! - For `documents`, `lexical` and `vector`: the number of files, their
//!   logical bytes, and the bytes of the blocks allocated to them (Unix
//!   only; `-` elsewhere).
//! - `documents_written_bytes`: since the run began, the sizes of the
//!   segment files of `documents/` each commit created, its own and its
//!   merges' (Issue #1822), read after the commit is timed.
//! - `lexical_segments`: the segments the lexical index's manifest lists.
//! - `lexical_merging_commits`: the commits since the previous checkpoint
//!   after which the lexical index had no more segments than before them,
//!   so whose auto-merge merged (Issue #1836). Each commit publishes one
//!   lexical segment as long as its puts stay under the writer's flush
//!   threshold (10,000 documents by default).
//! - `lexical_busiest_100`: the most such commits within 100 consecutive
//!   commits, over the windows that end since the previous checkpoint.
//! - `open_us`: the time to drop the engine and open it again.
//! - `get_median_us`: after the reopen, so with an empty document cache, the
//!   median `get_documents` of 100 of the first documents.
//! - `search_median_us`: after the reopen too, the median of 20 searches
//!   for a term that 10 of the first documents hold, which reads their
//!   documents through the document store.
//!
//! With `--distinct-ids <n>`, the `_id`s cycle through `n` values, so each
//! put after the first `n` replaces a document, and the reads are left out
//! (`-`): the line shows what `documents/` keeps while `n` documents live.
//!
//! With `--puts-per-commit <k>`, each commit follows `k` puts rather than
//! one (Issue #1822). With `--distinct-ids` below `k`, a commit replaces
//! each of its ids several times.
//!
//! With `--resume <first>`, the directory must hold an index an earlier run
//! made, possibly with an older build: it is opened, and the puts go on from
//! document `<first>`, which is the number of documents the earlier run put
//! (its `--commits` times its `--puts-per-commit`). The
//! checkpoints then count the commits of this run, from 1. It shows how a
//! store an older build left catches up (Issue #1798).
//!
//! The directory must be on the file system to measure: on Linux, not under
//! `/tmp` when it is a tmpfs. It is created, and must not exist yet; remove
//! it after the run.
//!
//! Usage: `cargo run --release --example document_store_growth_probe --
//! <dir> [--commits <n>] [--checkpoints <n,n,...>] [--distinct-ids <n>]
//! [--puts-per-commit <k>] [--resume <first>]`
//! (defaults: 100,000 commits; checkpoints at 1,000, 10,000 and 100,000).

use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use laurus::lexical::TextOption;
use laurus::storage::file::{FileStorage, FileStorageConfig};
use laurus::storage::manifest::load_checksummed_json;
use laurus::storage::{Storage, StorageConfig, StorageFactory};
use laurus::vector::FlatOption;
use laurus::{
    DataValue, DistanceMetric, Document, Engine, FieldOption, Schema, SearchRequestBuilder,
};

/// The first documents the reads pick from: ids below it are read by
/// `get_documents`, and the ones from it to `GROUPED_END` hold the terms
/// the searches look for, 10 documents per term.
const GET_END: usize = 100;
const GROUPED_END: usize = GET_END + 200;
const GROUP_SIZE: usize = 10;

struct Args {
    dir: PathBuf,
    commits: usize,
    checkpoints: Vec<usize>,
    distinct_ids: Option<usize>,
    /// How many documents each commit follows.
    puts_per_commit: usize,
    /// With `--resume`, the number of the first document put.
    resume: Option<usize>,
}

fn parse_args() -> Args {
    let mut it = std::env::args().skip(1);
    let mut dir = None;
    let mut commits = 100_000;
    let mut checkpoints = vec![1_000, 10_000, 100_000];
    let mut distinct_ids = None;
    let mut puts_per_commit = 1;
    let mut resume = None;
    let number = |value: Option<String>, flag: &str| -> usize {
        value
            .unwrap_or_else(|| panic!("{flag} <n>"))
            .replace('_', "")
            .parse()
            .unwrap_or_else(|_| panic!("{flag} takes a number"))
    };
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--commits" => commits = number(it.next(), "--commits"),
            "--distinct-ids" => distinct_ids = Some(number(it.next(), "--distinct-ids")),
            "--puts-per-commit" => puts_per_commit = number(it.next(), "--puts-per-commit"),
            "--resume" => resume = Some(number(it.next(), "--resume")),
            "--checkpoints" => {
                checkpoints = it
                    .next()
                    .expect("--checkpoints <n,n,...>")
                    .split(',')
                    .map(|n| number(Some(n.to_string()), "--checkpoints"))
                    .collect()
            }
            _ if dir.is_none() => dir = Some(PathBuf::from(arg)),
            other => panic!("unexpected argument {other}"),
        }
    }
    let dir = dir.expect(
        "usage: document_store_growth_probe <dir> [--commits <n>] [--checkpoints <n,...>] \
         [--distinct-ids <n>] [--puts-per-commit <k>] [--resume <first>]",
    );
    assert!(puts_per_commit >= 1, "--puts-per-commit takes at least 1");
    checkpoints.retain(|&n| n <= commits);
    assert!(
        resume.is_some_and(|first| first >= GROUPED_END)
            || checkpoints.iter().all(|&n| n >= GROUPED_END),
        "every checkpoint must be at least {GROUPED_END} commits"
    );
    Args {
        dir,
        commits,
        checkpoints,
        distinct_ids,
        puts_per_commit,
        resume,
    }
}

fn schema() -> Schema {
    Schema::builder()
        .add_field("title", FieldOption::Text(TextOption::default()))
        .add_field(
            "embedding",
            FieldOption::Flat(FlatOption {
                dimension: 4,
                distance: DistanceMetric::Euclidean,
                ..FlatOption::default()
            }),
        )
        .build()
}

fn open_storage(dir: &Path) -> laurus::Result<Arc<dyn Storage>> {
    StorageFactory::create(StorageConfig::File(FileStorageConfig::new(dir)))
}

/// The `i`th document put. The ones from `GET_END` to `GROUPED_END` hold
/// the term `groupN` that a search looks for.
fn document(i: usize) -> Document {
    let mut title = format!("document number {i}");
    if (GET_END..GROUPED_END).contains(&i) {
        title.push_str(&format!(" group{}", (i - GET_END) / GROUP_SIZE));
    }
    Document::builder()
        .add_field("title", DataValue::Text(title))
        .add_field(
            "embedding",
            DataValue::Vector(vec![i as f32, 0.5, 0.25, 0.125]),
        )
        .build()
}

/// The value at `quantile` (0 to 1) of `sorted`, by the nearest rank.
fn at(sorted: &[u128], quantile: f64) -> u128 {
    let rank = ((sorted.len() as f64) * quantile).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

fn median(mut values: Vec<u128>) -> u128 {
    values.sort_unstable();
    at(&values, 0.5)
}

/// The number of files under `dir`, their logical bytes, and the bytes of
/// the blocks allocated to them (Unix only).
fn usage(dir: &Path) -> (u64, u64, Option<u64>) {
    let (mut files, mut bytes, mut allocated) = (0, 0, Some(0));
    let Ok(entries) = std::fs::read_dir(dir) else {
        return (0, 0, Some(0));
    };
    for entry in entries.flatten() {
        let Ok(metadata) = entry.metadata() else {
            continue;
        };
        if metadata.is_dir() {
            let (f, b, a) = usage(&entry.path());
            files += f;
            bytes += b;
            allocated = allocated.zip(a).map(|(x, y)| x + y);
        } else {
            files += 1;
            bytes += metadata.len();
            allocated = allocated
                .zip(allocated_bytes(&metadata))
                .map(|(x, y)| x + y);
        }
    }
    (files, bytes, allocated)
}

#[cfg(unix)]
fn allocated_bytes(metadata: &std::fs::Metadata) -> Option<u64> {
    use std::os::unix::fs::MetadataExt;
    Some(metadata.blocks() * 512)
}

#[cfg(not(unix))]
fn allocated_bytes(_metadata: &std::fs::Metadata) -> Option<u64> {
    None
}

/// The bytes of the segment files of `documents` not in `seen`, which are
/// added to it: what the commits since the last call wrote there.
fn newly_written(documents: &Path, seen: &mut HashSet<String>) -> u64 {
    let Ok(entries) = std::fs::read_dir(documents) else {
        return 0;
    };
    let mut written = 0;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.starts_with("doc_segment_") || seen.contains(&name) {
            continue;
        }
        if let Ok(metadata) = entry.metadata() {
            written += metadata.len();
            seen.insert(name);
        }
    }
    written
}

/// The commits that a window of consecutive commits holds.
const MERGE_WINDOW: usize = 100;

/// Counts the commits whose lexical auto-merge merged (Issue #1836), from
/// the number of segments the lexical index's manifest lists after each.
struct LexicalMerges {
    /// The lexical directory, opened without memory maps: the engine
    /// replaces the manifest on every commit, and a map cached by this
    /// storage could go on showing an earlier one.
    storage: FileStorage,
    /// The segments after the previous commit.
    segments: usize,
    /// For the last [`MERGE_WINDOW`] commits, whether each merged.
    window: VecDeque<bool>,
    /// The commits since the previous checkpoint that merged.
    merging: usize,
    /// The most merging commits in a window ending since the previous
    /// checkpoint.
    busiest: usize,
}

impl LexicalMerges {
    fn open(dir: &Path) -> laurus::Result<Self> {
        let lexical = dir.join("lexical");
        let config = FileStorageConfig {
            use_mmap: false,
            ..FileStorageConfig::new(&lexical)
        };
        let storage = FileStorage::new(&lexical, config)?;
        let segments = lexical_segments(&storage)?;
        Ok(Self {
            storage,
            segments,
            window: VecDeque::with_capacity(MERGE_WINDOW),
            merging: 0,
            busiest: 0,
        })
    }

    /// Record a commit: it merged if the count did not rise, as the commit
    /// published one segment.
    fn record_commit(&mut self) -> laurus::Result<()> {
        let segments = lexical_segments(&self.storage)?;
        let merged = segments <= self.segments;
        self.segments = segments;
        if self.window.len() == MERGE_WINDOW {
            self.window.pop_front();
        }
        self.window.push_back(merged);
        self.merging += usize::from(merged);
        let in_window = self.window.iter().filter(|&&merged| merged).count();
        self.busiest = self.busiest.max(in_window);
        Ok(())
    }

    /// The fields of a checkpoint's line, which start the next period.
    fn take_fields(&mut self) -> String {
        let fields = format!(
            "lexical_segments={} lexical_merging_commits={} lexical_busiest_100={}",
            self.segments, self.merging, self.busiest
        );
        self.merging = 0;
        self.busiest = 0;
        fields
    }
}

/// The segments the manifest of the lexical index in `storage` lists.
fn lexical_segments(storage: &dyn Storage) -> laurus::Result<usize> {
    let manifest = load_checksummed_json::<serde_json::Value>(storage, "segments.json", None)?;
    Ok(manifest
        .and_then(|(manifest, _)| manifest["segments"].as_array().map(Vec::len))
        .unwrap_or(0))
}

fn usage_fields(name: &str, dir: &Path) -> String {
    let (files, bytes, allocated) = usage(dir);
    let allocated = allocated.map_or("-".to_string(), |a| a.to_string());
    format!("{name}_files={files} {name}_bytes={bytes} {name}_allocated={allocated}")
}

/// Drop `engine`, open it again, and time the reads on the reopened engine.
async fn reopen_and_read(
    args: &Args,
    engine: Engine,
    checkpoint: usize,
) -> laurus::Result<(Engine, u128, String, String)> {
    drop(engine);
    let started = Instant::now();
    let engine = Engine::new(open_storage(&args.dir)?, schema()).await?;
    let open_us = started.elapsed().as_micros();
    if args.distinct_ids.is_some() {
        return Ok((engine, open_us, "-".to_string(), "-".to_string()));
    }

    let mut gets = Vec::with_capacity(GET_END);
    for id in 0..GET_END {
        let started = Instant::now();
        let found = engine.get_documents(&id.to_string()).await?;
        gets.push(started.elapsed().as_micros());
        assert_eq!(found.len(), 1, "document {id} at {checkpoint}");
    }

    let groups = (GROUPED_END - GET_END) / GROUP_SIZE;
    let mut searches = Vec::with_capacity(groups);
    for group in 0..groups {
        let request = SearchRequestBuilder::new()
            .query_dsl(format!("title:group{group}"))
            .limit(GROUP_SIZE)
            .build();
        let started = Instant::now();
        let response = engine.search(request).await?;
        searches.push(started.elapsed().as_micros());
        assert_eq!(
            response.results.len(),
            GROUP_SIZE,
            "group {group} at {checkpoint}"
        );
        assert!(response.results.iter().all(|hit| hit.document.is_some()));
    }
    Ok((
        engine,
        open_us,
        median(gets).to_string(),
        median(searches).to_string(),
    ))
}

async fn run(args: &Args) -> laurus::Result<()> {
    if args.resume.is_some() {
        assert!(
            args.dir.exists(),
            "{} does not exist; give the directory of an earlier run",
            args.dir.display()
        );
    } else {
        assert!(
            !args.dir.exists(),
            "{} exists; give a new directory",
            args.dir.display()
        );
    }
    let first = args.resume.unwrap_or(0);
    let mut engine = Engine::new(open_storage(&args.dir)?, schema()).await?;
    let documents = args.dir.join("documents");
    // The segment files there before the run, so that a resumed run counts
    // only what it writes.
    let mut seen = HashSet::new();
    newly_written(&documents, &mut seen);
    let mut written: u64 = 0;
    let mut merges = LexicalMerges::open(&args.dir)?;
    let mut commit_us = Vec::new();
    for n in 0..args.commits {
        for j in 0..args.puts_per_commit {
            let i = first + n * args.puts_per_commit + j;
            let id = args.distinct_ids.map_or(i, |distinct| i % distinct);
            engine.put_document(&id.to_string(), document(i)).await?;
        }
        let started = Instant::now();
        engine.commit().await?;
        commit_us.push(started.elapsed().as_micros());
        written += newly_written(&documents, &mut seen);
        merges.record_commit()?;

        let done = n + 1;
        if !args.checkpoints.contains(&done) {
            continue;
        }
        let mut sorted = std::mem::take(&mut commit_us);
        sorted.sort_unstable();
        let manifest_bytes = std::fs::metadata(args.dir.join("documents/segments.json"))
            .map(|m| m.len())
            .unwrap_or(0);
        let disk = ["documents", "lexical", "vector"]
            .iter()
            .map(|name| usage_fields(name, &args.dir.join(name)))
            .collect::<Vec<_>>()
            .join(" ");
        let lexical_merges = merges.take_fields();
        let reopened = reopen_and_read(args, engine, done).await?;
        engine = reopened.0;
        println!(
            "commits={done} commit_median_us={} commit_p90_us={} commit_max_us={} \
             manifest_bytes={manifest_bytes} {disk} documents_written_bytes={written} \
             {lexical_merges} open_us={} get_median_us={} search_median_us={}",
            at(&sorted, 0.5),
            at(&sorted, 0.9),
            at(&sorted, 1.0),
            reopened.1,
            reopened.2,
            reopened.3
        );
    }
    Ok(())
}

fn main() -> laurus::Result<()> {
    let args = parse_args();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("a runtime");
    runtime.block_on(run(&args))
}
