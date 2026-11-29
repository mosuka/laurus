//! Issue #1696: the wall time of one-document commits on a `FileStorage`,
//! and the directory syncs each commit asks for, to compare two builds.
//!
//! Builds an engine with a text field and a 4-dimension Flat vector field on
//! a new directory, then repeats `--commits` times: put one document, and
//! time `commit()`. The first `--warmup` commits are left out of the
//! statistics. It prints one line with the median, the 90th percentile, the
//! best and the mean commit time in microseconds, and the median and the
//! largest number of directory syncs per commit, counted with `SyncTrace` on
//! a current-thread runtime.
//!
//! The directory must be on the file system to measure: on Linux, not under
//! `/tmp` when it is a tmpfs. It is created, and must not exist yet, so each
//! run starts from an empty index; remove it after the run.
//!
//! Usage: `cargo run --release --example commit_latency_probe -- <dir>
//! [--commits <n>] [--warmup <n>]` (defaults: 200 commits, 10 warm-up).
//!
//! The source builds on commits before Issue #1696 too, which is how the
//! two builds are compared.

use std::path::PathBuf;
use std::time::Instant;

use laurus::lexical::TextOption;
use laurus::storage::durable::{SyncEvent, SyncTrace};
use laurus::storage::file::FileStorageConfig;
use laurus::storage::{StorageConfig, StorageFactory};
use laurus::vector::FlatOption;
use laurus::{DataValue, DistanceMetric, Document, Engine, FieldOption, Schema};

struct Args {
    dir: PathBuf,
    commits: usize,
    warmup: usize,
}

fn parse_args() -> Args {
    let mut it = std::env::args().skip(1);
    let mut dir = None;
    let mut commits = 200;
    let mut warmup = 10;
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--commits" => commits = it.next().expect("--commits <n>").parse().expect("a number"),
            "--warmup" => warmup = it.next().expect("--warmup <n>").parse().expect("a number"),
            _ if dir.is_none() => dir = Some(PathBuf::from(arg)),
            other => panic!("unexpected argument {other}"),
        }
    }
    let dir = dir.expect("usage: commit_latency_probe <dir> [--commits <n>] [--warmup <n>]");
    assert!(warmup < commits, "--warmup must be below --commits");
    Args {
        dir,
        commits,
        warmup,
    }
}

/// The value at `quantile` (0 to 1) of `sorted`, by the nearest rank.
fn at(sorted: &[u128], quantile: f64) -> u128 {
    let rank = ((sorted.len() as f64) * quantile).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

async fn run(args: &Args) -> laurus::Result<()> {
    assert!(
        !args.dir.exists(),
        "{} exists; give a new directory",
        args.dir.display()
    );
    let storage = StorageFactory::create(StorageConfig::File(FileStorageConfig::new(&args.dir)))?;
    let schema = Schema::builder()
        .add_field("title", FieldOption::Text(TextOption::default()))
        .add_field(
            "embedding",
            FieldOption::Flat(FlatOption {
                dimension: 4,
                distance: DistanceMetric::Euclidean,
                ..FlatOption::default()
            }),
        )
        .build();
    let engine = Engine::new(storage, schema).await?;

    let mut micros = Vec::with_capacity(args.commits);
    let mut dir_syncs = Vec::with_capacity(args.commits);
    for i in 0..args.commits {
        let doc = Document::builder()
            .add_field("title", DataValue::Text(format!("document number {i}")))
            .add_field(
                "embedding",
                DataValue::Vector(vec![i as f32, 0.5, 0.25, 0.125]),
            )
            .build();
        engine.put_document(&i.to_string(), doc).await?;

        let trace = SyncTrace::start();
        let started = Instant::now();
        engine.commit().await?;
        let elapsed = started.elapsed();
        let synced = trace
            .events()
            .iter()
            .filter(|event| matches!(event, SyncEvent::Dir(_)))
            .count();
        drop(trace);
        if i >= args.warmup {
            micros.push(elapsed.as_micros());
            dir_syncs.push(synced as u128);
        }
    }

    let mean = micros.iter().sum::<u128>() / micros.len() as u128;
    micros.sort_unstable();
    dir_syncs.sort_unstable();
    // A commit that also merges segments syncs more, so the median is the
    // count of a plain commit.
    println!(
        "commits={} median_us={} p90_us={} best_us={} mean_us={} dir_syncs_median={} dir_syncs_max={}",
        micros.len(),
        at(&micros, 0.5),
        at(&micros, 0.9),
        micros[0],
        mean,
        at(&dir_syncs, 0.5),
        dir_syncs[dir_syncs.len() - 1]
    );
    Ok(())
}

fn main() -> laurus::Result<()> {
    let args = parse_args();
    // One thread, so the trace sees every sync of the commit.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("a runtime");
    runtime.block_on(run(&args))
}
