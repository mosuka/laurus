//! Issue #1820: how long the commits after a large deletion take, while the
//! document store's merges rewrite the segments that became mostly dead.
//!
//! Builds an engine with a text field, a stored-only `body` of
//! `--body-bytes` bytes and a 4-dimension Flat vector field on a new
//! directory, then:
//!
//! 1. puts `--documents` documents, committing after every `--batch`;
//! 2. deletes `--delete-percent` percent of them (the ids whose number modulo
//!    100 is below it), without committing;
//! 3. commits, and then `--after` more times, each after putting one new
//!    document.
//!
//! It prints one line for the loading, one for the deletion, and one per
//! commit of step 3, of `key=value` pairs:
//!
//! - `commit_us`: that commit's time;
//! - for `documents`: the number of files, and their logical bytes;
//! - `documents_read_bytes`: the sizes of the segment files of `documents/`
//!   that commit removed, which its merges read whole;
//! - `documents_written_bytes`: the sizes of the segment files of
//!   `documents/` that commit created, its own and its merges'.
//!
//! Both are read from listings taken before and after the commit is timed.
//!
//! The directory must be on the file system to measure: on Linux, not under
//! `/tmp` when it is a tmpfs. It is created, and must not exist yet; remove
//! it after the run.
//!
//! Usage: `cargo run --release --example document_store_deletion_probe --
//! <dir> [--documents <n>] [--batch <n>] [--body-bytes <n>]
//! [--delete-percent <p>] [--after <n>]`
//! (defaults: 1,000,000 documents, 10,000 per commit, 1,000 bytes, 90 percent,
//! 20 commits after).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use laurus::lexical::TextOption;
use laurus::storage::file::FileStorageConfig;
use laurus::storage::{Storage, StorageConfig, StorageFactory};
use laurus::vector::FlatOption;
use laurus::{DataValue, DistanceMetric, Document, Engine, FieldOption, Schema};

struct Args {
    dir: PathBuf,
    documents: usize,
    batch: usize,
    body_bytes: usize,
    delete_percent: usize,
    after: usize,
}

fn parse_args() -> Args {
    let mut it = std::env::args().skip(1);
    let mut args = Args {
        dir: PathBuf::new(),
        documents: 1_000_000,
        batch: 10_000,
        body_bytes: 1_000,
        delete_percent: 90,
        after: 20,
    };
    let mut dir = None;
    let number = |value: Option<String>, flag: &str| -> usize {
        value
            .unwrap_or_else(|| panic!("{flag} <n>"))
            .replace('_', "")
            .parse()
            .unwrap_or_else(|_| panic!("{flag} takes a number"))
    };
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--documents" => args.documents = number(it.next(), "--documents"),
            "--batch" => args.batch = number(it.next(), "--batch"),
            "--body-bytes" => args.body_bytes = number(it.next(), "--body-bytes"),
            "--delete-percent" => args.delete_percent = number(it.next(), "--delete-percent"),
            "--after" => args.after = number(it.next(), "--after"),
            _ if dir.is_none() => dir = Some(PathBuf::from(arg)),
            other => panic!("unexpected argument {other}"),
        }
    }
    args.dir = dir.expect(
        "usage: document_store_deletion_probe <dir> [--documents <n>] [--batch <n>] \
         [--body-bytes <n>] [--delete-percent <p>] [--after <n>]",
    );
    assert!(args.batch >= 1, "--batch takes at least 1");
    assert!(
        args.delete_percent <= 100,
        "--delete-percent takes 0 to 100"
    );
    args
}

fn schema() -> Schema {
    Schema::builder()
        .add_field("title", FieldOption::Text(TextOption::default()))
        .add_field(
            "body",
            FieldOption::Text(TextOption {
                indexed: false,
                ..TextOption::default()
            }),
        )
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

/// The `i`th document, whose stored `body` has `body_bytes` bytes.
fn document(i: usize, body_bytes: usize) -> Document {
    let mut body = format!("body of document {i} ");
    while body.len() < body_bytes {
        body.push_str("lorem ipsum dolor sit amet ");
    }
    body.truncate(body_bytes);
    Document::builder()
        .add_field("title", DataValue::Text(format!("document number {i}")))
        .add_field("body", DataValue::Text(body))
        .add_field(
            "embedding",
            DataValue::Vector(vec![i as f32, 0.5, 0.25, 0.125]),
        )
        .build()
}

/// The number of files under `dir`, and their logical bytes.
fn usage(dir: &Path) -> (u64, u64) {
    let (mut files, mut bytes) = (0, 0);
    let Ok(entries) = std::fs::read_dir(dir) else {
        return (0, 0);
    };
    for entry in entries.flatten() {
        let Ok(metadata) = entry.metadata() else {
            continue;
        };
        if metadata.is_dir() {
            let (f, b) = usage(&entry.path());
            files += f;
            bytes += b;
        } else {
            files += 1;
            bytes += metadata.len();
        }
    }
    (files, bytes)
}

/// The segment files of `documents`, with their sizes.
fn segment_files(documents: &Path) -> HashMap<String, u64> {
    let Ok(entries) = std::fs::read_dir(documents) else {
        return HashMap::new();
    };
    entries
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            let size = entry.metadata().ok()?.len();
            name.starts_with("doc_segment_").then_some((name, size))
        })
        .collect()
}

/// The total size of the files of `of` that `other` does not list.
fn bytes_not_in(of: &HashMap<String, u64>, other: &HashMap<String, u64>) -> u64 {
    of.iter()
        .filter(|(name, _)| !other.contains_key(*name))
        .map(|(_, size)| size)
        .sum()
}

async fn run(args: &Args) -> laurus::Result<()> {
    assert!(
        !args.dir.exists(),
        "{} exists; give a new directory",
        args.dir.display()
    );
    let engine = Engine::new(open_storage(&args.dir)?, schema()).await?;
    let documents = args.dir.join("documents");

    let started = Instant::now();
    let mut commits = 0;
    for i in 0..args.documents {
        engine
            .put_document(&i.to_string(), document(i, args.body_bytes))
            .await?;
        if (i + 1) % args.batch == 0 || i + 1 == args.documents {
            engine.commit().await?;
            commits += 1;
        }
    }
    let (files, bytes) = usage(&documents);
    println!(
        "phase=load documents={} commits={commits} elapsed_ms={} documents_files={files} \
         documents_bytes={bytes}",
        args.documents,
        started.elapsed().as_millis()
    );

    let started = Instant::now();
    let mut deleted = 0;
    for i in (0..args.documents).filter(|i| i % 100 < args.delete_percent) {
        engine.delete_documents(&i.to_string()).await?;
        deleted += 1;
    }
    println!(
        "phase=delete deleted={deleted} elapsed_ms={}",
        started.elapsed().as_millis()
    );

    for k in 0..=args.after {
        if k > 0 {
            let i = args.documents + k;
            engine
                .put_document(&i.to_string(), document(i, args.body_bytes))
                .await?;
        }
        let before = segment_files(&documents);
        let started = Instant::now();
        engine.commit().await?;
        let commit_us = started.elapsed().as_micros();
        let after = segment_files(&documents);
        let (files, bytes) = usage(&documents);
        println!(
            "commit={k} commit_us={commit_us} documents_files={files} documents_bytes={bytes} \
             documents_read_bytes={} documents_written_bytes={}",
            bytes_not_in(&before, &after),
            bytes_not_in(&after, &before)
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
