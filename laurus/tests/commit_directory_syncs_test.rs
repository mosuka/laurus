//! Issue #1696: a commit syncs each directory only as often as the order of
//! its writes needs.
//!
//! Before the fix, every `Storage::sync` of a `FileStorage` synced every
//! directory under the root, so a one-document commit of an engine with a
//! text field and a Flat vector field synced each of its 5 directories 10
//! times: 50 directory syncs. Now a sync syncs only the directories whose
//! entries changed since the last one, and saving a manifest syncs before
//! it writes the manifest, so the segment files it names are durable first.
//!
//! A later commit then syncs, in order:
//!
//! - `lexical/` 3 times: before its `segments.json` (the new segment file),
//!   after it, and after `metadata.json`;
//! - `vector/embedding/` 3 times: before its `segments.json` (the new
//!   segment file), after it, and after the second save that publishes the
//!   checkpoint;
//! - `documents/` twice: before its `segments.json` (the new segment file)
//!   and after it;
//! - the root once, after `commit_generation.json`. Truncating the WAL in
//!   place changes no directory entry.
//!
//! The first commit also creates `vector/`, `vector/embedding/` and
//! `documents/`, so it syncs `vector/` once and the root twice more. It
//! also publishes the document store's first manifest before its first
//! segment (Issue #1798), which syncs `documents/` once more.

use std::collections::BTreeMap;
use std::path::Path;

use tempfile::TempDir;

use laurus::lexical::TextOption;
use laurus::storage::durable::{SyncEvent, SyncTrace};
use laurus::storage::file::FileStorageConfig;
use laurus::storage::{StorageConfig, StorageFactory};
use laurus::vector::FlatOption;
use laurus::{DataValue, DistanceMetric, Document, Engine, FieldOption, Schema};

/// How many times each directory was synced, by its path relative to the
/// storage root (`.` for the root).
fn syncs_per_directory(root: &Path, events: &[SyncEvent]) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    for event in events {
        if let SyncEvent::Dir(dir) = event {
            let relative = dir.strip_prefix(root).unwrap();
            let name = if relative.as_os_str().is_empty() {
                ".".to_string()
            } else {
                relative.to_string_lossy().replace('\\', "/")
            };
            *counts.entry(name).or_insert(0) += 1;
        }
    }
    counts
}

fn counts(entries: &[(&str, usize)]) -> BTreeMap<String, usize> {
    entries
        .iter()
        .map(|(name, count)| (name.to_string(), *count))
        .collect()
}

#[tokio::test]
async fn a_commit_syncs_each_directory_only_as_often_as_its_order_needs() {
    let dir = TempDir::new().unwrap();
    let storage =
        StorageFactory::create(StorageConfig::File(FileStorageConfig::new(dir.path()))).unwrap();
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
    let engine = Engine::new(storage, schema).await.unwrap();

    let later = counts(&[
        (".", 1),
        ("documents", 2),
        ("lexical", 3),
        ("vector/embedding", 3),
    ]);
    let first = counts(&[
        (".", 3),
        ("documents", 3),
        ("lexical", 3),
        ("vector", 1),
        ("vector/embedding", 3),
    ]);
    for round in 0..3u32 {
        let doc = Document::builder()
            .add_field("title", DataValue::Text(format!("doc {round}")))
            .add_field(
                "embedding",
                DataValue::Vector(vec![round as f32 + 1.0, 0.5, 0.25, 0.125]),
            )
            .build();
        engine.put_document(&round.to_string(), doc).await.unwrap();

        // The commit runs on this thread (a current-thread runtime), so the
        // trace sees every sync it asks for.
        let trace = SyncTrace::start();
        engine.commit().await.unwrap();
        let synced = syncs_per_directory(dir.path(), &trace.events());
        drop(trace);

        let expected = if round == 0 { &first } else { &later };
        assert_eq!(&synced, expected, "commit {round}");
    }

    // A commit that replaces a document deletes its committed copy and
    // adds the new one. Its lexical store saves `segments.json` once, with
    // the deletion flag and the new segment together (Issue #1809), so it
    // syncs `lexical/` 3 times, as an adding commit does: before the
    // manifest (the new segment file and the `.delmap`), after it, and after
    // `metadata.json`. It used to save the flag first, which took a 4th.
    let replacing = counts(&[
        (".", 1),
        ("documents", 2),
        ("lexical", 3),
        ("vector/embedding", 4),
    ]);
    let doc = Document::builder()
        .add_field("title", DataValue::Text("doc 0, replaced".to_string()))
        .add_field("embedding", DataValue::Vector(vec![0.5, 0.5, 0.25, 0.125]))
        .build();
    engine.put_document("0", doc).await.unwrap();
    let trace = SyncTrace::start();
    engine.commit().await.unwrap();
    let synced = syncs_per_directory(dir.path(), &trace.events());
    drop(trace);
    assert_eq!(&synced, &replacing, "the replacing commit");
}
