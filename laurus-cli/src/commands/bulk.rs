//! Implementations for the `put docs` / `add docs` bulk-ingest subcommands.
//!
//! Streams a JSONL file — one `{"id": "...", "fields": {...}}` entry per
//! line — and applies it through the engine's batch API
//! ([`Engine::put_documents`](laurus::Engine::put_documents) /
//! [`Engine::add_documents`](laurus::Engine::add_documents)), which pays one
//! WAL fsync per batch instead of one per record. Unlike the singular
//! `put doc` / `add doc` commands, bulk ingestion commits automatically:
//! every `--commit-every` applied documents and once at the end.

use std::io::BufRead;
use std::path::Path;

use anyhow::{Context, Result, bail};
use laurus::Document;

use crate::context;
use crate::json_doc::document_from_value;

/// Whether a bulk run upserts (`put docs`) or appends chunks (`add docs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BulkMode {
    /// Upsert: duplicate ids replace earlier versions (last occurrence wins).
    Put,
    /// Chunk append: repeated ids accumulate as chunks.
    Add,
}

/// Parse one JSONL line into an `(id, document)` pair.
///
/// Each line must be a JSON object of the shape `{"id": "...", "fields":
/// {...}}` — the same document JSON shape as `put doc --data`, with the
/// external ID as a sibling top-level key. Shared with the `train
/// pq-codebook` command (Issue #631), which reads the same JSONL shape and
/// extracts the training vectors from one field.
///
/// # Arguments
///
/// * `line` - The raw line content (must not be blank).
/// * `line_no` - 1-based line number, used in error messages.
///
/// # Errors
///
/// Returns an error naming the line when the text is not valid JSON, the
/// `id` key is missing or not a string, or the `fields` object cannot be
/// converted into a [`Document`] (see [`document_from_value`]).
pub(crate) fn parse_entry(line: &str, line_no: usize) -> Result<(String, Document)> {
    let value: serde_json::Value = serde_json::from_str(line)
        .with_context(|| format!("line {line_no}: failed to parse JSON"))?;
    let id = value
        .get("id")
        .and_then(|v| v.as_str())
        .with_context(|| format!("line {line_no}: missing string \"id\""))?
        .to_string();
    // `anyhow::Context::with_context` would bury the original message (with
    // its migration hint) as a source that `to_string()` never shows, so
    // the line prefix is folded into a fresh message instead.
    let doc = document_from_value(&value).map_err(|e| anyhow::anyhow!("line {line_no}: {e}"))?;
    Ok((id, doc))
}

/// Execute the `put docs` / `add docs` command.
///
/// Reads `file` line by line (blank lines are skipped), groups entries into
/// batches of `batch_size`, and applies each batch via the engine's bulk API.
/// Commits after every `commit_every` applied documents (`0` disables the
/// periodic commits) and once at the end, then prints the applied count.
///
/// On a mid-batch failure the engine's fail-fast semantics apply: the error
/// message names the offending **line** of the input file, the applied prefix
/// is committed (so the work is not lost; the message says so if that fails
/// too, and the write-ahead log keeps it), and re-running with the remaining
/// suffix of the file is idempotent under `put` mode.
///
/// # Arguments
///
/// * `file` - Path to the JSONL file to ingest.
/// * `mode` - [`BulkMode::Put`] (upsert) or [`BulkMode::Add`] (chunk append).
/// * `batch_size` - Documents per engine batch call (must be > 0).
/// * `commit_every` - Commit every N applied documents; `0` = final only.
/// * `index_dir` - Path to the index directory holding the index.
///
/// # Errors
///
/// Returns an error if the index cannot be opened, the file cannot be read,
/// a line fails to parse, or the engine rejects a batch (the message carries
/// the failing line number and the count applied before the failure).
pub async fn run(
    file: &Path,
    mode: BulkMode,
    batch_size: usize,
    commit_every: usize,
    index_dir: &Path,
) -> Result<()> {
    if batch_size == 0 {
        bail!("--batch-size must be greater than 0");
    }

    // Hand the commit cadence to the engine's auto-commit policy (Issue #890):
    // `--commit-every n` opens the engine with `CommitPolicy::EveryDocs(n)`, so
    // the engine commits every n documents (including within a single
    // `put_documents` call) instead of the client committing in this loop.
    // `--commit-every 0` (the default) keeps manual control: only the final
    // commit below runs.
    let engine = if commit_every > 0 {
        context::open_index_with(
            index_dir,
            laurus::CommitPolicy::EveryDocs(commit_every),
            laurus::QueryCacheLimits::default(),
        )
        .await?
    } else {
        context::open_index(index_dir).await?
    };
    let reader = std::io::BufReader::new(
        std::fs::File::open(file)
            .with_context(|| format!("failed to open JSONL file '{}'", file.display()))?,
    );

    let mut batch: Vec<(String, Document)> = Vec::with_capacity(batch_size);
    // 1-based input line number of each entry in `batch`, for error reports.
    let mut batch_lines: Vec<usize> = Vec::with_capacity(batch_size);
    let mut applied: usize = 0;

    let flush = async |batch: Vec<(String, Document)>,
                       lines: Vec<usize>,
                       already_applied: usize|
           -> Result<usize> {
        if batch.is_empty() {
            return Ok(0);
        }
        let size = batch.len();
        let result = match mode {
            BulkMode::Put => engine.put_documents(batch).await,
            BulkMode::Add => engine.add_documents(batch).await,
        };
        if let Err(e) = result {
            // Commit the applied prefix so completed work survives, then
            // surface the failing input line. The commit fails too while
            // the schema cannot be saved (Issue #2070).
            let (kept, uncommitted) = match engine.commit().await {
                Ok(()) => ("applied and committed before the failure", None),
                Err(commit) => (
                    "applied before the failure",
                    Some(format!(
                        "committing the documents applied before the failure failed too \
                         ({commit}); the write-ahead log keeps those not committed yet, and the \
                         next command that opens the index applies them"
                    )),
                ),
            };
            if let laurus::LaurusError::BatchIngest {
                failed_index,
                failed_id,
                applied: batch_applied,
                ..
            } = &e
            {
                let line = lines.get(*failed_index).copied().unwrap_or(0);
                bail!(
                    "line {line} (id '{failed_id}'): {e} — {} documents were {kept}{}",
                    already_applied + batch_applied,
                    uncommitted.map_or(String::new(), |why| format!("; {why}"))
                );
            }
            let error = anyhow::Error::from(e);
            return Err(match uncommitted {
                Some(why) => error.context(why),
                None => error,
            });
        }
        Ok(size)
    };

    for (index, line) in reader.lines().enumerate() {
        let line_no = index + 1;
        let line = line.with_context(|| format!("line {line_no}: failed to read"))?;
        if line.trim().is_empty() {
            continue;
        }
        let (id, doc) = parse_entry(&line, line_no)?;
        batch.push((id, doc));
        batch_lines.push(line_no);

        if batch.len() >= batch_size {
            let docs = std::mem::take(&mut batch);
            let lines = std::mem::take(&mut batch_lines);
            let flushed = flush(docs, lines, applied).await?;
            applied += flushed;
            // The engine auto-commits every `commit_every` docs when set; report
            // ingest progress per batch.
            if commit_every > 0 {
                println!("... {applied} documents applied");
            }
        }
    }
    applied += flush(batch, batch_lines, applied).await?;
    // Final commit flushes the trailing remainder (the last < commit_every docs
    // that did not reach an auto-commit boundary, or the whole run when
    // --commit-every is 0).
    engine.commit().await?;

    let verb = match mode {
        BulkMode::Put => "put (upserted)",
        BulkMode::Add => "added as chunks",
    };
    println!("{applied} documents {verb} and committed.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_entry_accepts_the_put_doc_data_shape() {
        let line = r#"{"id": "doc1", "fields": {"title": "Hello"}}"#;
        let (id, doc) = parse_entry(line, 1).unwrap();
        assert_eq!(id, "doc1");
        assert!(doc.fields.contains_key("title"));
    }

    #[test]
    fn parse_entry_names_the_failing_line() {
        let err = parse_entry("{not json", 42).unwrap_err();
        assert!(
            err.to_string().contains("line 42"),
            "error must carry the line number: {err}"
        );

        let err = parse_entry(r#"{"fields": {}}"#, 7).unwrap_err();
        assert!(
            err.to_string().contains("line 7"),
            "a missing id must also name the line: {err}"
        );
    }

    #[test]
    fn parse_entry_rejects_old_tagged_format_with_a_hint() {
        let err =
            parse_entry(r#"{"id": "doc1", "fields": {"title": {"Text": "Hi"}}}"#, 3).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("line 3"), "must name the line: {msg}");
        assert!(msg.contains("hint"), "must include a migration hint: {msg}");
    }

    /// Issue #2070: when a line adds a field that `schema.toml` cannot take,
    /// the commit of the lines before it is refused as well. The error says
    /// so, and the next command has them. It used to say that they were
    /// committed.
    #[tokio::test]
    async fn bulk_put_says_when_the_applied_prefix_is_not_committed() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("schema.toml"),
            "dynamic_field_policy = \"Dynamic\"\n[fields.title.Text]\n",
        )
        .unwrap();
        let jsonl = dir.path().join("docs.jsonl");
        std::fs::write(
            &jsonl,
            "{\"id\": \"a\", \"fields\": {\"title\": \"t\"}}\n\
             {\"id\": \"b\", \"fields\": {\"n\": 1}}\n",
        )
        .unwrap();
        // The temporary file that replaces schema.toml cannot be created.
        let blocked = dir.path().join(laurus::index_dir::SCHEMA_TMP_FILE);
        std::fs::create_dir(&blocked).unwrap();

        let error = run(&jsonl, BulkMode::Put, 10, 0, dir.path())
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains("line 2 (id 'b')"), "{error}");
        assert!(
            error.contains("1 documents were applied before the failure; committing"),
            "{error}"
        );

        let engine = context::open_index(dir.path()).await.unwrap();
        assert_eq!(engine.get_documents("a").await.unwrap().len(), 1);
        assert!(engine.get_documents("b").await.unwrap().is_empty());
    }

    /// End-to-end: `put docs` ingests a JSONL file (small batches + periodic
    /// commits + in-batch dedup) and the docs are retrievable afterwards.
    #[tokio::test]
    async fn bulk_put_ingests_jsonl_end_to_end() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("schema.toml"),
            "[fields.title.Text]\nstored = true\nindexed = true\n",
        )
        .unwrap();

        let jsonl_path = dir.path().join("docs.jsonl");
        let mut jsonl = String::new();
        for i in 0..7 {
            jsonl.push_str(&format!(
                "{{\"id\": \"doc{i}\", \"fields\": {{\"title\": \"t{i}\"}}}}\n",
            ));
        }
        // Blank line + a duplicate id (must dedup, last wins under put mode).
        jsonl.push('\n');
        jsonl.push_str("{\"id\": \"doc0\", \"fields\": {\"title\": \"t0v2\"}}\n");
        std::fs::write(&jsonl_path, jsonl).unwrap();

        // batch_size 3 exercises multiple flushes; commit_every 5 exercises
        // the periodic commit path.
        run(&jsonl_path, BulkMode::Put, 3, 5, dir.path())
            .await
            .unwrap();

        let engine = context::open_index(dir.path()).await.unwrap();
        let docs = engine.get_documents("doc0").await.unwrap();
        assert_eq!(docs.len(), 1, "duplicate id must dedup under put mode");
        let title = docs[0]
            .fields
            .get("title")
            .and_then(|v| v.as_text())
            .unwrap();
        assert_eq!(title, "t0v2", "the last occurrence must win");
        for i in 1..7 {
            assert_eq!(
                engine
                    .get_documents(&format!("doc{i}"))
                    .await
                    .unwrap()
                    .len(),
                1,
                "doc{i} must be ingested"
            );
        }
    }
}
