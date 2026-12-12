//! Spelling suggestions for each word of a text (Issue #1945).
//!
//! Opens the index and asks [`Engine::suggest`](laurus::Engine::suggest)
//! for the corrections: the engine analyzes the text with the field's
//! analyzer and checks each token against the field's committed terms.

use std::path::Path;

use anyhow::{Context, Result};
use laurus::{SuggestRequest, SuggestResponse};

use crate::cli::SuggestCommand;
use crate::context;
use crate::output::{self, OutputFormat};

/// The engine's request for `cmd`: its text and field, and each setting
/// whose flag was given; the others keep [`SuggestRequest`]'s defaults.
/// The counts are read as `u32`, as the server reads them, and widened.
fn request(cmd: &SuggestCommand) -> SuggestRequest {
    let mut request = SuggestRequest::new(cmd.field.clone(), cmd.text.clone());
    if let Some(num_sug) = cmd.num_sug {
        request.num_sug = num_sug as usize;
    }
    if let Some(suggest_mode) = cmd.suggest_mode {
        request.suggest_mode = suggest_mode;
    }
    if let Some(max_edits) = cmd.max_edits {
        request.max_edits = max_edits;
    }
    if let Some(min_prefix) = cmd.min_prefix {
        request.min_prefix = min_prefix as usize;
    }
    if let Some(max_inspections) = cmd.max_inspections {
        request.max_inspections = max_inspections as usize;
    }
    if let Some(accuracy) = cmd.accuracy {
        request.accuracy = accuracy;
    }
    if let Some(threshold_frequency) = cmd.threshold_frequency {
        request.threshold_frequency = threshold_frequency;
    }
    if let Some(min_query_length) = cmd.min_query_length {
        request.min_query_length = min_query_length as usize;
    }
    if let Some(max_query_length) = cmd.max_query_length {
        request.max_query_length = Some(max_query_length as usize);
    }
    if let Some(max_query_frequency) = cmd.max_query_frequency {
        request.max_query_frequency = max_query_frequency;
    }
    if let Some(comparator) = cmd.comparator {
        request.comparator = comparator;
    }
    if let Some(string_distance) = cmd.string_distance {
        request.string_distance = string_distance;
    }
    request
}

/// Open the index and return the engine's suggestions for `cmd`.
///
/// Split out of [`run`] so tests can assert on the response without
/// capturing stdout.
///
/// # Errors
///
/// Returns an error if the index cannot be opened, or the engine refuses
/// the request: a field that is not an indexed Text field, or a setting
/// out of range.
pub(crate) async fn execute(cmd: &SuggestCommand, index_dir: &Path) -> Result<SuggestResponse> {
    let engine = context::open_index(index_dir).await?;
    engine
        .suggest(request(cmd))
        .context("Failed to suggest corrections")
}

/// Suggest corrections for the text of `cmd` and print them: a table of
/// tokens and suggestions, or the JSON the HTTP gateway returns.
///
/// # Errors
///
/// See [`execute`].
pub async fn run(cmd: SuggestCommand, index_dir: &Path, format: OutputFormat) -> Result<()> {
    let response = execute(&cmd, index_dir).await?;
    output::print_suggest_response(&response, format);
    Ok(())
}

#[cfg(test)]
mod tests {
    use laurus::{Document, StringDistance, SuggestMode, SuggestWordComparator};

    use super::*;

    const SCHEMA: &str = r#"
[fields.body.Text]
indexed = true
stored = true

[fields.count.Integer]
indexed = true
"#;

    /// "engine" is in 2 documents, "search" in 2 and "engin" in 1.
    const BODIES: [&str; 4] = ["search engine", "search index", "engine room", "engin"];

    fn command(text: &str) -> SuggestCommand {
        SuggestCommand {
            text: text.to_string(),
            field: "body".to_string(),
            num_sug: None,
            suggest_mode: None,
            max_edits: None,
            min_prefix: None,
            max_inspections: None,
            accuracy: None,
            threshold_frequency: None,
            min_query_length: None,
            max_query_length: None,
            max_query_frequency: None,
            comparator: None,
            string_distance: None,
        }
    }

    /// An index of [`BODIES`], committed and closed, in a new directory.
    async fn index() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("schema.toml"), SCHEMA).unwrap();
        let engine = context::open_index(dir.path()).await.unwrap();
        for (i, body) in BODIES.iter().enumerate() {
            let doc = Document::builder().add_text("body", *body).build();
            engine.put_document(&format!("doc{i}"), doc).await.unwrap();
        }
        engine.commit().await.unwrap();
        // `execute` opens its own engine over the directory, which the
        // first one locks until it closes (Issue #1086).
        drop(engine);
        dir
    }

    /// The words of each token, in order.
    fn words(response: &SuggestResponse) -> Vec<Vec<&str>> {
        response
            .tokens
            .iter()
            .map(|token| token.words.iter().map(|w| w.string.as_str()).collect())
            .collect()
    }

    /// No flag leaves the engine's defaults; each flag sets its field.
    #[test]
    fn each_flag_sets_its_field() {
        let cmd = command("serch");
        assert_eq!(request(&cmd), SuggestRequest::new("body", "serch"));

        let cmd = SuggestCommand {
            num_sug: Some(3),
            suggest_mode: Some(SuggestMode::Always),
            max_edits: Some(1),
            min_prefix: Some(0),
            max_inspections: Some(7),
            accuracy: Some(0.25),
            threshold_frequency: Some(2.0),
            min_query_length: Some(2),
            max_query_length: Some(9),
            max_query_frequency: Some(0.5),
            comparator: Some(SuggestWordComparator::Frequency),
            string_distance: Some(StringDistance::JaroWinkler),
            ..command("serch")
        };
        let expected = SuggestRequest::new("body", "serch")
            .num_sug(3)
            .suggest_mode(SuggestMode::Always)
            .max_edits(1)
            .min_prefix(0)
            .max_inspections(7)
            .accuracy(0.25)
            .threshold_frequency(2.0)
            .min_query_length(2)
            .max_query_length(9)
            .max_query_frequency(0.5)
            .comparator(SuggestWordComparator::Frequency)
            .string_distance(StringDistance::JaroWinkler);
        assert_eq!(request(&cmd), expected);
    }

    /// Each token of the text gets its suggestions from the index, and the
    /// flags reach the engine.
    #[tokio::test]
    async fn the_index_suggests_corrections() {
        let dir = index().await;

        let response = execute(&command("serch engne"), dir.path()).await.unwrap();
        assert_eq!(words(&response), [vec!["search"], vec!["engine", "engin"]]);
        let offsets: Vec<(usize, usize)> = response
            .tokens
            .iter()
            .map(|token| (token.start_offset, token.end_offset))
            .collect();
        assert_eq!(offsets, [(0, 5), (6, 11)]);

        let cmd = SuggestCommand {
            suggest_mode: Some(SuggestMode::Always),
            ..command("engin")
        };
        let response = execute(&cmd, dir.path()).await.unwrap();
        assert_eq!(words(&response), [vec!["engine"]]);
    }

    /// A field that is not an indexed Text field is refused, naming it.
    #[tokio::test]
    async fn a_field_that_is_not_text_is_refused() {
        let dir = index().await;
        let cmd = SuggestCommand {
            field: "count".to_string(),
            ..command("1")
        };
        let error = execute(&cmd, dir.path()).await.unwrap_err();
        assert!(
            format!("{error:#}").contains("field 'count' is not a Text field"),
            "{error:#}"
        );
    }
}
