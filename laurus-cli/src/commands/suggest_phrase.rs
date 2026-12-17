//! Phrase suggestions for a whole text (Issue #2004).
//!
//! Opens the index and asks
//! [`Engine::suggest_phrase`](laurus::Engine::suggest_phrase) for the
//! corrections: the engine analyzes the text with the field's analyzer,
//! takes each word's candidates from the field's committed terms and scores
//! their combinations with an n-gram language model over the field's
//! shingles, as Elasticsearch's phrase suggester does.

use std::path::Path;

use anyhow::{Context, Result};
use laurus::{PhraseSuggestRequest, PhraseSuggestResponse};

use crate::cli::SuggestPhraseCommand;
use crate::context;
use crate::output::{self, OutputFormat};

/// The engine's request for `cmd`: its text and field, and each setting
/// whose flag was given; the others keep [`PhraseSuggestRequest`]'s
/// defaults. The counts are read as `u32`, as the server reads them, and
/// widened.
fn request(cmd: &SuggestPhraseCommand) -> PhraseSuggestRequest {
    let mut request = PhraseSuggestRequest::new(cmd.field.clone(), cmd.text.clone());
    if let Some(size) = cmd.size {
        request.size = size as usize;
    }
    if let Some(gram_size) = cmd.gram_size {
        request.gram_size = Some(gram_size as usize);
    }
    if let Some(likelihood) = cmd.real_word_error_likelihood {
        request.real_word_error_likelihood = likelihood;
    }
    if let Some(confidence) = cmd.confidence {
        request.confidence = confidence;
    }
    if let Some(max_errors) = cmd.max_errors {
        request.max_errors = max_errors;
    }
    if let Some(separator) = &cmd.separator {
        request.separator = separator.clone();
    }
    if let Some(token_limit) = cmd.token_limit {
        request.token_limit = token_limit as usize;
    }
    if let Some(smoothing) = cmd.smoothing {
        request.smoothing = smoothing;
    }
    // clap requires both tags or neither.
    if let (Some(pre_tag), Some(post_tag)) = (&cmd.pre_tag, &cmd.post_tag) {
        request.highlight = Some((pre_tag.clone(), post_tag.clone()));
    }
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
    // Issue #2019.
    request.readings = cmd.readings;
    request
}

/// Open the index and return the engine's phrase suggestions for `cmd`.
///
/// Split out of [`run`] so tests can assert on the response without
/// capturing stdout.
///
/// # Errors
///
/// Returns an error if the index cannot be opened, or the engine refuses
/// the request: a field that is not an indexed Text field, or a setting
/// out of range.
pub(crate) async fn execute(
    cmd: &SuggestPhraseCommand,
    index_dir: &Path,
) -> Result<PhraseSuggestResponse> {
    let engine = context::open_index(index_dir).await?;
    engine
        .suggest_phrase(request(cmd))
        .context("Failed to suggest phrases")
}

/// Suggest corrections of the text of `cmd` and print them: a table of
/// suggestions, or the JSON the HTTP gateway returns.
///
/// # Errors
///
/// See [`execute`].
pub async fn run(cmd: SuggestPhraseCommand, index_dir: &Path, format: OutputFormat) -> Result<()> {
    let response = execute(&cmd, index_dir).await?;
    output::print_phrase_suggest_response(&response, format);
    Ok(())
}

#[cfg(test)]
mod tests {
    use laurus::spelling::Smoothing;
    use laurus::{Document, StringDistance, SuggestMode, SuggestWordComparator};

    use super::*;

    const SCHEMA: &str = r#"
[analyzers.shingles]
tokenizer = { type = "regex" }
token_filters = [{ type = "lowercase" }, { type = "shingle", max_shingle_size = 3 }]

[fields.title.Text]
analyzer = "shingles"

[fields.count.Integer]
indexed = true
"#;

    fn command(text: &str) -> SuggestPhraseCommand {
        SuggestPhraseCommand {
            text: text.to_string(),
            field: "title".to_string(),
            size: None,
            gram_size: None,
            real_word_error_likelihood: None,
            confidence: None,
            max_errors: None,
            separator: None,
            token_limit: None,
            smoothing: None,
            pre_tag: None,
            post_tag: None,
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
            readings: false,
        }
    }

    /// An index of Elasticsearch's example, "noble warriors" and "nobel
    /// prize", committed and closed, in a new directory.
    async fn index() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("schema.toml"), SCHEMA).unwrap();
        let engine = context::open_index(dir.path()).await.unwrap();
        for (i, title) in ["noble warriors", "nobel prize"].iter().enumerate() {
            let doc = Document::builder().add_text("title", *title).build();
            engine.put_document(&format!("doc{i}"), doc).await.unwrap();
        }
        engine.commit().await.unwrap();
        // `execute` opens its own engine over the directory, which the
        // first one locks until it closes (Issue #1086).
        drop(engine);
        dir
    }

    /// No flag leaves the engine's defaults; each flag sets its field.
    #[test]
    fn each_flag_sets_its_field() {
        let cmd = command("noble prize");
        assert_eq!(
            request(&cmd),
            PhraseSuggestRequest::new("title", "noble prize")
        );

        let cmd = SuggestPhraseCommand {
            size: Some(3),
            gram_size: Some(2),
            real_word_error_likelihood: Some(0.5),
            confidence: Some(0.0),
            max_errors: Some(2.0),
            separator: Some("_".to_string()),
            token_limit: Some(20),
            smoothing: Some(Smoothing::Laplace { alpha: 0.7 }),
            pre_tag: Some("<b>".to_string()),
            post_tag: Some("</b>".to_string()),
            num_sug: Some(4),
            suggest_mode: Some(SuggestMode::Always),
            max_edits: Some(1),
            min_prefix: Some(0),
            max_inspections: Some(7),
            accuracy: Some(0.25),
            threshold_frequency: Some(2.0),
            min_query_length: Some(1),
            max_query_length: Some(9),
            max_query_frequency: Some(0.5),
            comparator: Some(SuggestWordComparator::Frequency),
            string_distance: Some(StringDistance::Levenshtein),
            readings: true,
            ..command("noble prize")
        };
        let expected = PhraseSuggestRequest::new("title", "noble prize")
            .size(3)
            .gram_size(2)
            .real_word_error_likelihood(0.5)
            .confidence(0.0)
            .max_errors(2.0)
            .separator("_")
            .token_limit(20)
            .smoothing(Smoothing::Laplace { alpha: 0.7 })
            .highlight("<b>", "</b>")
            .num_sug(4)
            .suggest_mode(SuggestMode::Always)
            .max_edits(1)
            .min_prefix(0)
            .max_inspections(7)
            .accuracy(0.25)
            .threshold_frequency(2.0)
            .min_query_length(1)
            .max_query_length(9)
            .max_query_frequency(0.5)
            .comparator(SuggestWordComparator::Frequency)
            .string_distance(StringDistance::Levenshtein)
            .readings(true);
        assert_eq!(request(&cmd), expected);
    }

    /// The index corrects "noble prize" to "nobel prize", which it holds as
    /// a bigram, highlighting the changed word.
    #[tokio::test]
    async fn the_index_corrects_the_phrase() {
        let dir = index().await;
        let cmd = SuggestPhraseCommand {
            suggest_mode: Some(SuggestMode::Always),
            min_query_length: Some(1),
            pre_tag: Some("<em>".to_string()),
            post_tag: Some("</em>".to_string()),
            ..command("noble prize")
        };
        let response = execute(&cmd, dir.path()).await.unwrap();
        let first = &response.suggestions[0];
        assert_eq!(first.text, "nobel prize");
        assert_eq!(first.highlighted.as_deref(), Some("<em>nobel</em> prize"));
    }

    /// A field that is not an indexed Text field is refused, naming it.
    #[tokio::test]
    async fn a_field_that_is_not_text_is_refused() {
        let dir = index().await;
        let cmd = SuggestPhraseCommand {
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
