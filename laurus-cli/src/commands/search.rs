//! One-shot search query execution.
//!
//! Opens the index and hands the raw query string to the engine as a
//! [`SearchQuery::Dsl`](laurus::SearchQuery::Dsl). The engine parses it
//! with its own `UnifiedQueryParser`
//! ([`Engine::unified_query_parser`](laurus::Engine::unified_query_parser)),
//! which is built from the index's `PerFieldAnalyzer` — so a field
//! configured with a Japanese (Lindera) analyzer in `schema.toml` is
//! analyzed with that analyzer at query time too. Building a
//! `LexicalQueryParser::with_standard_analyzer()` here instead silently
//! ignored per-field analyzers and made Japanese queries return nothing.

use std::path::Path;

use anyhow::{Context, Result};
use laurus::vector::Vector;
use laurus::{GroupBy, RescoreOptions, SearchRequestBuilder, SearchResponse, SortField, SortOrder};

use crate::cli::SearchCommand;
use crate::context;
use crate::output::{self, OutputFormat};

/// Open the index and execute the query, returning the engine's response:
/// its raw hits, and the total hit count when `--track-total-hits` asked
/// for one (Issue #1472).
///
/// Split out of [`run`] so tests can assert on the response without
/// capturing stdout.
///
/// # Arguments
///
/// * `cmd` - Parsed [`SearchCommand`] carrying the query string, limit and
///   offset.
/// * `index_dir` - Path to the index directory holding the index.
///
/// # Errors
///
/// Returns an error if the index cannot be opened, the query string is not
/// valid DSL, it references a field outside the schema, or execution fails.
pub(crate) async fn execute(cmd: &SearchCommand, index_dir: &Path) -> Result<SearchResponse> {
    let engine = context::open_index(index_dir).await?;

    let mut builder = SearchRequestBuilder::new()
        .query_dsl(cmd.query.clone())
        .limit(cmd.limit)
        .offset(cmd.offset);
    if !cmd.highlight.is_empty() {
        builder = builder.highlight(cmd.highlight.clone());
    }
    if let Some(rescore) = rescore_options(cmd)? {
        builder = builder.rescore(rescore);
    }
    if let Some(field) = &cmd.group_by {
        let group_by = GroupBy::new(field.clone());
        builder = builder.group_by(match cmd.group_size {
            Some(group_size) => group_by.group_size(group_size),
            None => group_by,
        });
    }
    if let Some(track_total_hits) = cmd.track_total_hits {
        builder = builder.track_total_hits(track_total_hits);
    }
    if let Some(spell_correction) = &cmd.spell_correction {
        builder = builder.spell_correction(spell_correction.clone());
    }
    if let Some(sort_by) = sort_by(cmd) {
        builder = builder.sort_by(sort_by);
    }
    if let (Some(field), Some(center)) = (&cmd.distance, cmd.distance_center) {
        builder = builder.distance(field.clone(), center);
    }

    engine
        .search(builder.build())
        .await
        .context("Failed to execute search")
}

/// The sort the `--sort-*` flags ask for, if any (Issue #2143): by distance
/// with `--sort-center`, by the field's value without it. clap enforces that
/// the other flags come with `--sort-by`; the engine validates the values.
fn sort_by(cmd: &SearchCommand) -> Option<SortField> {
    let field = cmd.sort_by.clone()?;
    let order = cmd.sort_order.unwrap_or(SortOrder::Asc);
    Some(match cmd.sort_center {
        Some(center) => SortField::Distance {
            field,
            center,
            order,
        },
        None => SortField::Field { name: field, order },
    })
}

/// The rescore the `--rescore-*` flags ask for, if any (Issue #1351).
///
/// clap already enforces that `--rescore-field` comes with exactly one of
/// `--rescore-text` and `--rescore-vectors`; the engine validates the
/// values.
///
/// # Errors
///
/// Returns an error if `--rescore-vectors` is not a JSON array of numeric
/// arrays.
fn rescore_options(cmd: &SearchCommand) -> Result<Option<RescoreOptions>> {
    let Some(field) = &cmd.rescore_field else {
        return Ok(None);
    };
    let options = match (&cmd.rescore_text, &cmd.rescore_vectors) {
        (Some(text), _) => RescoreOptions::late_interaction_text(field.clone(), text.clone()),
        (None, Some(json)) => {
            let vectors: Vec<Vec<f32>> = serde_json::from_str(json)
                .context("--rescore-vectors must be a JSON array of numeric arrays")?;
            RescoreOptions::late_interaction(
                field.clone(),
                vectors.into_iter().map(Vector::new).collect(),
            )
        }
        (None, None) => anyhow::bail!("--rescore-field needs --rescore-text or --rescore-vectors"),
    };
    Ok(Some(match cmd.rescore_window {
        Some(window_size) => options.window_size(window_size),
        None => options,
    }))
}

/// Execute a search command against the index and print the results.
///
/// Opens the index at `index_dir` and runs the query string as DSL,
/// letting the engine parse it with the schema's own per-field analyzers.
///
/// # Arguments
///
/// * `cmd` - Parsed [`SearchCommand`] containing the query string, limit,
///   and offset.
/// * `index_dir` - Path to the index directory holding the index.
/// * `format` - The desired output format (table or JSON).
///
/// # Returns
///
/// Returns `Ok(())` on success after printing results.
///
/// # Errors
///
/// See [`execute`].
pub async fn run(cmd: SearchCommand, index_dir: &Path, format: OutputFormat) -> Result<()> {
    let response = execute(&cmd, index_dir).await?;
    output::print_search_response(&response, format);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A schema whose `body` field uses a bigram analyzer. Bigrams give a
    /// dictionary-free stand-in for a morphological tokenizer: one bare
    /// query term analyzes into several tokens, exactly the situation the
    /// CLI used to get wrong (it always analyzed queries with
    /// `StandardAnalyzer`, ignoring this per-field analyzer).
    const BIGRAM_SCHEMA: &str = r#"
default_fields = ["body"]

[fields.body.Text]
indexed = true
stored = true
analyzer = "ja_bigram"

[analyzers.ja_bigram]
tokenizer = { type = "ngram", min_gram = 2, max_gram = 2 }
"#;

    fn search_command(query: &str) -> SearchCommand {
        SearchCommand {
            query: query.to_string(),
            limit: 10,
            offset: 0,
            highlight: Vec::new(),
            rescore_field: None,
            rescore_text: None,
            rescore_vectors: None,
            rescore_window: None,
            group_by: None,
            group_size: None,
            track_total_hits: None,
            spell_correction: None,
            sort_by: None,
            sort_center: None,
            sort_order: None,
            distance: None,
            distance_center: None,
        }
    }

    /// The direct regression: a query against a field with a non-default
    /// analyzer must be analyzed with *that* analyzer, not
    /// `StandardAnalyzer`. Without the fix, the query term never matches
    /// any bigram token and this returns zero hits.
    #[tokio::test]
    async fn search_analyzes_the_query_with_the_schema_analyzer() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("schema.toml"), BIGRAM_SCHEMA).unwrap();

        let engine = context::open_index(dir.path()).await.unwrap();
        engine
            .put_document(
                "doc1",
                laurus::Document::builder()
                    .add_field("body", "吾輩は猫である")
                    .build(),
            )
            .await
            .unwrap();
        engine.commit().await.unwrap();
        // Issue #1086: `Engine::build()` now takes an exclusive lock on
        // the storage directory, so this handle must close before
        // `execute` opens a second `Engine` over the same directory --
        // exactly what a real CLI invocation would do anyway (each
        // `laurus` command is a separate process that exits when done).
        drop(engine);

        let results = execute(&search_command("吾輩は猫"), dir.path())
            .await
            .unwrap()
            .results;
        assert!(
            !results.is_empty(),
            "query must match via the field's own analyzer"
        );
    }

    /// Issue #1960: `--spell-correction` reaches the engine: a misspelled
    /// query gets its collation, and below `replace_below` its results.
    #[tokio::test]
    async fn search_corrects_the_spelling_when_asked() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("schema.toml"),
            "default_fields = [\"body\"]\n\n[fields.body.Text]\n",
        )
        .unwrap();
        let engine = context::open_index(dir.path()).await.unwrap();
        for (id, body) in [("doc1", "search engine"), ("doc2", "search index")] {
            let doc = laurus::Document::builder().add_field("body", body).build();
            engine.put_document(id, doc).await.unwrap();
        }
        engine.commit().await.unwrap();
        drop(engine);

        let command = |correction: Option<laurus::SpellCorrection>| SearchCommand {
            spell_correction: correction,
            ..search_command("serch")
        };
        let response = execute(&command(None), dir.path()).await.unwrap();
        assert!(response.spell_correction.is_none());

        let response = execute(&command(Some(laurus::SpellCorrection::new())), dir.path())
            .await
            .unwrap();
        let correction = response.spell_correction.unwrap();
        assert_eq!(correction.collations[0].query, "search");
        assert!(response.results.is_empty());

        let replace = laurus::SpellCorrection::new().replace_below(1);
        let response = execute(&command(Some(replace)), dir.path()).await.unwrap();
        assert!(response.spell_correction.unwrap().replaced);
        assert_eq!(response.results.len(), 2);
    }

    /// A bare (unquoted) multi-token query ORs its analyzed tokens, so a
    /// document sharing only *some* of them still matches — the CLI-level
    /// combination of the analyzer fix (this file) and the OR-not-phrase
    /// change (`lexical/query/parser.rs`).
    #[tokio::test]
    async fn search_ors_the_analyzed_tokens_of_a_bare_query() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("schema.toml"), BIGRAM_SCHEMA).unwrap();

        let engine = context::open_index(dir.path()).await.unwrap();
        engine
            .put_document(
                "doc1",
                laurus::Document::builder()
                    .add_field("body", "吾輩は猫である")
                    .build(),
            )
            .await
            .unwrap();
        engine
            .put_document(
                "doc2",
                laurus::Document::builder()
                    .add_field("body", "猫が吾輩を見た")
                    .build(),
            )
            .await
            .unwrap();
        engine.commit().await.unwrap();
        // Issue #1086: `Engine::build()` now takes an exclusive lock on
        // the storage directory, so this handle must close before
        // `execute` opens a second `Engine` over the same directory --
        // exactly what a real CLI invocation would do anyway (each
        // `laurus` command is a separate process that exits when done).
        drop(engine);

        let results = execute(&search_command("吾輩は猫"), dir.path())
            .await
            .unwrap()
            .results;
        assert_eq!(
            results.len(),
            2,
            "both docs share bigrams with the query, expected 2 hits, got {results:?}"
        );
    }

    /// `_id` must be queryable — the reserved field is not in
    /// `schema.fields`, so `known_fields` (engine.rs) must special-case it.
    #[tokio::test]
    async fn search_by_reserved_id_field_is_not_rejected() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("schema.toml"), BIGRAM_SCHEMA).unwrap();

        let engine = context::open_index(dir.path()).await.unwrap();
        engine
            .put_document(
                "doc1",
                laurus::Document::builder()
                    .add_field("body", "吾輩は猫である")
                    .build(),
            )
            .await
            .unwrap();
        engine.commit().await.unwrap();
        // Issue #1086: `Engine::build()` now takes an exclusive lock on
        // the storage directory, so this handle must close before
        // `execute` opens a second `Engine` over the same directory --
        // exactly what a real CLI invocation would do anyway (each
        // `laurus` command is a separate process that exits when done).
        drop(engine);

        let results = execute(&search_command("_id:doc1"), dir.path())
            .await
            .unwrap()
            .results;
        assert_eq!(results.len(), 1);
    }

    /// A typo'd / undeclared field name must fail with a message naming
    /// it — the DSL path validates field references, unlike the previous
    /// hand-built `LexicalQueryParser` which silently matched nothing.
    #[tokio::test]
    async fn search_rejects_a_typoed_field_with_a_named_error() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("schema.toml"), BIGRAM_SCHEMA).unwrap();
        context::open_index(dir.path()).await.unwrap();

        let err = execute(&search_command("bod:猫"), dir.path())
            .await
            .expect_err("undeclared field must be rejected");
        // `execute` wraps the engine's error with `.context(...)`; anyhow's
        // `Display` shows only the outermost message, so check the full
        // chain (`Debug`, which anyhow renders with "Caused by: ...").
        let chain = format!("{err:?}");
        assert!(chain.contains("bod"), "{chain}");
    }

    /// `limit` and `offset` from the command must still be honoured
    /// through the DSL path.
    #[tokio::test]
    async fn search_honours_limit_and_offset() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("schema.toml"), BIGRAM_SCHEMA).unwrap();

        let engine = context::open_index(dir.path()).await.unwrap();
        for i in 0..5 {
            engine
                .put_document(
                    &format!("doc{i}"),
                    laurus::Document::builder()
                        .add_field("body", "吾輩は猫である")
                        .build(),
                )
                .await
                .unwrap();
        }
        engine.commit().await.unwrap();
        // Issue #1086: `Engine::build()` now takes an exclusive lock on
        // the storage directory, so this handle must close before
        // `execute` opens a second `Engine` over the same directory --
        // exactly what a real CLI invocation would do anyway (each
        // `laurus` command is a separate process that exits when done).
        drop(engine);

        // The bigram analyzer needs a 2+ character query to produce any
        // token at all (min_gram = 2).
        let limited = execute(
            &SearchCommand {
                limit: 2,
                ..search_command("猫で")
            },
            dir.path(),
        )
        .await
        .unwrap()
        .results;
        assert_eq!(limited.len(), 2);
    }

    /// Issue #1472: `--track-total-hits` counts the matches beyond the
    /// page: exactly below the threshold and with `true`, as a lower bound
    /// of the threshold from it on, and not at all without the flag or
    /// with `false`.
    #[tokio::test]
    async fn search_counts_the_matches_when_asked() {
        use laurus::{TotalHits, TrackTotalHits};

        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("schema.toml"), BIGRAM_SCHEMA).unwrap();
        let engine = context::open_index(dir.path()).await.unwrap();
        for i in 0..5 {
            engine
                .put_document(
                    &format!("doc{i}"),
                    laurus::Document::builder()
                        .add_field("body", "吾輩は猫である")
                        .build(),
                )
                .await
                .unwrap();
        }
        engine.commit().await.unwrap();
        drop(engine);

        let mut totals = Vec::new();
        for track_total_hits in [
            None,
            Some(TrackTotalHits::Disabled),
            Some(TrackTotalHits::UpTo(1000)),
            Some(TrackTotalHits::UpTo(3)),
            Some(TrackTotalHits::Exact),
        ] {
            let response = execute(
                &SearchCommand {
                    limit: 2,
                    track_total_hits,
                    ..search_command("猫で")
                },
                dir.path(),
            )
            .await
            .unwrap();
            assert_eq!(response.results.len(), 2, "{track_total_hits:?}");
            totals.push(response.total_hits);
        }
        assert_eq!(
            totals,
            [
                None,
                None,
                Some(TotalHits::exact(5)),
                Some(TotalHits::at_least(3)),
                Some(TotalHits::exact(5)),
            ]
        );
    }

    /// Table-formatting a Japanese result must not panic — this is the
    /// `output.rs` char-boundary fix exercised through the real search
    /// path.
    #[tokio::test]
    async fn search_on_a_japanese_result_prints_without_panicking() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("schema.toml"), BIGRAM_SCHEMA).unwrap();

        let engine = context::open_index(dir.path()).await.unwrap();
        let long_text = "吾輩は猫である。名前はまだ無い。".repeat(10);
        engine
            .put_document(
                "doc1",
                laurus::Document::builder()
                    .add_field("body", long_text)
                    .build(),
            )
            .await
            .unwrap();
        engine.commit().await.unwrap();
        // Issue #1086: `Engine::build()` now takes an exclusive lock on
        // the storage directory, so this handle must close before
        // `execute` opens a second `Engine` over the same directory --
        // exactly what a real CLI invocation would do anyway (each
        // `laurus` command is a separate process that exits when done).
        drop(engine);

        // 2+ characters: the bigram analyzer needs at least min_gram (2).
        let response = execute(&search_command("猫で"), dir.path()).await.unwrap();
        output::print_search_response(&response, OutputFormat::Table);
        output::print_search_response(&response, OutputFormat::Json);
    }

    /// `--highlight body` (Issue #1134) must reach the engine and come back
    /// as fragments on the matching hit.
    #[tokio::test]
    async fn search_with_highlight_returns_fragments_for_the_requested_field() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("schema.toml"), BIGRAM_SCHEMA).unwrap();

        let engine = context::open_index(dir.path()).await.unwrap();
        engine
            .put_document(
                "doc1",
                laurus::Document::builder()
                    .add_field("body", "吾輩は猫である")
                    .build(),
            )
            .await
            .unwrap();
        engine.commit().await.unwrap();
        // Issue #1086: `Engine::build()` now takes an exclusive lock on
        // the storage directory, so this handle must close before
        // `execute` opens a second `Engine` over the same directory --
        // exactly what a real CLI invocation would do anyway (each
        // `laurus` command is a separate process that exits when done).
        drop(engine);

        let results = execute(
            &SearchCommand {
                highlight: vec!["body".to_string()],
                ..search_command("吾輩は猫")
            },
            dir.path(),
        )
        .await
        .unwrap()
        .results;

        assert_eq!(results.len(), 1);
        let fragments = results[0]
            .highlights
            .get("body")
            .expect("body must be highlighted");
        assert!(
            fragments.iter().any(|f| f.contains("<mark>")),
            "{fragments:?}"
        );
    }

    /// Without `--highlight`, every hit's `highlights` stays empty — the
    /// default `SearchCommand` (no flag) must not turn highlighting on.
    #[tokio::test]
    async fn search_without_highlight_flag_leaves_highlights_empty() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("schema.toml"), BIGRAM_SCHEMA).unwrap();

        let engine = context::open_index(dir.path()).await.unwrap();
        engine
            .put_document(
                "doc1",
                laurus::Document::builder()
                    .add_field("body", "吾輩は猫である")
                    .build(),
            )
            .await
            .unwrap();
        engine.commit().await.unwrap();
        drop(engine);

        let results = execute(&search_command("吾輩は猫"), dir.path())
            .await
            .unwrap()
            .results;
        assert!(!results.is_empty());
        assert!(results.iter().all(|r| r.highlights.is_empty()));
    }

    /// The corpus of `laurus/tests/late_interaction_rescore_test.rs`.
    const RESCORE_SCHEMA: &str = r#"
[fields.title.Text]
indexed = true
stored = true

[fields.vec.Flat]
dimension = 2

[fields.tokens.MultiVector]
dimension = 2
distance = "DotProduct"
"#;

    /// Issue #1351: `--rescore-*` rescores the top results, giving the
    /// Rust API's ranking for the shared corpus.
    #[tokio::test]
    async fn search_rescores_with_token_vectors() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("schema.toml"), RESCORE_SCHEMA).unwrap();
        let engine = context::open_index(dir.path()).await.unwrap();
        let corpus = [
            ("a", "rust", [1.0, 0.0], vec![vec![0.1, 0.0]]),
            (
                "b",
                "rust rust",
                [0.9, 0.1],
                vec![vec![0.5, 0.5], vec![0.0, 0.2]],
            ),
            ("c", "rust language", [0.5, 0.5], vec![vec![0.9, 0.2]]),
            (
                "d",
                "rust rust rust",
                [0.2, 0.8],
                vec![vec![0.3, 0.3], vec![0.6, 0.0]],
            ),
            (
                "e",
                "learning rust today",
                [0.0, 1.0],
                vec![vec![0.02, 0.03]],
            ),
        ];
        for (id, title, vec, tokens) in corpus {
            let doc = laurus::Document::builder()
                .add_text("title", title)
                .add_vector("vec", vec.to_vec())
                .add_vector_array("tokens", tokens)
                .build();
            engine.put_document(id, doc).await.unwrap();
        }
        engine.commit().await.unwrap();
        drop(engine);

        let results = execute(
            &SearchCommand {
                rescore_field: Some("tokens".to_string()),
                rescore_vectors: Some("[[1, 0], [0, 1]]".to_string()),
                ..search_command("title:rust")
            },
            dir.path(),
        )
        .await
        .unwrap()
        .results;
        let ids: Vec<&str> = results.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(ids, ["c", "b", "d", "a", "e"]);

        // Text needs a token-level embedder, which this field lacks.
        let err = execute(
            &SearchCommand {
                rescore_field: Some("tokens".to_string()),
                rescore_text: Some("rust".to_string()),
                ..search_command("title:rust")
            },
            dir.path(),
        )
        .await
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("no token-level embedder"),
            "{err:#}"
        );
    }

    #[test]
    fn rescore_flags_must_come_together() {
        use clap::Parser;

        let parse = |args: &[&str]| {
            SearchCommand::try_parse_from(["search", "title:rust"].iter().chain(args))
        };
        assert!(parse(&["--rescore-field", "tokens"]).is_err(), "no query");
        assert!(parse(&["--rescore-text", "q"]).is_err(), "no field");
        assert!(parse(&["--rescore-window", "5"]).is_err(), "no field");
        assert!(
            parse(&[
                "--rescore-field",
                "tokens",
                "--rescore-text",
                "q",
                "--rescore-vectors",
                "[[1]]"
            ])
            .is_err(),
            "two queries"
        );

        let cmd = parse(&[
            "--rescore-field",
            "tokens",
            "--rescore-vectors",
            "[[1, 0]]",
            "--rescore-window",
            "5",
        ])
        .unwrap();
        let rescore = rescore_options(&cmd).unwrap().unwrap();
        assert_eq!(rescore.window_size, 5);

        let cmd = parse(&["--rescore-field", "tokens", "--rescore-vectors", "[1, 0]"]).unwrap();
        assert!(rescore_options(&cmd).is_err(), "not an array of arrays");
    }

    /// Issue #1297: `--group-by _id` returns each chunked document once,
    /// with up to `--group-size - 1` more of its chunks as inner hits.
    #[tokio::test]
    async fn search_groups_chunks_by_id() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("schema.toml"),
            "[fields.title.Text]\nindexed = true\nstored = true\n",
        )
        .unwrap();
        let engine = context::open_index(dir.path()).await.unwrap();
        for (id, title) in [
            ("a", "rust rust rust"),
            ("a", "rust rust"),
            ("a", "rust notes"),
            ("b", "rust intro guide"),
        ] {
            let doc = laurus::Document::builder().add_text("title", title).build();
            engine.add_document(id, doc).await.unwrap();
        }
        engine.commit().await.unwrap();
        drop(engine);

        let mut groups: Vec<(String, usize)> = execute(
            &SearchCommand {
                group_by: Some("_id".to_string()),
                group_size: Some(2),
                ..search_command("title:rust")
            },
            dir.path(),
        )
        .await
        .unwrap()
        .results
        .into_iter()
        .map(|result| {
            assert_eq!(
                result.group_key,
                Some(laurus::DataValue::Text(result.id.clone()))
            );
            (result.id, result.inner_hits.len())
        })
        .collect();
        groups.sort();
        assert_eq!(groups, [("a".to_string(), 1), ("b".to_string(), 0)]);
    }

    /// Issue #2143: the `--sort-*` flags order the results by distance or by
    /// a field's value, `--distance` returns the distance without ordering
    /// them, and the engine checks both.
    #[tokio::test]
    async fn search_sorts_and_returns_the_distance() {
        use clap::Parser;

        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("schema.toml"),
            "[fields.title.Text]\n\n[fields.year.Integer]\n\n[fields.location.Geo]\n\n\
             [fields.position.Geo3d]\n",
        )
        .unwrap();
        let engine = context::open_index(dir.path()).await.unwrap();
        // On the meridian and on the x axis, 1 degree and 1 meter apart. By
        // score, the shortest title first: b, c, a. `d` has no point.
        for (id, title, year, at) in [
            ("a", "rust one two three", 2022, Some(-1.0)),
            ("b", "rust", 2020, Some(-3.0)),
            ("c", "rust one", 2021, Some(-2.0)),
            ("d", "rust one two", 2023, None),
        ] {
            let mut doc = laurus::Document::builder()
                .add_text("title", title)
                .add_field("year", year);
            if let Some(at) = at {
                doc = doc
                    .add_field("location", laurus::GeoPoint::new(at, 0.0))
                    .add_field("position", laurus::GeoEcefPoint::new(at, 0.0, 0.0));
            }
            engine.put_document(id, doc.build()).await.unwrap();
        }
        engine.commit().await.unwrap();
        drop(engine);

        let search = async |args: &[&str]| {
            let cmd = SearchCommand::try_parse_from(["search"].iter().chain(args)).unwrap();
            let results = execute(&cmd, dir.path()).await?.results;
            let (ids, distances): (Vec<String>, Vec<Option<f64>>) =
                results.into_iter().map(|r| (r.id, r.distance)).unzip();
            anyhow::Ok((ids.join(" "), distances))
        };
        let near = [
            "title:rust",
            "--sort-by",
            "position",
            "--sort-center",
            "-1,0,0",
        ];
        assert_eq!(
            search(&near).await.unwrap(),
            (
                "a c b d".to_string(),
                vec![Some(0.0), Some(1.0), Some(2.0), None]
            )
        );
        let far = [&near[..], &["--sort-order", "desc"]].concat();
        assert_eq!(
            search(&far).await.unwrap(),
            (
                "b c a d".to_string(),
                vec![Some(2.0), Some(1.0), Some(0.0), None]
            )
        );
        let (ids, distances) = search(&[
            "title:rust",
            "--sort-by",
            "location",
            "--sort-center",
            "-1, 0",
        ])
        .await
        .unwrap();
        assert_eq!(ids, "a c b d");
        let degree = distances[1].unwrap();
        assert!((degree - 111_194.9).abs() < 1.0, "{degree}");
        assert_eq!(
            search(&["title:rust", "--sort-by", "year"]).await.unwrap(),
            ("b c a d".to_string(), vec![None; 4])
        );
        // By score, with the distance of each.
        assert_eq!(
            search(&[
                "title:rust",
                "--distance",
                "position",
                "--distance-center",
                "-1,0,0"
            ])
            .await
            .unwrap(),
            (
                "b c d a".to_string(),
                vec![Some(2.0), Some(1.0), None, Some(0.0)]
            )
        );

        for (args, expected) in [
            (
                &["title:rust", "--sort-by", "yaer"][..],
                "sort_by: unknown field 'yaer'",
            ),
            (&["title:rust", "--sort-by", ""], "unknown field ''"),
            (
                &["title:rust", "--sort-by", "location"],
                "which have no order of their own; give a center",
            ),
            (
                &[
                    "title:rust",
                    "--sort-by",
                    "location",
                    "--sort-center",
                    "91,0",
                ],
                "the center's latitude must be between -90 and 90",
            ),
        ] {
            let error = format!("{:#}", search(args).await.unwrap_err());
            assert!(error.contains(expected), "{args:?}: {error}");
        }
    }

    /// Issue #2143: a center and an order need the flag they belong to, and
    /// what is not one is refused before the index is opened.
    #[test]
    fn sort_and_distance_flags_must_come_together() {
        use clap::Parser;

        let parse = |args: &[&str]| {
            SearchCommand::try_parse_from(["search", "title:rust"].iter().chain(args))
        };
        for args in [
            &["--sort-center", "1,2"][..],
            &["--sort-order", "desc"],
            &["--distance", "location"],
            &["--distance-center", "1,2"],
        ] {
            let error = parse(args).map(drop).unwrap_err();
            assert_eq!(
                error.kind(),
                clap::error::ErrorKind::MissingRequiredArgument,
                "{args:?}: {error}"
            );
        }
        for center in ["", "35.5", "35.5,", "35.5;139.5", "1,2,3,4", "a,b"] {
            for flags in [
                ["--sort-by", "location", "--sort-center"],
                ["--distance", "location", "--distance-center"],
            ] {
                let error = parse(&[&flags[..], &[center]].concat())
                    .map(drop)
                    .unwrap_err();
                assert!(
                    error
                        .to_string()
                        .contains("expected LAT,LON for a Geo field"),
                    "{center:?}: {error}"
                );
            }
        }
        let error = parse(&["--sort-by", "year", "--sort-order", "down"]).map(drop);
        let error = error.unwrap_err().to_string();
        assert!(error.contains("expected asc or desc"), "{error}");
        for (order, expected) in [("asc", SortOrder::Asc), ("DESC", SortOrder::Desc)] {
            let cmd = parse(&["--sort-by", "year", "--sort-order", order]).unwrap();
            assert_eq!(cmd.sort_order, Some(expected));
        }
    }
}
