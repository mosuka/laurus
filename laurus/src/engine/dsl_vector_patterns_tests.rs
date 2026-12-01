//! The DSL's vector clause patterns through the [`Engine`] (Issue #1823):
//! once the engine holds the patterns of its vector fields, a DSL search
//! compiles none of them (the removed `~` marker's pattern aside, which the
//! first input holding `:~` compiles), and a change of the vector fields
//! rebuilds them at the next search.
//!
//! The patterns are counted on the test's thread
//! ([`compiled_on_this_thread`]), so the tests run on tokio's
//! current-thread runtime, where the parse runs on that thread.

use std::any::Any;
use std::sync::Arc;

use async_trait::async_trait;

use crate::data::Document;
use crate::embedding::embedder::{EmbedInput, EmbedInputType, Embedder};
use crate::engine::Engine;
use crate::engine::query::test_hooks::compiled_on_this_thread;
use crate::engine::schema::{FieldOption, Schema};
use crate::engine::search::{SearchQuery, SearchRequestBuilder};
use crate::error::Result;
use crate::lexical::core::field::TextOption;
use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};
use crate::vector::core::field::FlatOption;
use crate::vector::core::vector::Vector;

/// An embedder that maps every text to the same 4-dimension unit vector.
#[derive(Debug)]
struct FixedEmbedder;

#[async_trait]
impl Embedder for FixedEmbedder {
    async fn embed(&self, _input: &EmbedInput<'_>) -> Result<Vector> {
        Ok(Vector::new(vec![1.0, 0.0, 0.0, 0.0]))
    }

    fn supported_input_types(&self) -> Vec<EmbedInputType> {
        vec![EmbedInputType::Text]
    }

    fn name(&self) -> &str {
        "fixed"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// An engine with `title` (Text) and `content` (Flat, 4 dimensions), the
/// embedder above, and one committed document.
async fn engine() -> Engine {
    let schema = Schema::builder()
        .add_text_field("title", TextOption::default())
        .add_flat_field("content", FlatOption::new(4))
        .build();
    let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
    let engine = Engine::builder(storage, schema)
        .embedder(Arc::new(FixedEmbedder))
        .build()
        .await
        .unwrap();
    engine
        .put_document(
            "a",
            Document::builder()
                .add_text("title", "hello")
                .add_vector("content", vec![1.0, 0.0, 0.0, 0.0])
                .build(),
        )
        .await
        .unwrap();
    engine.commit().await.unwrap();
    engine
}

/// Search `dsl` through the engine, which must succeed.
async fn search(engine: &Engine, dsl: &str) {
    let request = SearchRequestBuilder::new().query_dsl(dsl).build();
    engine
        .search(request)
        .await
        .unwrap_or_else(|e| panic!("{dsl}: {e}"));
}

/// What the engine's parser makes of `dsl`: the kind of query, or the
/// error's message.
async fn parsed(engine: &Engine, dsl: &str) -> std::result::Result<&'static str, String> {
    let parse = async { engine.unified_query_parser()?.parse(dsl).await };
    match parse.await {
        Ok(request) => Ok(match request.query {
            SearchQuery::Lexical(_) => "lexical",
            SearchQuery::Vector(_) => "vector",
            SearchQuery::Hybrid { .. } => "hybrid",
            _ => "other",
        }),
        Err(e) => Err(e.to_string()),
    }
}

/// Issue #1823: once a DSL search has built the patterns of the engine's
/// vector fields, later DSL searches compile none of them.
#[tokio::test]
async fn later_dsl_searches_compile_no_vector_clause_pattern() {
    let engine = engine().await;
    search(&engine, "title:hello").await;

    let mut compiled = Vec::new();
    for dsl in [
        "title:hello",
        "content:cats",
        "title:hello content:cats",
        "+content:cats title:hello",
    ] {
        let before = compiled_on_this_thread();
        search(&engine, dsl).await;
        compiled.push((dsl, compiled_on_this_thread() - before));
    }
    assert!(
        compiled.iter().all(|(_, count)| *count == 0),
        "the patterns each search compiled: {compiled:?}"
    );
}

/// Issue #1823: adding or deleting a vector field rebuilds the patterns
/// once, at the next search, and the DSL routes a clause by the vector
/// fields the schema has then. The added field sorts before `content`, so
/// the patterns' key, in name order, differs from the order of addition.
#[tokio::test]
async fn a_vector_field_change_rebuilds_the_patterns_at_the_next_search() {
    let engine = engine().await;
    assert_eq!(parsed(&engine, "content:cats").await, Ok("vector"));

    /// One parse: what it gave (the kind, or whether the field was unknown)
    /// and the patterns it compiled.
    async fn step(engine: &Engine, dsl: &str) -> (String, usize) {
        let before = compiled_on_this_thread();
        let outcome = match parsed(engine, dsl).await {
            Ok(kind) => kind.to_string(),
            Err(e) if e.contains("unknown field") => "unknown field".to_string(),
            Err(e) => e,
        };
        (outcome, compiled_on_this_thread() - before)
    }

    let mut steps = Vec::new();
    engine
        .add_field("caption", FieldOption::Flat(FlatOption::new(4)))
        .await
        .unwrap();
    steps.push(("added: caption:cats", step(&engine, "caption:cats").await));
    steps.push((
        "added: caption:cats again",
        step(&engine, "caption:cats").await,
    ));
    engine.delete_field("caption").await.unwrap();
    steps.push(("deleted: caption:cats", step(&engine, "caption:cats").await));
    steps.push((
        "deleted: caption:cats again",
        step(&engine, "caption:cats").await,
    ));
    steps.push(("deleted: content:cats", step(&engine, "content:cats").await));

    let expected = [
        ("added: caption:cats", ("vector".to_string(), 3)),
        ("added: caption:cats again", ("vector".to_string(), 0)),
        ("deleted: caption:cats", ("unknown field".to_string(), 3)),
        (
            "deleted: caption:cats again",
            ("unknown field".to_string(), 0),
        ),
        ("deleted: content:cats", ("vector".to_string(), 0)),
    ];
    assert_eq!(
        steps, expected,
        "(what each parse gave, the patterns it compiled)"
    );
}

/// Issue #1823: with the patterns the engine holds, a vector clause under
/// `-` or `NOT`, with `~`, with a range or with the removed `~` marker is
/// rejected as before, at the first parse and at a later one.
#[tokio::test]
async fn the_engine_rejects_vector_clause_syntax_as_before() {
    let engine = engine().await;

    let mut wrong = Vec::new();
    for round in 0..2 {
        for (dsl, expected) in [
            ("-content:cats", "cannot be excluded"),
            ("title:hello NOT content:cats", "cannot be excluded"),
            ("content:cats~2", "Proximity/fuzzy modifier"),
            ("content:[a TO b]", "Range query on vector field"),
            ("content:~cats", "'~' marker"),
        ] {
            match parsed(&engine, dsl).await {
                Ok(kind) => wrong.push(format!("round {round}: {dsl}: parsed as {kind}")),
                Err(e) if !e.contains(expected) => {
                    wrong.push(format!("round {round}: {dsl}: {e}"));
                }
                Err(_) => {}
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Issue #1823: after a vector field is added, its clauses are split and
/// rejected like any vector field's, and after it is deleted, they are
/// lexical clauses on a field the schema no longer has.
#[tokio::test]
async fn vector_clause_syntax_follows_a_vector_field_change() {
    let engine = engine().await;

    /// What the engine's parser makes of each of `dsls`, named briefly.
    async fn outcomes(engine: &Engine, dsls: &[&'static str]) -> Vec<(&'static str, String)> {
        let mut outcomes = Vec::new();
        for dsl in dsls {
            let outcome = match parsed(engine, dsl).await {
                Ok(kind) => kind.to_string(),
                Err(e) => [
                    ("cannot be excluded", "excluded"),
                    ("Proximity/fuzzy modifier", "proximity or fuzzy"),
                    ("Range query on vector field", "vector range"),
                    ("'~' marker", "removed marker"),
                    ("unknown field", "unknown field"),
                ]
                .iter()
                .find(|(message, _)| e.contains(message))
                .map_or(e.clone(), |(_, name)| name.to_string()),
            };
            outcomes.push((*dsl, outcome));
        }
        outcomes
    }

    let dsls = [
        "-caption:cats",
        "caption:cats~2",
        "caption:[a TO b]",
        "title:hello caption:cats",
    ];
    engine
        .add_field("caption", FieldOption::Flat(FlatOption::new(4)))
        .await
        .unwrap();
    let mut added = outcomes(&engine, &dsls).await;
    added.extend(outcomes(&engine, &["caption:~cats"]).await);
    assert_eq!(
        added,
        [
            ("-caption:cats", "excluded".to_string()),
            ("caption:cats~2", "proximity or fuzzy".to_string()),
            ("caption:[a TO b]", "vector range".to_string()),
            ("title:hello caption:cats", "hybrid".to_string()),
            ("caption:~cats", "removed marker".to_string()),
        ],
        "with `caption` a vector field"
    );

    engine.delete_field("caption").await.unwrap();
    let unknown = |dsl| (dsl, "unknown field".to_string());
    assert_eq!(
        outcomes(&engine, &dsls).await,
        dsls.map(unknown),
        "with `caption` deleted"
    );
}
