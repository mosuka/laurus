//! Issue #580: a DSL clause followed by `^=score` scores each of its matches
//! `score`, whatever its relevance, as Solr's `^=`, through a
//! `ConstantScoreQuery`. `+clause^=0` is a required clause that adds
//! nothing to the score: a filter. The tests run every query through both
//! DSL routes, the unified DSL (`query_dsl`) and the lexical DSL
//! (`LexicalSearchQuery::Dsl`), except the vector clause's, which only the
//! unified DSL reads.

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;

use laurus::lexical::Query;
use laurus::lexical::query::boolean::BooleanQueryBuilder;
use laurus::lexical::query::term::TermQuery;
use laurus::storage::memory::MemoryStorage;
use laurus::vector::{FlatOption, Vector};
use laurus::{DataValue, Document, EmbedInput, EmbedInputType, Embedder, Engine, FieldOption};
use laurus::{
    LaurusError, LexicalSearchQuery, Result, Schema, SearchRequestBuilder, SearchResult, TextOption,
};

/// Embeds any text as `[1, 0]`, and counts its calls.
#[derive(Debug)]
struct CountingEmbedder {
    calls: Arc<AtomicUsize>,
}

#[async_trait]
impl Embedder for CountingEmbedder {
    async fn embed(&self, input: &EmbedInput<'_>) -> Result<Vector> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        match input {
            EmbedInput::Text(_) => Ok(Vector::new(vec![1.0, 0.0])),
            _ => Err(LaurusError::invalid_argument(
                "CountingEmbedder only embeds text",
            )),
        }
    }
    fn supported_input_types(&self) -> Vec<EmbedInputType> {
        vec![EmbedInputType::Text]
    }
    fn name(&self) -> &str {
        "counting"
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// The documents: id, `title`, `body` and `category`.
const DOCS: [(&str, &str, &str, &str); 5] = [
    (
        "rust",
        "Rust programming",
        "fast and safe systems code",
        "lang",
    ),
    ("belt", "Rust belt", "steel towns", "place"),
    ("go", "Go programming", "fast compiles", "lang"),
    ("haskell", "Haskell", "lazy evaluation", "lang"),
    ("python", "Python", "fast to write, slow to run", "script"),
];

/// An engine over the text fields `title`, `body` and `category` and a
/// 2-dimensional Flat field `vec`, and the count of its embedder's calls.
async fn engine() -> (Engine, Arc<AtomicUsize>) {
    let schema = Schema::builder()
        .add_text_field("title", TextOption::default())
        .add_text_field("body", TextOption::default())
        .add_text_field("category", TextOption::default())
        .add_field("vec", FieldOption::Flat(FlatOption::default().dimension(2)))
        .build();
    let calls = Arc::new(AtomicUsize::new(0));
    let embedder = CountingEmbedder {
        calls: calls.clone(),
    };
    let engine = Engine::builder(Arc::new(MemoryStorage::new(Default::default())), schema)
        .embedder(Arc::new(embedder))
        .build()
        .await
        .unwrap();
    for (id, title, body, category) in DOCS {
        engine
            .put_document(
                id,
                Document::builder()
                    .add_text("title", title)
                    .add_text("body", body)
                    .add_text("category", category)
                    .add_field("vec", DataValue::Vector(vec![0.0, 1.0]))
                    .build(),
            )
            .await
            .unwrap();
    }
    engine.commit().await.unwrap();
    (engine, calls)
}

/// The two DSL routes.
#[derive(Debug, Clone, Copy)]
enum Route {
    /// The unified DSL, `SearchRequestBuilder::query_dsl`.
    Unified,
    /// The lexical DSL, `LexicalSearchQuery::Dsl`.
    Lexical,
}

const ROUTES: [Route; 2] = [Route::Unified, Route::Lexical];

/// A request for `dsl` through `route`.
fn request(route: Route, dsl: &str) -> SearchRequestBuilder {
    let request = match route {
        Route::Unified => SearchRequestBuilder::new().query_dsl(dsl),
        Route::Lexical => SearchRequestBuilder::new().lexical_query(LexicalSearchQuery::from(dsl)),
    };
    request.limit(100)
}

/// The hits of `request`.
async fn hits(engine: &Engine, request: SearchRequestBuilder) -> Result<Vec<SearchResult>> {
    Ok(engine.search(request.build()).await?.results)
}

/// The score of each hit of `request`, by id.
async fn scores(engine: &Engine, request: SearchRequestBuilder) -> Result<BTreeMap<String, f32>> {
    let hits = hits(engine, request).await?;
    let scores: BTreeMap<String, f32> = hits.iter().map(|h| (h.id.clone(), h.score)).collect();
    assert_eq!(scores.len(), hits.len(), "a document is returned twice");
    Ok(scores)
}

/// Whether `a` and `b` are equal up to a relative `1e-5`.
fn close(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-5 * a.abs().max(b.abs()).max(1.0)
}

/// Every match of a constant-scored clause scores the constant, and only
/// its matches are found: of a term, a phrase, a fuzzy and a wildcard term,
/// and a group.
#[tokio::test(flavor = "multi_thread")]
async fn every_match_scores_the_constant() {
    let (engine, _) = engine().await;
    let mut wrong = Vec::new();
    for route in ROUTES {
        for (dsl, ids, constant) in [
            ("title:rust^=2", &["belt", "rust"][..], 2.0_f32),
            ("title:rust^=0.5", &["belt", "rust"], 0.5),
            ("title:rust^=0", &["belt", "rust"], 0.0),
            ("title:\"rust programming\"^=3", &["rust"], 3.0),
            ("title:rist~1^=1.5", &["belt", "rust"], 1.5),
            ("title:prog*^=4", &["go", "rust"], 4.0),
            ("(title:go OR body:lazy)^=2", &["go", "haskell"], 2.0),
        ] {
            let got = scores(&engine, request(route, dsl)).await.unwrap();
            let expected: BTreeMap<String, f32> =
                ids.iter().map(|id| (id.to_string(), constant)).collect();
            if got != expected {
                wrong.push(format!("{route:?}, {dsl}: {got:?}, expected {expected:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A constant-scored `Should` clause adds its constant to the score of the
/// other clauses.
#[tokio::test(flavor = "multi_thread")]
async fn a_should_clause_adds_its_constant() {
    let (engine, _) = engine().await;
    let mut wrong = Vec::new();
    for route in ROUTES {
        let fast = scores(&engine, request(route, "body:fast")).await.unwrap();
        assert_eq!(fast.len(), 3, "precondition: {fast:?}");
        let got = scores(&engine, request(route, "body:fast title:rust^=2"))
            .await
            .unwrap();
        let mut expected = fast.clone();
        for id in ["rust", "belt"] {
            *expected.entry(id.to_string()).or_default() += 2.0;
        }
        let agree = got.len() == expected.len()
            && got
                .iter()
                .all(|(id, score)| expected.get(id).is_some_and(|e| close(*score, *e)));
        if !agree {
            wrong.push(format!("{route:?}: {got:?}, expected {expected:?}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// `+clause^=0` finds what a `Filter` clause finds, with the same scores: the
/// matches of the clause, scored by the other clauses alone, or 0.
#[tokio::test(flavor = "multi_thread")]
async fn a_required_constant_of_zero_is_a_filter() {
    let (engine, _) = engine().await;
    let filter: Box<dyn Query> = Box::new(
        BooleanQueryBuilder::new()
            .filter(Box::new(TermQuery::new("category", "lang")))
            .should(Box::new(TermQuery::new("body", "fast")))
            .build(),
    );
    let expected = scores(
        &engine,
        SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::Obj(filter))
            .limit(100),
    )
    .await
    .unwrap();
    let ids: Vec<&str> = expected.keys().map(String::as_str).collect();
    assert_eq!(ids, ["go", "haskell", "rust"], "precondition");
    assert_eq!(expected["haskell"], 0.0, "precondition");
    assert!(expected["rust"] > 0.0, "precondition");

    let mut wrong = Vec::new();
    for route in ROUTES {
        let dsl = "+category:lang^=0 body:fast";
        let got = scores(&engine, request(route, dsl)).await.unwrap();
        let agree = got.len() == expected.len()
            && got
                .iter()
                .all(|(id, score)| expected.get(id).is_some_and(|e| close(*score, *e)));
        if !agree {
            wrong.push(format!("{route:?}, {dsl}: {got:?}, expected {expected:?}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A group's `^` multiplies the constant inside it; a boost inside a
/// constant-scored group has no effect on the score.
#[tokio::test(flavor = "multi_thread")]
async fn a_group_s_boost_multiplies_the_constant() {
    let (engine, _) = engine().await;
    let mut wrong = Vec::new();
    for route in ROUTES {
        for (dsl, constant) in [
            ("(title:rust^=2)^3", 6.0_f32),
            ("(title:rust^2)^=3", 3.0),
            ("((title:rust^=2)^3)^=4", 4.0),
            ("((title:rust^=2)^3)^0.5", 3.0),
        ] {
            let got = scores(&engine, request(route, dsl)).await.unwrap();
            let all = got.len() == 2 && got.values().all(|score| close(*score, constant));
            if !all {
                wrong.push(format!("{route:?}, {dsl}: {got:?}, expected {constant}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A field boost reaches the clause's query, but leaves the constant as it
/// is.
#[tokio::test(flavor = "multi_thread")]
async fn field_boosts_leave_the_constant_as_it_is() {
    let (engine, _) = engine().await;
    let mut wrong = Vec::new();
    for route in ROUTES {
        let base = scores(&engine, request(route, "title:rust")).await.unwrap();
        let boosted = scores(
            &engine,
            request(route, "title:rust").add_field_boost("title", 5.0),
        )
        .await
        .unwrap();
        assert!(
            close(boosted["rust"], 5.0 * base["rust"]),
            "{route:?}, precondition: the field boost applies: {base:?}, {boosted:?}"
        );
        let got = scores(
            &engine,
            request(route, "title:rust^=2").add_field_boost("title", 5.0),
        )
        .await
        .unwrap();
        if got.len() != 2 || got.values().any(|score| *score != 2.0) {
            wrong.push(format!("{route:?}: {got:?}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Highlighting marks the terms of the clause's query.
#[tokio::test(flavor = "multi_thread")]
async fn highlighting_marks_the_terms_of_the_clause() {
    let (engine, _) = engine().await;
    for route in ROUTES {
        let hits = hits(
            &engine,
            request(route, "title:rust^=2").highlight(vec!["title".to_string()]),
        )
        .await
        .unwrap();
        let hit = hits
            .iter()
            .find(|hit| hit.id == "rust")
            .unwrap_or_else(|| panic!("{route:?}: {hits:?}"));
        let title = &hit.highlights["title"];
        assert!(
            title[0].contains("<mark>Rust</mark>"),
            "{route:?}: {title:?}"
        );
    }
}

/// A vector clause takes no constant score: the unified DSL rejects it with
/// `InvalidArgument` naming the clause, before anything is embedded. A
/// vector clause's `^` weight and a `^=` inside a quoted lexical phrase
/// still work.
#[tokio::test(flavor = "multi_thread")]
async fn a_vector_clause_rejects_a_constant_score() {
    let (engine, calls) = engine().await;
    let mut wrong = Vec::new();
    for dsl in [
        "vec:x^=2",
        "vec:\"some text\"^=2",
        "title:rust vec:x^=2",
        "+vec:x^=2 title:rust",
        "vec:x^0.5^=2",
    ] {
        let result = hits(&engine, request(Route::Unified, dsl)).await;
        let named = matches!(
            &result,
            Err(LaurusError::InvalidArgument(m)) if m.contains("'vec:") && m.contains("'^='")
        );
        if !named {
            wrong.push(format!("{dsl}: {result:?}"));
        }
    }
    assert_eq!(calls.load(Ordering::SeqCst), 0, "nothing is embedded");
    for dsl in ["vec:x^0.5 title:rust", "title:\"vec:x^=2\" title:rust"] {
        if let Err(e) = hits(&engine, request(Route::Unified, dsl)).await {
            wrong.push(format!("{dsl}: {e}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A constant too large for an `f32`, or a group's boost that makes it so,
/// is rejected, as such a boost is (Issue #1550).
#[tokio::test(flavor = "multi_thread")]
async fn a_constant_too_large_for_an_f32_is_rejected() {
    let (engine, _) = engine().await;
    // 1e41, and 1e20 each, 1e40 together; an `f32` holds up to about 3.4e38.
    let huge = format!("1{}", "0".repeat(41));
    let big = format!("1{}", "0".repeat(20));
    let mut wrong = Vec::new();
    for route in ROUTES {
        for dsl in [
            format!("title:rust^={huge}"),
            format!("(title:rust^={big})^{big}"),
        ] {
            let result = hits(&engine, request(route, &dsl)).await;
            let rejected = matches!(
                &result,
                Err(LaurusError::InvalidArgument(m)) if m.contains("boost")
            );
            if !rejected {
                wrong.push(format!("{route:?}, {dsl}: {result:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
