//! The limits on one search or suggest request (Issue #1965), through
//! [`Engine::search`] and [`Engine::suggest`]: the clauses of a query, its
//! filter and its vector clauses, how deep they nest, a query string's
//! groups, a fuzzy term's edits, the tokens of a suggest text, and the
//! collations a spell correction tries. Each is
//! refused at the limit's next step with an error naming it, and passes at
//! the limit, by default and with limits raised through
//! [`EngineBuilder::query_limits`].

use std::any::Any;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;

use super::limits::QueryLimits;
use super::schema::{FieldOption, Schema};
use super::search::{SearchRequest, SearchRequestBuilder, VectorSearchQuery};
use super::spell_correction::SpellCorrection;
use super::suggest::SuggestRequest;
use super::{Engine, EngineBuilder};
use crate::data::{DataValue, Document};
use crate::embedding::embedder::{EmbedInput, EmbedInputType, Embedder};
use crate::error::LaurusError;
use crate::lexical::core::field::TextOption;
use crate::lexical::query::Query;
use crate::lexical::query::boolean::BooleanQuery;
use crate::lexical::query::fuzzy::FuzzyQuery;
use crate::lexical::query::term::TermQuery;
use crate::lexical::search::searcher::LexicalSearchQuery;
use crate::storage::Storage;
use crate::storage::memory::MemoryStorage;
use crate::vector::core::field::FlatOption;
use crate::vector::core::vector::Vector;
use crate::vector::store::request::QueryVector;

/// An engine over `title` and `body`, whose default fields are `defaults`,
/// with one document committed, built with `limits`.
async fn engine_with(defaults: &[&str], limits: Option<QueryLimits>) -> Engine {
    let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
    let mut schema = Schema::builder()
        .add_field("title", FieldOption::Text(TextOption::default()))
        .add_field("body", FieldOption::Text(TextOption::default()));
    for field in defaults {
        schema = schema.add_default_field(*field);
    }
    let mut builder: EngineBuilder = Engine::builder(storage, schema.build());
    if let Some(limits) = limits {
        builder = builder.query_limits(limits);
    }
    let engine = builder.build().await.unwrap();
    let document = Document::builder()
        .add_field("title", DataValue::Text("w0 w1 abc".to_string()))
        .add_field("body", DataValue::Text("w2 w3".to_string()))
        .build();
    engine.put_document("doc1", document).await.unwrap();
    engine.commit().await.unwrap();
    engine
}

async fn engine() -> Engine {
    engine_with(&["title"], None).await
}

/// `n` bare words, `w0 w1 ...`.
fn words(n: usize) -> String {
    (0..n)
        .map(|i| format!("w{i}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn dsl(query: &str) -> SearchRequest {
    SearchRequestBuilder::new()
        .lexical_query(LexicalSearchQuery::from(query))
        .limit(10)
        .build()
}

fn object(query: Box<dyn Query>) -> SearchRequest {
    SearchRequestBuilder::new()
        .lexical_query(LexicalSearchQuery::Obj(query))
        .limit(10)
        .build()
}

/// A Boolean query of `n` term clauses on `title`.
fn flat(n: usize) -> Box<dyn Query> {
    let mut query = BooleanQuery::new();
    for i in 0..n {
        query.add_should(Box::new(TermQuery::new("title", format!("w{i}"))));
    }
    Box::new(query)
}

/// `levels` Boolean queries, each the only clause of the one around it,
/// over one term: `levels` deep.
fn nested(levels: usize) -> Box<dyn Query> {
    let mut query: Box<dyn Query> = Box::new(TermQuery::new("title", "w0"));
    for _ in 0..levels {
        let mut outer = BooleanQuery::new();
        outer.add_must(query);
        query = Box::new(outer);
    }
    query
}

/// The error a search or a suggest gets, which must be an
/// `InvalidArgument` naming `limit`.
fn refused<T: std::fmt::Debug>(result: crate::error::Result<T>, limit: &str) -> String {
    let error = result.expect_err("the request must be refused");
    assert!(
        matches!(error, LaurusError::InvalidArgument(_)),
        "not an InvalidArgument: {error:?}"
    );
    let message = error.to_string();
    assert!(message.contains(limit), "{message}");
    message
}

#[tokio::test]
async fn a_query_of_more_than_max_clause_count_clauses_is_refused() {
    let engine = engine().await;
    let hits = engine.search(dsl(&words(1024))).await.unwrap().results;
    assert_eq!(hits.len(), 1, "1024 clauses must be searched");
    let message = refused(
        engine.search(dsl(&words(1025))).await,
        "max_clause_count (1024)",
    );
    assert!(message.contains("1025 clauses"), "{message}");
}

/// The filter's clauses count with the query's.
#[tokio::test]
async fn the_filters_clauses_count_with_the_querys() {
    let engine = engine().await;
    let request = |filter: usize| {
        SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::Obj(flat(1000)))
            .filter_query(flat(filter))
            .limit(10)
            .build()
    };
    engine.search(request(24)).await.unwrap();
    refused(engine.search(request(25)).await, "max_clause_count");
}

/// A bare word expanded over two default fields is two clauses.
#[tokio::test]
async fn a_word_over_two_default_fields_counts_twice() {
    let engine = engine_with(&["title", "body"], None).await;
    engine.search(dsl(&words(512))).await.unwrap();
    let message = refused(engine.search(dsl(&words(513))).await, "max_clause_count");
    assert!(message.contains("1026 clauses"), "{message}");
}

#[tokio::test]
async fn a_query_nested_deeper_than_max_nested_depth_is_refused() {
    let engine = engine().await;
    let hits = engine.search(object(nested(30))).await.unwrap().results;
    assert_eq!(hits.len(), 1, "a query 30 deep must be searched");
    refused(
        engine.search(object(nested(31))).await,
        "max_nested_depth (30)",
    );
}

/// A filter nested too deep is refused as the query is.
#[tokio::test]
async fn a_filter_nested_deeper_than_max_nested_depth_is_refused() {
    let engine = engine().await;
    let request = |levels: usize| {
        SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from("w0"))
            .filter_query(nested(levels))
            .limit(10)
            .build()
    };
    engine.search(request(30)).await.unwrap();
    refused(engine.search(request(31)).await, "max_nested_depth");
}

/// A query string nested far past the limit is refused before it is
/// parsed: the parser would recurse once per group and overflow the stack.
/// Both the unified DSL and a lexical query string are checked, and so is a
/// string whose groups each hold a phrase with a `)`, which closes no group.
#[tokio::test]
async fn a_deeply_nested_query_string_is_refused_before_parsing() {
    let engine = engine().await;
    let deep = format!("{}w0{}", "(".repeat(100_000), ")".repeat(100_000));
    let phrased = format!("{}w0", "(\")\" ".repeat(100_000));
    for query in [&deep, &phrased] {
        refused(engine.search(dsl(query)).await, "max_nested_depth");
        let unified = SearchRequestBuilder::new()
            .query_dsl(query.clone())
            .limit(10)
            .build();
        refused(engine.search(unified).await, "max_nested_depth");
    }
    // Within the limit, groups parse and search.
    let groups = format!("{}w0{}", "(".repeat(10), ")".repeat(10));
    assert_eq!(engine.search(dsl(&groups)).await.unwrap().results.len(), 1);
}

/// More than 2 edits is refused, in the DSL and through the API.
#[tokio::test]
async fn a_fuzzy_term_of_more_than_two_edits_is_refused() {
    let engine = engine().await;
    let hits = engine.search(dsl("title:abd~2")).await.unwrap().results;
    assert_eq!(hits.len(), 1, "2 edits must be searched");
    refused(engine.search(dsl("title:abd~3")).await, "max_edits");
    let fuzzy = FuzzyQuery::new("title", "abd").max_edits(3);
    refused(engine.search(object(Box::new(fuzzy))).await, "max_edits");
}

#[tokio::test]
async fn a_suggest_text_of_more_than_max_suggest_tokens_tokens_is_refused() {
    let engine = engine().await;
    engine
        .suggest(SuggestRequest::new("title", words(1000)))
        .unwrap();
    let message = refused(
        engine.suggest(SuggestRequest::new("title", words(1001))),
        "max_suggest_tokens (1000)",
    );
    assert!(message.contains("1001 tokens"), "{message}");
}

/// Issue #2004: a phrase suggestion's text is held to the same limit, over
/// its words.
#[tokio::test]
async fn a_phrase_text_of_more_than_max_suggest_tokens_words_is_refused() {
    let engine = engine().await;
    let request = |n| super::phrase_suggest::PhraseSuggestRequest::new("title", words(n));
    engine.suggest_phrase(request(1000)).unwrap();
    let message = refused(
        engine.suggest_phrase(request(1001)),
        "max_suggest_tokens (1000)",
    );
    assert!(message.contains("1001 tokens"), "{message}");
}

/// Issue #1960: a search's spell correction checks each word of its query
/// as a suggest checks each token, under the same limit.
#[tokio::test]
async fn a_corrected_query_of_more_than_max_suggest_tokens_words_is_refused() {
    let engine = engine().await;
    let corrected = |n: usize| {
        let mut request = dsl(&words(n));
        request.spell_correction = Some(SpellCorrection::new());
        request
    };
    let response = engine.search(corrected(1000)).await.unwrap();
    let suggestions = response.spell_correction.unwrap().suggestions;
    assert_eq!(suggestions.len(), 1000);
    let message = refused(
        engine.search(corrected(1001)).await,
        "max_suggest_tokens (1000)",
    );
    assert!(message.contains("1001 tokens"), "{message}");
}

/// A search whose spell correction asks for `tries` collation tries.
fn with_tries(query: &str, tries: usize) -> SearchRequest {
    let mut request = dsl(query);
    request.spell_correction = Some(SpellCorrection::new().max_collation_tries(tries));
    request
}

/// Issue #1991: a spell correction may ask for as many collation tries as
/// the engine allows, and is refused past it before the search runs, even
/// one that finds enough documents not to be corrected.
#[tokio::test]
async fn a_spell_correction_of_more_than_max_collation_tries_tries_is_refused() {
    let engine = engine().await;
    engine.search(with_tries("w0", 100)).await.unwrap();
    for query in ["w0", "zzz"] {
        let message = refused(
            engine.search(with_tries(query, 101)).await,
            "the engine's max_collation_tries (100)",
        );
        assert!(message.contains("max_collation_tries is 101"), "{message}");
    }
}

/// Raised limits let through what the defaults refuse.
#[tokio::test]
async fn raised_limits_let_through_what_the_defaults_refuse() {
    let limits = QueryLimits {
        max_clause_count: NonZeroUsize::new(2000).unwrap(),
        max_nested_depth: NonZeroUsize::new(40).unwrap(),
        max_suggest_tokens: NonZeroUsize::new(2000).unwrap(),
        max_collation_tries: NonZeroUsize::new(200).unwrap(),
    };
    let engine = engine_with(&["title"], Some(limits)).await;
    engine.search(dsl(&words(1025))).await.unwrap();
    engine.search(object(nested(31))).await.unwrap();
    let groups = format!("{}w0{}", "(".repeat(40), ")".repeat(40));
    engine.search(dsl(&groups)).await.unwrap();
    engine
        .suggest(SuggestRequest::new("title", words(1001)))
        .unwrap();
    engine.search(with_tries("w0", 200)).await.unwrap();
}

/// An embedder that maps every text to the same 4-dimension unit vector,
/// and counts the texts it embedded.
#[derive(Debug)]
struct CountingEmbedder(Arc<AtomicUsize>);

#[async_trait]
impl Embedder for CountingEmbedder {
    async fn embed(&self, _input: &EmbedInput<'_>) -> crate::error::Result<Vector> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(Vector::new(vec![1.0, 0.0, 0.0, 0.0]))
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

/// An engine with `title` (Text) and `content` (Flat, 4 dimensions), an
/// embedder that counts into `embedded`, and one committed document, built
/// with at most 3 clauses.
async fn vector_engine(embedded: Arc<AtomicUsize>) -> Engine {
    let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
    let schema = Schema::builder()
        .add_text_field("title", TextOption::default())
        .add_flat_field("content", FlatOption::new(4))
        .build();
    let engine = Engine::builder(storage, schema)
        .embedder(Arc::new(CountingEmbedder(embedded)))
        .query_limits(QueryLimits {
            max_clause_count: NonZeroUsize::new(3).unwrap(),
            ..QueryLimits::default()
        })
        .build()
        .await
        .unwrap();
    let document = Document::builder()
        .add_text("title", "hello")
        .add_vector("content", vec![1.0, 0.0, 0.0, 0.0])
        .build();
    engine.put_document("a", document).await.unwrap();
    engine.commit().await.unwrap();
    engine
}

fn unified(query: &str) -> SearchRequest {
    SearchRequestBuilder::new()
        .query_dsl(query)
        .limit(10)
        .build()
}

/// The vector clauses of a DSL count with its lexical ones, before any of
/// them is embedded (Issue #1965's review): a query past the limit is
/// refused without a call to the embedder.
#[tokio::test]
async fn vector_clauses_count_before_they_are_embedded() {
    let embedded = Arc::new(AtomicUsize::new(0));
    let engine = vector_engine(Arc::clone(&embedded)).await;

    engine
        .search(unified("title:hello content:\"a\" content:\"b\""))
        .await
        .unwrap();
    assert_eq!(
        embedded.swap(0, Ordering::SeqCst),
        2,
        "3 clauses are searched"
    );

    let message = refused(
        engine
            .search(unified(
                "title:hello content:\"a\" content:\"b\" content:\"c\"",
            ))
            .await,
        "max_clause_count (3)",
    );
    assert!(message.contains("4 clauses"), "{message}");
    refused(
        engine
            .search(unified("title:a title:b title:c title:d content:\"x\""))
            .await,
        "max_clause_count (3)",
    );
    assert_eq!(
        embedded.load(Ordering::SeqCst),
        0,
        "a refused query embedded its vector clauses"
    );
}

/// Query vectors given with the request count with the lexical clauses.
#[tokio::test]
async fn query_vectors_of_the_request_count_as_clauses() {
    let engine = vector_engine(Arc::new(AtomicUsize::new(0))).await;
    let request = |vectors: usize| {
        let vectors = (0..vectors)
            .map(|_| QueryVector {
                vector: Vector::new(vec![1.0, 0.0, 0.0, 0.0]),
                weight: 1.0,
                fields: Some(vec!["content".to_string()]),
            })
            .collect();
        SearchRequestBuilder::new()
            .lexical_query(LexicalSearchQuery::from("title:hello"))
            .vector_query(VectorSearchQuery::Vectors(vectors))
            .limit(10)
            .build()
    };
    engine.search(request(2)).await.unwrap();
    refused(engine.search(request(3)).await, "max_clause_count (3)");
}
