//! The budgets of the query caches (Issue #2105), from
//! [`EngineBuilder::query_cache_limits`](super::EngineBuilder::query_cache_limits)
//! to the readers that searches use.

use std::sync::Arc;

use super::Engine;
use super::cache_limits::QueryCacheLimits;
use super::schema::{FieldOption, Schema};
use super::search::{SearchRequest, SearchRequestBuilder};
use crate::data::Document;
use crate::lexical::core::field::TextOption;
use crate::lexical::index::inverted::posting_cache::PostingCacheStats;
use crate::lexical::index::inverted::query_cache::QueryFilterCacheStats;
use crate::lexical::index::inverted::reader::{CacheStats, InvertedIndexReader};
use crate::lexical::query::term::TermQuery;
use crate::lexical::search::searcher::LexicalSearchQuery;
use crate::storage::Storage;
use crate::storage::memory::MemoryStorage;

/// The documents of each commit.
const DOCS: usize = 40;

fn text() -> FieldOption {
    FieldOption::Text(TextOption::default())
}

/// An engine over the text field `body`, without documents.
async fn engine_with(limits: Option<QueryCacheLimits>) -> Engine {
    let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
    let schema = Schema::builder().add_field("body", text()).build();
    let mut builder = Engine::builder(storage, schema);
    if let Some(limits) = limits {
        builder = builder.query_cache_limits(limits);
    }
    builder.build().await.unwrap()
}

/// Commit [`DOCS`] documents, `w0 common`, `w1 common` and so on, whose ids
/// start with `batch`.
async fn commit(engine: &Engine, batch: &str) {
    for i in 0..DOCS {
        let doc = Document::builder()
            .add_text("body", format!("w{i} common"))
            .build();
        engine
            .put_document(&format!("{batch}{i}"), doc)
            .await
            .unwrap();
    }
    engine.commit().await.unwrap();
}

/// `common`, among the documents with `w<i>`.
fn filtered(i: usize) -> SearchRequest {
    SearchRequestBuilder::new()
        .lexical_query(LexicalSearchQuery::Obj(Box::new(TermQuery::new(
            "body", "common",
        ))))
        .filter_query(Box::new(TermQuery::new("body", format!("w{i}"))))
        .limit(10)
        .build()
}

/// Search with each of [`DOCS`] filters, twice in a row, and return the ids
/// and scores found.
async fn search(engine: &Engine) -> Vec<(String, f32)> {
    let mut found = Vec::new();
    for i in 0..DOCS {
        for _ in 0..2 {
            let results = engine.search(filtered(i)).await.unwrap().results;
            assert!(!results.is_empty(), "w{i}");
            found.extend(results.into_iter().map(|hit| (hit.id, hit.score)));
        }
    }
    found
}

/// What the caches of the reader that searches use hold, and may hold.
#[derive(Debug)]
struct Caches {
    terms: CacheStats,
    postings: Vec<PostingCacheStats>,
    filters: QueryFilterCacheStats,
}

impl Caches {
    fn of(engine: &Engine) -> Self {
        engine
            .lexical
            .with_index_reader(|reader| {
                let reader: &InvertedIndexReader = reader.as_any().downcast_ref().unwrap();
                Ok(Caches {
                    terms: reader.cache_stats(),
                    postings: reader
                        .segment_readers()
                        .iter()
                        .map(|segment| segment.read().unwrap().posting_cache_stats())
                        .collect(),
                    filters: reader.query_cache_stats(),
                })
            })
            .unwrap()
            .expect("an index reader")
    }

    fn posting_usage(&self) -> usize {
        self.postings.iter().map(|stats| stats.memory_usage).sum()
    }

    fn posting_limit(&self) -> usize {
        self.postings.iter().map(|stats| stats.memory_limit).sum()
    }
}

/// The budgets reach the first reader, and those after a commit and after a
/// field is added and deleted: neither builds the store anew, but each
/// changes what the index works with.
#[tokio::test]
async fn the_budgets_reach_every_reader() {
    let limits = QueryCacheLimits {
        max_cache_memory: 40_000,
        max_filter_cache_memory: 3_000,
    };
    let engine = engine_with(Some(limits)).await;
    assert_eq!(engine.query_cache_limits(), limits);

    for (step, segments) in [("first", 1), ("second", 2), ("added", 3), ("deleted", 4)] {
        match step {
            "added" => drop(engine.add_field("title", text()).await.unwrap()),
            "deleted" => drop(engine.delete_field("title").await.unwrap()),
            _ => {}
        }
        commit(&engine, step).await;
        search(&engine).await;

        let caches = Caches::of(&engine);
        let at = format!("{step}: {caches:?}");
        assert_eq!(caches.postings.len(), segments, "{at}");
        assert_eq!(caches.terms.memory_limit, 5_000, "{at}");
        let limit = caches.posting_limit();
        assert!((34_990..=35_000).contains(&limit), "{at}");
        assert!(caches.terms.memory_usage <= 5_000, "{at}");
        assert!((1..=limit).contains(&caches.posting_usage()), "{at}");
        assert!((1..=3_000).contains(&caches.filters.memory_usage), "{at}");
    }
}

#[tokio::test]
async fn without_limits_the_defaults_apply() {
    let engine = engine_with(None).await;
    let limits = engine.query_cache_limits();
    assert_eq!(limits, QueryCacheLimits::default());
    assert_eq!(limits.max_cache_memory, 512 << 20);
    assert_eq!(limits.max_filter_cache_memory, 128 << 20);

    commit(&engine, "a").await;
    commit(&engine, "b").await;
    search(&engine).await;
    let caches = Caches::of(&engine);
    assert_eq!(caches.terms.memory_limit, 64 << 20);
    assert_eq!(caches.posting_limit(), 448 << 20);
    assert!(caches.filters.hits > 0, "{caches:?}");
}

/// `0` turns the caches off, each by itself, and searches find the same.
#[tokio::test]
async fn a_budget_of_zero_turns_a_cache_off() {
    let defaults = QueryCacheLimits::default();
    let mut expected = None;
    for (max_cache_memory, max_filter_cache_memory) in [
        (defaults.max_cache_memory, defaults.max_filter_cache_memory),
        (0, defaults.max_filter_cache_memory),
        (defaults.max_cache_memory, 0),
        (0, 0),
    ] {
        let engine = engine_with(Some(QueryCacheLimits {
            max_cache_memory,
            max_filter_cache_memory,
        }))
        .await;
        commit(&engine, "a").await;
        commit(&engine, "b").await;
        let found = search(&engine).await;
        assert_eq!(expected.get_or_insert_with(|| found.clone()), &found);

        let caches = Caches::of(&engine);
        let terms_on = max_cache_memory > 0;
        assert_eq!(caches.terms.memory_usage > 0, terms_on, "{caches:?}");
        assert_eq!(caches.posting_usage() > 0, terms_on, "{caches:?}");
        let filters_on = max_filter_cache_memory > 0;
        assert_eq!(caches.filters.memory_usage > 0, filters_on, "{caches:?}");
    }
}
