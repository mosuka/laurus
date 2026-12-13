//! A field analyzed with a shingle filter, defined in a schema (Issue
//! #2004): its index holds each word and each run of adjacent words as a
//! term, a stop word's place filled with `_`.

use laurus::lexical::{Query, TermQuery};
use laurus::storage::memory::MemoryStorageConfig;
use laurus::{
    Document, Engine, LexicalSearchQuery, Schema, SearchRequestBuilder, StorageConfig,
    StorageFactory,
};

const SCHEMA_TOML: &str = r#"
[analyzers.shingles]
tokenizer = { type = "regex" }
token_filters = [
    { type = "lowercase" },
    { type = "stop", words = ["the", "of"], remove_stopped = false },
    { type = "shingle", min_shingle_size = 2, max_shingle_size = 3 },
]

[fields.body.Text]
analyzer = "shingles"
"#;

/// The sorted ids of the documents holding `term` in `body`, looked up as
/// one term.
async fn holding(engine: &Engine, term: &str) -> Vec<String> {
    let query: Box<dyn Query> = Box::new(TermQuery::new("body", term));
    let response = engine
        .search(
            SearchRequestBuilder::new()
                .lexical_query(LexicalSearchQuery::Obj(query))
                .build(),
        )
        .await
        .unwrap();
    let mut ids: Vec<String> = response.results.into_iter().map(|r| r.id).collect();
    ids.sort();
    ids
}

#[tokio::test]
async fn a_shingle_field_holds_runs_of_words() {
    let schema = Schema::from_toml(SCHEMA_TOML).unwrap();
    let storage =
        StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default())).unwrap();
    let engine = Engine::new(storage, schema).await.unwrap();
    for (id, body) in [
        ("1", "Ice cream and the cream of the crop"),
        ("2", "ice cream sundae"),
    ] {
        let doc = Document::builder().add_text("body", body).build();
        engine.put_document(id, doc).await.unwrap();
    }
    engine.commit().await.unwrap();
    for (term, ids) in [
        ("ice", vec!["1", "2"]),
        ("ice cream", vec!["1", "2"]),
        ("ice cream sundae", vec!["2"]),
        ("cream sundae", vec!["2"]),
        ("ice cream and", vec!["1"]),
        // The stop words' places are filled, and the stop words are not
        // indexed.
        ("_ cream", vec!["1"]),
        ("cream _ _", vec!["1"]),
        ("_ crop", vec!["1"]),
        ("the", vec![]),
        // Words a stop word stood between are not joined.
        ("cream crop", vec![]),
    ] {
        assert_eq!(holding(&engine, term).await, ids, "{term}");
    }
}
