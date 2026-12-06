//! Issue #1252: quoted queries through an analyzer that stacks synonyms.
//!
//! `SynonymGraphFilter` puts a synonym at the same position as the word it
//! expands (`position_increment = 0`). A quoted value must match any of the
//! stacked alternatives, and a phrase must follow the stacked positions,
//! whether the synonyms run at index time and query time (the `Engine`
//! path, which uses one analyzer for both) or at query time only.

use std::sync::Arc;

use laurus::analysis::analyzer::analyzer::Analyzer;
use laurus::analysis::analyzer::pipeline::PipelineAnalyzer;
use laurus::analysis::synonym::dictionary::SynonymDictionary;
use laurus::analysis::token_filter::lowercase::LowercaseFilter;
use laurus::analysis::token_filter::synonym_graph::SynonymGraphFilter;
use laurus::analysis::tokenizer::whitespace::WhitespaceTokenizer;
use laurus::lexical::query::parser::LexicalQueryParser;
use laurus::storage::memory::MemoryStorageConfig;
use laurus::{
    Document, Engine, LaurusError, LexicalSearchQuery, Result, Schema, SearchRequestBuilder,
    StorageConfig, StorageFactory,
};

/// `syn` stacks synonyms at index time, `plain` does not. `tags` is a
/// multi-valued `syn` field, and `nopos` a `syn` field without positions.
const SCHEMA_TOML: &str = r#"
default_fields = ["syn"]

[fields.syn.Text]
indexed = true
stored = true
analyzer = "syn"

[fields.plain.Text]
indexed = true
stored = true
analyzer = "plain"

[fields.tags.Text]
indexed = true
stored = true
multi_valued = true
analyzer = "syn"

[fields.nopos.Text]
indexed = true
stored = true
term_vectors = false
analyzer = "syn"
"#;

fn plain_analyzer() -> PipelineAnalyzer {
    PipelineAnalyzer::new(Arc::new(WhitespaceTokenizer::new()))
        .add_filter(Arc::new(LowercaseFilter::new()))
}

fn syn_analyzer() -> Arc<dyn Analyzer> {
    let mut dict = SynonymDictionary::new(None).unwrap();
    dict.add_synonym_group(vec!["big".to_string(), "large".to_string()]);
    dict.add_synonym_group(vec!["ml".to_string(), "machine learning".to_string()]);
    Arc::new(plain_analyzer().add_filter(Arc::new(SynonymGraphFilter::new(dict, true))))
}

const DOCS: [(&str, &str); 4] = [
    ("big_dog", "a big dog barks"),
    ("large_dog", "a large dog barks"),
    ("ml", "ml is fun"),
    ("machine_learning", "machine learning is fun"),
];

async fn engine() -> Result<Engine> {
    let schema = Schema::from_toml(SCHEMA_TOML)?;
    let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
    let engine = Engine::builder(storage, schema)
        .register_runtime_analyzer("syn", syn_analyzer())
        .register_runtime_analyzer("plain", Arc::new(plain_analyzer()))
        .build()
        .await?;
    for (id, text) in DOCS {
        engine
            .put_document(
                id,
                Document::builder()
                    .add_text("syn", text)
                    .add_text("plain", text)
                    .add_text("nopos", text)
                    .build(),
            )
            .await?;
    }
    engine
        .put_document(
            "tags",
            Document::builder()
                .add_text_array("tags", vec!["big".to_string(), "dog".to_string()])
                .build(),
        )
        .await?;
    engine.commit().await?;
    Ok(engine)
}

async fn ids(engine: &Engine, request: laurus::SearchRequest) -> Result<Vec<String>> {
    let mut ids: Vec<String> = engine
        .search(request)
        .await?
        .results
        .into_iter()
        .map(|hit| hit.id)
        .collect();
    ids.sort();
    Ok(ids)
}

async fn search_dsl(engine: &Engine, dsl: &str) -> Result<Vec<String>> {
    let request = SearchRequestBuilder::new().query_dsl(dsl).limit(10).build();
    ids(engine, request).await
}

/// Parse `dsl` with the synonym analyzer and run it against `engine`, so
/// synonyms apply at query time only when the field is `plain`.
async fn search_query_time(engine: &Engine, dsl: &str) -> Result<Vec<String>> {
    let query = LexicalQueryParser::new(syn_analyzer()).parse(dsl)?;
    let request = SearchRequestBuilder::new()
        .lexical_query(LexicalSearchQuery::Obj(query))
        .limit(10)
        .build();
    ids(engine, request).await
}

fn sorted(ids: &[&str]) -> Vec<String> {
    let mut ids: Vec<String> = ids.iter().map(|id| id.to_string()).collect();
    ids.sort();
    ids
}

const DOGS: &[&str] = &["big_dog", "large_dog"];
const MLS: &[&str] = &["ml", "machine_learning"];

#[tokio::test(flavor = "multi_thread")]
async fn index_and_query_time_synonyms() -> Result<()> {
    let engine = engine().await?;
    let cases: &[(&str, &[&str])] = &[
        ("syn:big", DOGS),
        // One position with two stacked tokens: either one matches.
        ("syn:\"big\"", DOGS),
        ("syn:\"large\"", DOGS),
        // A phrase through a stacked position.
        ("syn:\"big dog\"", DOGS),
        ("syn:\"a big dog\"", DOGS),
        ("syn:\"a large dog barks\"", DOGS),
        ("syn:\"dog barks\"", DOGS),
        // Multi-word synonyms: one path per alternative.
        ("syn:\"ml\"", MLS),
        ("syn:\"machine learning\"", MLS),
        ("syn:\"ml is\"", MLS),
        ("syn:\"machine learning is fun\"", MLS),
        // With the synonym, "ml is fun" also reads "machine learning is
        // fun", so a phrase inside that span matches it.
        ("syn:\"learning is\"", MLS),
        ("syn:\"big fun\"", &[]),
    ];
    for (dsl, expected) in cases {
        assert_eq!(search_dsl(&engine, dsl).await?, sorted(expected), "{dsl}");
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn query_time_only_synonyms() -> Result<()> {
    let engine = engine().await?;
    let cases: &[(&str, &[&str])] = &[
        ("plain:\"big\"", DOGS),
        ("plain:\"big dog\"", DOGS),
        ("plain:\"a large dog\"", DOGS),
        ("plain:\"ml\"", MLS),
        ("plain:\"machine learning\"", MLS),
        ("plain:\"ml is\"", MLS),
        ("plain:\"learning is\"", &["machine_learning"]),
    ];
    for (dsl, expected) in cases {
        assert_eq!(
            search_query_time(&engine, dsl).await?,
            sorted(expected),
            "{dsl}"
        );
    }
    Ok(())
}

/// A stacked token must not push the next element further out: the phrase
/// may cross into the next element only once the slop reaches the gap
/// (100), as for any multi-valued field.
#[tokio::test(flavor = "multi_thread")]
async fn multi_valued_field_keeps_its_gap_after_a_stacked_token() -> Result<()> {
    let engine = engine().await?;
    assert_eq!(search_dsl(&engine, "tags:\"big dog\"").await?, sorted(&[]));
    assert_eq!(
        search_dsl(&engine, "tags:\"big dog\"~99").await?,
        sorted(&[])
    );
    assert_eq!(
        search_dsl(&engine, "tags:\"big dog\"~100").await?,
        sorted(&["tags"])
    );
    Ok(())
}

/// One stacked position is a term match and needs no positions; a phrase
/// still does, even when only one of its paths is a phrase.
#[tokio::test(flavor = "multi_thread")]
async fn positionless_field_accepts_one_position_and_rejects_phrases() -> Result<()> {
    let engine = engine().await?;
    assert_eq!(search_dsl(&engine, "nopos:\"big\"").await?, sorted(DOGS));
    for dsl in ["nopos:\"big dog\"", "nopos:\"ml\"", "nopos:\"ml is\""] {
        match search_dsl(&engine, dsl).await {
            Err(LaurusError::Query(message)) => {
                assert!(message.contains("nopos"), "{dsl}: {message}")
            }
            other => panic!("{dsl}: expected a query error, got {other:?}"),
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn phrase_through_a_synonym_is_highlighted() -> Result<()> {
    let engine = engine().await?;
    let request = SearchRequestBuilder::new()
        .query_dsl("syn:\"a big dog\"")
        .highlight(vec!["syn".to_string()])
        .limit(10)
        .build();
    let results = engine.search(request).await?.results;
    let hit = results
        .iter()
        .find(|hit| hit.id == "large_dog")
        .expect("large_dog must match");
    assert_eq!(
        hit.highlights["syn"],
        vec!["<mark>a large dog</mark> barks"]
    );
    Ok(())
}

/// A single-position `SynonymQuery` (Issue #1257) highlights whichever
/// alternative the matched document actually holds — the highlighter reads
/// `Query::collect_highlight_terms`, which is exercised here on a leaf
/// `SynonymQuery` rather than the `PhraseQuery`/`GraphPhraseQuery` shapes
/// the other highlight tests cover.
#[tokio::test(flavor = "multi_thread")]
async fn a_single_position_synonym_query_is_highlighted() -> Result<()> {
    let engine = engine().await?;
    let request = SearchRequestBuilder::new()
        .query_dsl("syn:\"big\"")
        .highlight(vec!["syn".to_string()])
        .limit(10)
        .build();
    let results = engine.search(request).await?.results;

    let hit = |id: &str| {
        results
            .iter()
            .find(|hit| hit.id == id)
            .unwrap_or_else(|| panic!("{id} must match"))
    };
    assert_eq!(
        hit("big_dog").highlights["syn"],
        vec!["a <mark>big</mark> dog barks"]
    );
    assert_eq!(
        hit("large_dog").highlights["syn"],
        vec!["a <mark>large</mark> dog barks"]
    );
    Ok(())
}

// ---- BM25 scoring of stacked synonyms (#1257) ----

/// A single-alternative term match scores the same next to a stacked
/// synonym as it does next to an ordinary word: the stacked token must
/// not inflate the field length norm.
#[tokio::test(flavor = "multi_thread")]
async fn stacked_synonyms_do_not_change_the_score_of_an_unrelated_term() -> Result<()> {
    let schema = Schema::from_toml(SCHEMA_TOML)?;
    let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
    let engine = Engine::builder(storage, schema)
        .register_runtime_analyzer("syn", syn_analyzer())
        .register_runtime_analyzer("plain", Arc::new(plain_analyzer()))
        .build()
        .await?;
    // "big" stacks "large" here; "cat" has no synonym in this dictionary,
    // so its document is the same length (3) without any stacked token.
    engine
        .put_document(
            "with_synonym",
            Document::builder().add_text("syn", "a big dog").build(),
        )
        .await?;
    engine
        .put_document(
            "without_synonym",
            Document::builder().add_text("syn", "a cat dog").build(),
        )
        .await?;
    engine.commit().await?;

    let request = SearchRequestBuilder::new()
        .query_dsl("syn:dog")
        .limit(10)
        .build();
    let hits = engine.search(request).await?.results;
    let score_of = |id: &str| {
        hits.iter()
            .find(|h| h.id == id)
            .unwrap_or_else(|| panic!("missing hit {id}"))
            .score
    };
    assert!(
        (score_of("with_synonym") - score_of("without_synonym")).abs() < 1e-5,
        "a stacked synonym must not change the field length norm: {hits:?}"
    );
    Ok(())
}

/// Index-time synonyms mean a document holding every alternative at query
/// time must not score higher than an equal-length document that repeats
/// the matched word instead — `SynonymQuery` blends the alternatives into
/// one term's score rather than summing each alternative's independent
/// score.
#[tokio::test(flavor = "multi_thread")]
async fn a_stacked_synonym_or_scores_like_the_repeated_word() -> Result<()> {
    let schema = Schema::from_toml(SCHEMA_TOML)?;
    let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
    let engine = Engine::builder(storage, schema)
        .register_runtime_analyzer("syn", syn_analyzer())
        .register_runtime_analyzer("plain", Arc::new(plain_analyzer()))
        .build()
        .await?;
    // All on `plain` (no index-time synonyms), all length 3: "big" occurs
    // twice in one, "big" and "large" once each in another — the same
    // combined occurrence count — and once in the third.
    for (id, text) in [
        ("repeated", "big big dog"),
        ("alternated", "big large dog"),
        ("single", "big red dog"),
    ] {
        engine
            .put_document(id, Document::builder().add_text("plain", text).build())
            .await?;
    }
    engine.commit().await?;

    // Query-time-only synonyms, like `search_query_time`: "big" also
    // matches "large" through `SynonymQuery`.
    let query = LexicalQueryParser::new(syn_analyzer()).parse("plain:\"big\"")?;
    let request = SearchRequestBuilder::new()
        .lexical_query(LexicalSearchQuery::Obj(query))
        .limit(10)
        .build();
    let hits = engine.search(request).await?.results;
    let score_of = |id: &str| {
        hits.iter()
            .find(|h| h.id == id)
            .unwrap_or_else(|| panic!("missing hit {id}"))
            .score
    };

    assert!(
        (score_of("repeated") - score_of("alternated")).abs() < 1e-5,
        "combined term frequency 2, whether from repetition or a stacked \
         synonym, must score the same: {hits:?}"
    );
    assert!(
        score_of("single") < score_of("alternated"),
        "one alternative must score less than two: {hits:?}"
    );
    assert!(
        score_of("alternated") < 2.0 * score_of("single"),
        "combined term frequency must saturate (BM25 tf), not double: {hits:?}"
    );
    Ok(())
}

// ---- Weighted synonyms (Issue #1704) ----

/// `syn_analyzer` whose synonyms weigh their occurrences less: the builder
/// gives each synonym's first word `boost` (Issue #1780).
fn weighted_syn_analyzer(boost: f32) -> Arc<dyn Analyzer> {
    let mut dict = SynonymDictionary::new(None).unwrap();
    dict.add_synonym_group(vec!["big".to_string(), "large".to_string()]);
    dict.add_synonym_group(vec!["ml".to_string(), "machine learning".to_string()]);
    Arc::new(plain_analyzer().add_filter(Arc::new(
        SynonymGraphFilter::new(dict, true).with_boost(boost),
    )))
}

/// Each hit's id and score for `dsl` parsed with `analyzer`.
async fn scores(
    engine: &Engine,
    analyzer: Arc<dyn Analyzer>,
    dsl: &str,
) -> Result<Vec<(String, f32)>> {
    let query = LexicalQueryParser::new(analyzer).parse(dsl)?;
    let request = SearchRequestBuilder::new()
        .lexical_query(LexicalSearchQuery::Obj(query))
        .limit(10)
        .build();
    let mut hits: Vec<(String, f32)> = engine
        .search(request)
        .await?
        .results
        .into_iter()
        .map(|hit| (hit.id, hit.score))
        .collect();
    hits.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(hits)
}

fn score_in(hits: &[(String, f32)], id: &str) -> f32 {
    hits.iter()
        .find(|(hit, _)| hit == id)
        .unwrap_or_else(|| panic!("missing hit {id}: {hits:?}"))
        .1
}

/// With query-time-only synonyms (`plain` holds no stacked token), a
/// weighted synonym ranks the document with the original word above the
/// one with its synonym, which an unweighted synonym scores the same.
#[tokio::test(flavor = "multi_thread")]
async fn a_weighted_query_time_synonym_ranks_the_original_word_first() -> Result<()> {
    let engine = engine().await?;

    let unweighted = scores(&engine, syn_analyzer(), "plain:big").await?;
    assert!(
        (score_in(&unweighted, "big_dog") - score_in(&unweighted, "large_dog")).abs() < 1e-6,
        "unweighted, the synonym scores like the original: {unweighted:?}"
    );

    let weighted = scores(&engine, weighted_syn_analyzer(0.8), "plain:big").await?;
    let (big, large) = (
        score_in(&weighted, "big_dog"),
        score_in(&weighted, "large_dog"),
    );
    assert!(
        large < big,
        "the synonym scores below the original: {weighted:?}"
    );
    // The original keeps its full weight, so its score does not move.
    assert!(
        (big - score_in(&unweighted, "big_dog")).abs() < 1e-6,
        "{weighted:?} {unweighted:?}"
    );
    Ok(())
}

/// With index-time synonyms (`syn` stacks "large" on "big" and the other
/// way), every matching document holds every alternative, so a weighted
/// synonym keeps their ranking and lowers their scores alike: each scores a
/// combined frequency of 1 + 0.8 instead of 2.
#[tokio::test(flavor = "multi_thread")]
async fn a_weighted_synonym_on_an_index_time_synonym_field_keeps_the_ranking() -> Result<()> {
    let engine = engine().await?;
    let unweighted = scores(&engine, syn_analyzer(), "syn:big").await?;
    let weighted = scores(&engine, weighted_syn_analyzer(0.8), "syn:big").await?;
    let ids = |hits: &[(String, f32)]| hits.iter().map(|(id, _)| id.clone()).collect::<Vec<_>>();
    assert_eq!(ids(&weighted), ids(&unweighted));
    let (big, large) = (
        score_in(&weighted, "big_dog"),
        score_in(&weighted, "large_dog"),
    );
    assert!((big - large).abs() < 1e-6, "{weighted:?}");
    assert!(
        big < score_in(&unweighted, "big_dog"),
        "{weighted:?} {unweighted:?}"
    );
    Ok(())
}

/// Issue #1704: a quoted value through a multi-word synonym weighs each
/// path by its tokens' boosts. With query-time-only synonyms (`plain`), the
/// document matching `machine learning is` (0.8 × 1) scores below what an
/// unweighted graph phrase gives it, and below the one matching `ml is`
/// (the original words, product 1), whose score does not move. An
/// unweighted graph phrase scores the two by their lengths alone, as a
/// phrase's score reads each document's own length (Issue #579).
#[tokio::test(flavor = "multi_thread")]
async fn a_weighted_graph_phrase_ranks_the_original_words_path_first() -> Result<()> {
    let engine = engine().await?;

    let unweighted = scores(&engine, syn_analyzer(), "plain:\"ml is\"").await?;
    let weighted = scores(&engine, weighted_syn_analyzer(0.8), "plain:\"ml is\"").await?;
    let (ml, machine_learning) = (
        score_in(&weighted, "ml"),
        score_in(&weighted, "machine_learning"),
    );
    assert!(
        machine_learning < score_in(&unweighted, "machine_learning"),
        "the synonym's path weighs less: {weighted:?} {unweighted:?}"
    );
    assert!(
        machine_learning < ml,
        "the synonym's path scores below: {weighted:?}"
    );
    // The original words' path is the heaviest, so its document's score
    // does not move.
    assert!(
        (ml - score_in(&unweighted, "ml")).abs() < 1e-6,
        "{weighted:?} {unweighted:?}"
    );
    Ok(())
}

// ---- Groups with several multi-word members (#1262) ----

const MEMBERS_SCHEMA_TOML: &str = r#"
default_fields = ["body"]

[fields.body.Text]
indexed = true
stored = true
analyzer = "members"
"#;

const MEMBER_DOCS: [(&str, &str); 7] = [
    ("ml", "ml is fun"),
    ("machine_learning", "machine learning is fun"),
    (
        "statistical_machine_learning",
        "statistical machine learning is fun",
    ),
    ("statistical_learning", "statistical learning is fun"),
    ("new_york", "new york is big"),
    ("big_apple", "the big apple is big"),
    ("new_apple", "a new apple is big"),
];

const MLS3: &[&str] = &["ml", "machine_learning", "statistical_machine_learning"];
const NYS: &[&str] = &["new_york", "big_apple"];

/// {ml, machine learning, statistical machine learning} has members of
/// different lengths, {new york, big apple} of the same length.
fn members_analyzer() -> Arc<dyn Analyzer> {
    let mut dict = SynonymDictionary::new(None).unwrap();
    dict.add_synonym_group(vec![
        "ml".to_string(),
        "machine learning".to_string(),
        "statistical machine learning".to_string(),
    ]);
    dict.add_synonym_group(vec!["new york".to_string(), "big apple".to_string()]);
    Arc::new(plain_analyzer().add_filter(Arc::new(SynonymGraphFilter::new(dict, true))))
}

async fn members_engine() -> Result<Engine> {
    members_engine_with(&MEMBER_DOCS).await
}

async fn members_engine_with(docs: &[(&str, &str)]) -> Result<Engine> {
    body_engine(members_analyzer(), docs).await
}

/// An engine whose `body` field is indexed with `analyzer`.
async fn body_engine(analyzer: Arc<dyn Analyzer>, docs: &[(&str, &str)]) -> Result<Engine> {
    let schema = Schema::from_toml(MEMBERS_SCHEMA_TOML)?;
    let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
    let engine = Engine::builder(storage, schema)
        .register_runtime_analyzer("members", analyzer)
        .build()
        .await?;
    for (id, text) in docs {
        engine
            .put_document(id, Document::builder().add_text("body", *text).build())
            .await?;
    }
    engine.commit().await?;
    Ok(engine)
}

/// `dsl` parsed with the members' synonyms, which then apply at query time
/// only when the index has none.
fn members_query(dsl: &str) -> Result<SearchRequestBuilder> {
    let query = LexicalQueryParser::new(members_analyzer())
        .with_default_field("body")
        .parse(dsl)?;
    Ok(SearchRequestBuilder::new().lexical_query(LexicalSearchQuery::Obj(query)))
}

/// The highlights of every hit of `dsl` in `field`, by id.
async fn highlights(engine: &Engine, dsl: &str, field: &str) -> Result<Vec<(String, Vec<String>)>> {
    request_highlights(engine, SearchRequestBuilder::new().query_dsl(dsl), field).await
}

async fn request_highlights(
    engine: &Engine,
    request: SearchRequestBuilder,
    field: &str,
) -> Result<Vec<(String, Vec<String>)>> {
    let request = request.highlight(vec![field.to_string()]).limit(20).build();
    let mut hits: Vec<(String, Vec<String>)> = engine
        .search(request)
        .await?
        .results
        .into_iter()
        .map(|hit| {
            let marked = hit.highlights.get(field).cloned().unwrap_or_default();
            (hit.id, marked)
        })
        .collect();
    hits.sort();
    Ok(hits)
}

/// A quoted member expands into each member of its group, not into a mix
/// of their words such as "statistical learning" or "new apple".
#[tokio::test(flavor = "multi_thread")]
async fn quoted_member_matches_each_member_and_no_mix_of_them() -> Result<()> {
    let engine = members_engine().await?;
    let cases: &[(&str, &[&str])] = &[
        ("body:\"ml\"", MLS3),
        ("body:\"machine learning\"", MLS3),
        ("body:\"statistical machine learning\"", MLS3),
        ("body:\"ml is fun\"", MLS3),
        ("body:\"new york\"", NYS),
        ("body:\"big apple\"", NYS),
    ];
    for (dsl, expected) in cases {
        assert_eq!(search_dsl(&engine, dsl).await?, sorted(expected), "{dsl}");
    }
    Ok(())
}

/// The index stores no `position_length`, so the members' words still
/// share positions there, as in Lucene: a document with one member
/// matches a phrase mixing two of them.
#[tokio::test(flavor = "multi_thread")]
async fn members_still_share_positions_in_the_index() -> Result<()> {
    let engine = members_engine().await?;
    let mut expected = MLS3.to_vec();
    expected.push("statistical_learning");
    assert_eq!(
        search_dsl(&engine, "body:\"statistical learning\"").await?,
        sorted(&expected)
    );
    Ok(())
}

/// The highlighter numbers the text as the index does, so the phrase it
/// marks is the one the index matched: the kept "learning" before "is",
/// not the synonym's "learning" that spans the whole match.
#[tokio::test(flavor = "multi_thread")]
async fn phrase_is_highlighted_where_the_index_matches_it() -> Result<()> {
    let engine = members_engine().await?;
    let request = SearchRequestBuilder::new()
        .query_dsl("body:\"learning is\"")
        .highlight(vec!["body".to_string()])
        .limit(10)
        .build();
    let results = engine.search(request).await?.results;
    let hit = results
        .iter()
        .find(|hit| hit.id == "statistical_machine_learning")
        .expect("statistical_machine_learning must match");
    assert_eq!(
        hit.highlights["body"],
        vec!["statistical machine <mark>learning is</mark> fun"]
    );
    Ok(())
}

// ---- Values with several paths (#1271) ----

/// Members followed by other words at gaps of zero to two positions.
const GAP_DOCS: [(&str, &str); 9] = [
    ("ml", "ml is fun"),
    ("ml_gap1", "ml really is fun"),
    ("ml_gap2", "ml really truly is fun"),
    ("machine_learning_gap1", "machine learning really is fun"),
    (
        "statistical_machine_learning",
        "statistical machine learning is fun",
    ),
    ("statistical_learning", "statistical learning is fun"),
    ("new_york_city", "new york city is big"),
    ("big_apple_gap1", "the big apple really is big"),
    ("apple_big", "apple big is new york"),
];

/// The documents each value with several paths matches at slop 0 to 2.
#[tokio::test(flavor = "multi_thread")]
async fn multi_path_values_match_the_same_documents() -> Result<()> {
    let engine = members_engine_with(&GAP_DOCS).await?;
    const ML_IS: [&[&str]; 3] = [
        &["ml", "statistical_machine_learning"],
        &[
            "machine_learning_gap1",
            "ml",
            "ml_gap1",
            "statistical_machine_learning",
        ],
        &[
            "machine_learning_gap1",
            "ml",
            "ml_gap1",
            "ml_gap2",
            "statistical_machine_learning",
        ],
    ];
    const NEW_YORK: [&[&str]; 3] = [
        &[],
        &["big_apple_gap1", "new_york_city"],
        &["big_apple_gap1", "new_york_city"],
    ];
    let cases: &[(&str, [&[&str]; 3])] = &[
        ("ml is", ML_IS),
        ("ml is fun", ML_IS),
        (
            "ml really is",
            [
                &["machine_learning_gap1", "ml_gap1"],
                &["machine_learning_gap1", "ml_gap1", "ml_gap2"],
                &["machine_learning_gap1", "ml_gap1", "ml_gap2"],
            ],
        ),
        ("new york is", NEW_YORK),
        ("big apple is big", NEW_YORK),
    ];
    for (value, by_slop) in cases {
        for (slop, expected) in by_slop.iter().enumerate() {
            let dsl = format!("body:\"{value}\"~{slop}");
            assert_eq!(search_dsl(&engine, &dsl).await?, sorted(expected), "{dsl}");
        }
    }
    Ok(())
}

/// `"ml ml ml ml"` has 3^4 = 81 paths, which was past the old cap of 64
/// and rejected. It now matches every document where one of its paths
/// occurs, and marks the whole phrase there. The synonyms apply at query
/// time only, so the index keeps each word at its own position.
#[tokio::test(flavor = "multi_thread")]
async fn a_value_past_the_old_path_cap_matches() -> Result<()> {
    let engine = body_engine(
        Arc::new(plain_analyzer()),
        &[
            ("four_mls", "ml ml ml ml"),
            (
                "mixed_members",
                "machine learning ml statistical machine learning ml",
            ),
            ("three_mls", "ml ml ml is fun"),
            ("gap", "ml ml fun ml ml"),
        ],
    )
    .await?;
    let search = |dsl: &'static str| {
        let engine = &engine;
        async move { ids(engine, members_query(dsl)?.limit(10).build()).await }
    };
    assert_eq!(
        search("body:\"ml ml ml ml\"").await?,
        sorted(&["four_mls", "mixed_members"])
    );
    assert_eq!(
        search("body:\"ml ml ml ml\"~1").await?,
        sorted(&["four_mls", "gap", "mixed_members"])
    );
    assert_eq!(
        request_highlights(&engine, members_query("body:\"ml ml ml ml\"")?, "body").await?,
        vec![
            (
                "four_mls".to_string(),
                vec!["<mark>ml ml ml ml</mark>".to_string()]
            ),
            (
                "mixed_members".to_string(),
                vec![
                    "<mark>machine learning ml statistical machine learning ml</mark>".to_string()
                ]
            ),
        ]
    );
    Ok(())
}

/// Every path of the value that occurs in a document is marked, from its
/// first word to its last.
#[tokio::test(flavor = "multi_thread")]
async fn every_member_path_is_highlighted() -> Result<()> {
    let engine = members_engine_with(&GAP_DOCS).await?;
    let marked = |hits: &[(&str, &str)]| -> Vec<(String, Vec<String>)> {
        hits.iter()
            .map(|(id, text)| (id.to_string(), vec![text.to_string()]))
            .collect()
    };
    assert_eq!(
        highlights(&engine, "body:\"ml is\"~1", "body").await?,
        marked(&[
            (
                "machine_learning_gap1",
                "<mark>machine learning really is</mark> fun"
            ),
            ("ml", "<mark>ml is</mark> fun"),
            ("ml_gap1", "<mark>ml really is</mark> fun"),
            (
                "statistical_machine_learning",
                "<mark>statistical machine learning is</mark> fun"
            ),
        ])
    );
    assert_eq!(
        highlights(&engine, "body:\"new york is\"~1", "body").await?,
        marked(&[
            ("big_apple_gap1", "the <mark>big apple really is</mark> big"),
            ("new_york_city", "<mark>new york city is</mark> big"),
        ])
    );
    Ok(())
}
