//! Issue #1960: a search corrects the spelling of its query string when it
//! finds few documents, in the shape of Solr's spell-check component with
//! collation (first a wrapper on `LexicalStore`, Issue #598).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;

use laurus::analysis::analyzer::analyzer::Analyzer;
use laurus::analysis::analyzer::pipeline::PipelineAnalyzer;
use laurus::analysis::token::TokenStream;
use laurus::analysis::token_filter::lowercase::LowercaseFilter;
use laurus::analysis::tokenizer::whitespace::WhitespaceTokenizer;
use laurus::lexical::TermQuery;
use laurus::storage::memory::MemoryStorageConfig;
use laurus::vector::Vector;
use laurus::{
    CancelFlag, Document, EmbedInput, EmbedInputType, Embedder, Engine, Interrupt, LaurusError,
    LexicalSearchQuery, QueryVector, Schema, SearchRequest, SearchRequestBuilder, SearchResponse,
    SpellCorrection, SpellCorrectionResult, StorageConfig, StorageFactory, SuggestMode, TotalHits,
    TrackTotalHits, VectorSearchQuery,
};

/// `body` is the default field, `tag` keeps its capitals, `count` is not a
/// Text field and `vec` is a vector field.
const SCHEMA_TOML: &str = r#"
default_fields = ["body"]

[fields.body.Text]

[fields.title.Text]

[fields.tag.Text]
analyzer = "keyword"

[fields.count.Integer]

[fields.vec.Flat]
dimension = 2
"#;

/// An engine over `docs`, committed.
async fn engine_with(docs: Vec<(String, Document)>) -> Engine {
    let storage =
        StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default())).unwrap();
    let engine = Engine::new(storage, Schema::from_toml(SCHEMA_TOML).unwrap())
        .await
        .unwrap();
    for (id, doc) in docs {
        engine.put_document(&id, doc).await.unwrap();
    }
    engine.commit().await.unwrap();
    engine
}

/// Three documents with a body, a title and a vector, and one with a tag.
async fn engine() -> Engine {
    let doc = |body: &str, title: &str, vec: [f32; 2]| {
        Document::builder()
            .add_text("body", body)
            .add_text("title", title)
            .add_vector("vec", vec.to_vec())
            .build()
    };
    engine_with(vec![
        ("d1".into(), doc("hello world", "greeting", [1.0, 0.0])),
        ("d2".into(), doc("hello there", "greeting", [0.9, 0.1])),
        ("d3".into(), doc("world peace", "politics", [0.0, 1.0])),
        (
            "t1".into(),
            Document::builder().add_text("tag", "Hello").build(),
        ),
    ])
    .await
}

/// An engine whose documents hold `bodies`.
async fn engine_of(bodies: &[&str]) -> Engine {
    engine_with(
        (1..)
            .zip(bodies)
            .map(|(id, body)| {
                let doc = Document::builder().add_text("body", *body).build();
                (format!("d{id}"), doc)
            })
            .collect(),
    )
    .await
}

fn request(query: &str, correction: SpellCorrection) -> SearchRequest {
    SearchRequestBuilder::new()
        .query_dsl(query)
        .spell_correction(correction)
        .build()
}

async fn corrected(engine: &Engine, query: &str, correction: SpellCorrection) -> SearchResponse {
    engine.search(request(query, correction)).await.unwrap()
}

fn result(response: &SearchResponse) -> &SpellCorrectionResult {
    response
        .spell_correction
        .as_ref()
        .expect("a search with a correction reports it")
}

/// Each checked token and its best suggestion.
fn words(response: &SearchResponse) -> Vec<(String, Option<String>)> {
    result(response)
        .suggestions
        .iter()
        .map(|s| (s.token.clone(), s.words.first().map(|w| w.string.clone())))
        .collect()
}

fn pairs(expected: &[(&str, Option<&str>)]) -> Vec<(String, Option<String>)> {
    expected
        .iter()
        .map(|(token, best)| (token.to_string(), best.map(str::to_string)))
        .collect()
}

/// The ids of the results, sorted.
fn ids(response: &SearchResponse) -> Vec<String> {
    let mut ids: Vec<String> = response.results.iter().map(|r| r.id.clone()).collect();
    ids.sort();
    ids
}

fn vector(target: [f32; 2]) -> VectorSearchQuery {
    VectorSearchQuery::Vectors(vec![QueryVector {
        vector: Vector::new(target.to_vec()),
        weight: 1.0,
        fields: Some(vec!["vec".to_string()]),
    }])
}

/// The reason of an `InvalidArgument`, which must name the option.
fn refused(result: laurus::Result<SearchResponse>) -> String {
    match result {
        Err(LaurusError::InvalidArgument(reason)) => {
            assert!(reason.starts_with("spell_correction: "), "{reason}");
            reason
        }
        other => panic!("expected InvalidArgument, got {other:?}"),
    }
}

/// A search without the option reports no correction.
#[tokio::test]
async fn a_search_without_the_option_reports_no_correction() {
    let engine = engine().await;
    let request = SearchRequestBuilder::new().query_dsl("helo").build();
    assert!(
        engine
            .search(request)
            .await
            .unwrap()
            .spell_correction
            .is_none()
    );
}

/// A query that finds too few documents gets a suggestion for each word,
/// with its place in the query string, and the collation; its own results
/// are kept, as Solr and Elasticsearch keep them.
#[tokio::test]
async fn a_query_that_finds_too_few_documents_gets_suggestions_and_a_collation() {
    let engine = engine().await;
    let response = corrected(&engine, "Helo wrld", SpellCorrection::new()).await;
    assert!(response.results.is_empty());
    assert_eq!(response.total_hits, None);
    assert_eq!(
        words(&response),
        pairs(&[("helo", Some("hello")), ("wrld", Some("world"))])
    );
    let found = result(&response);
    let places: Vec<_> = found
        .suggestions
        .iter()
        .map(|s| (s.field.as_str(), s.start_offset, s.end_offset))
        .collect();
    assert_eq!(places, [("body", 0, 4), ("body", 5, 9)]);
    assert_eq!(found.collation.as_deref(), Some("hello world"));
    assert_eq!(found.collation_total_hits, None);
    assert!(!found.replaced);

    // Suggestions are asked for below `suggest_below`, not at it: "hello"
    // is in 2 documents.
    let below = |n| SpellCorrection::new().suggest_below(n);
    let response = corrected(&engine, "hello", below(2)).await;
    assert!(result(&response).suggestions.is_empty());
    let response = corrected(&engine, "hello", below(3)).await;
    assert_eq!(words(&response), pairs(&[("hello", None)]));

    // Counted as the request asks, the collation's total too.
    let mut request = request("Helo wrld", SpellCorrection::new());
    request.track_total_hits = TrackTotalHits::Exact;
    let response = engine.search(request).await.unwrap();
    assert_eq!(response.total_hits, Some(TotalHits::exact(0)));
    assert_eq!(
        result(&response).collation_total_hits,
        Some(TotalHits::exact(3))
    );
}

/// Below `replace_below`, the results are the collation's, searched with
/// the request's page and filter.
#[tokio::test]
async fn below_replace_below_the_results_are_the_collation_s() {
    let engine = engine().await;
    let replace = || SpellCorrection::new().replace_below(1);
    let response = corrected(&engine, "Helo wrld", replace()).await;
    assert_eq!(ids(&response), ["d1", "d2", "d3"]);
    assert!(result(&response).replaced);

    let paged = SearchRequestBuilder::new()
        .query_dsl("Helo wrld")
        .limit(1)
        .offset(1)
        .track_total_hits(TrackTotalHits::Exact)
        .spell_correction(replace())
        .build();
    let response = engine.search(paged).await.unwrap();
    assert_eq!(response.results.len(), 1);
    assert_eq!(response.total_hits, Some(TotalHits::exact(3)));
    assert_eq!(result(&response).collation_total_hits, response.total_hits);

    // "world" is in d1 and d3; the filter keeps the greetings.
    let filtered = SearchRequestBuilder::new()
        .query_dsl("wrld")
        .filter_query(Box::new(TermQuery::new("title", "greeting")))
        .spell_correction(replace())
        .build();
    let response = engine.search(filtered).await.unwrap();
    assert_eq!(result(&response).collation.as_deref(), Some("world"));
    assert_eq!(ids(&response), ["d1"]);
}

/// The results are replaced only below `replace_below`: a query that finds
/// as many documents keeps its own, and the collation is still reported.
#[tokio::test]
async fn results_at_replace_below_are_kept() {
    let engine = engine_of(&[
        "hello world",
        "hello there",
        "hello again",
        "helo typo",
        "helo again",
    ])
    .await;
    // "helo" is in 2 of 5 documents, more than the default 1% allows.
    let correction = |replace_below| {
        SpellCorrection::new()
            .suggest_mode(SuggestMode::MorePopular)
            .max_query_frequency(0.5)
            .replace_below(replace_below)
    };
    let response = corrected(&engine, "helo", correction(2)).await;
    assert_eq!(ids(&response), ["d4", "d5"]);
    assert_eq!(result(&response).collation.as_deref(), Some("hello"));
    assert!(!result(&response).replaced);

    let response = corrected(&engine, "helo", correction(3)).await;
    assert_eq!(ids(&response), ["d1", "d2", "d3"]);
    assert!(result(&response).replaced);
}

/// Issue #1472: the search counts its matches exactly up to the threshold
/// to decide, even when the request asks for no total, and reports the
/// total the request asks for, as the same search without a correction
/// does. A top-10 search alone counts far fewer matches than there are:
/// block-max pruning skips the later blocks.
#[tokio::test]
async fn the_search_counts_its_matches_up_to_the_threshold() {
    // 128 short documents with `alpha` four times, then 1,000 long ones
    // with it once. One more holds `hello`, the correction of `helo`.
    let filler: String = (0..40).map(|i| format!(" filler{i}")).collect();
    let mut bodies: Vec<String> = (0..1_128)
        .map(|i| {
            if i < 128 {
                "alpha alpha alpha alpha".to_string()
            } else {
                format!("alpha{filler}")
            }
        })
        .collect();
    bodies.push("hello".to_string());
    let bodies: Vec<&str> = bodies.iter().map(String::as_str).collect();
    let engine = engine_of(&bodies).await;

    let suggested = async |below: u64| {
        let response = corrected(
            &engine,
            "alpha helo",
            SpellCorrection::new().suggest_below(below),
        )
        .await;
        !result(&response).suggestions.is_empty()
    };
    // Control: more than the matches, so the words get suggestions.
    assert!(suggested(5_000).await, "nothing is suggested for `helo`");
    // Fewer than the matches: none.
    assert!(!suggested(500).await);

    let mut wrong = Vec::new();
    for track in [
        TrackTotalHits::Disabled,
        TrackTotalHits::UpTo(5),
        TrackTotalHits::UpTo(2_000),
        TrackTotalHits::Exact,
    ] {
        let plain = SearchRequestBuilder::new()
            .query_dsl("alpha helo")
            .track_total_hits(track)
            .build();
        let mut with = request("alpha helo", SpellCorrection::new().suggest_below(5_000));
        with.track_total_hits = track;
        let plain = engine.search(plain).await.unwrap();
        let with = engine.search(with).await.unwrap();
        let page = |r: &SearchResponse| -> Vec<String> {
            r.results.iter().map(|r| r.id.clone()).collect()
        };
        if plain.total_hits != with.total_hits || page(&plain) != page(&with) {
            wrong.push(format!(
                "{track:?}: {:?} against {:?}",
                with.total_hits, plain.total_hits
            ));
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// A collation that finds nothing is not reported (Solr's
/// `maxCollationTries`), nor does it replace the results: "hello" and
/// "peace" are in no document together.
#[tokio::test]
async fn a_collation_that_finds_nothing_is_dropped() {
    let engine = engine().await;
    let response = corrected(
        &engine,
        "+helo +peaec",
        SpellCorrection::new().replace_below(1),
    )
    .await;
    assert_eq!(
        words(&response),
        pairs(&[("helo", Some("hello")), ("peaec", Some("peace"))])
    );
    assert_eq!(result(&response).collation, None);
    assert!(!result(&response).replaced);
    assert!(response.results.is_empty());
}

/// A prohibited word is not checked, nor a fuzzy or wildcard one, nor one
/// on a field that is not an indexed Text field; a word the index holds
/// gets no suggestion.
#[tokio::test]
async fn only_the_words_a_search_looks_for_are_checked() {
    let engine = engine().await;
    let response = corrected(&engine, "world -helo", SpellCorrection::new()).await;
    assert_eq!(words(&response), pairs(&[("world", None)]));
    assert_eq!(result(&response).collation, None);

    let response = corrected(&engine, "helo~1 wrl*", SpellCorrection::new()).await;
    assert!(result(&response).suggestions.is_empty());

    let response = corrected(&engine, "count:5 helo", SpellCorrection::new()).await;
    assert_eq!(words(&response), pairs(&[("helo", Some("hello"))]));
    assert_eq!(
        result(&response).collation.as_deref(),
        Some("count:5 hello")
    );
}

/// A field's word is checked in that field, a phrase's words are replaced
/// inside its quotes, and the tokens are checked as the field's analyzer
/// leaves them, not lowercased again.
#[tokio::test]
async fn words_are_corrected_in_place_as_their_field_reads_them() {
    let engine = engine().await;
    let response = corrected(&engine, "title:greting", SpellCorrection::new()).await;
    assert_eq!(result(&response).suggestions[0].field, "title");
    assert_eq!(
        result(&response).collation.as_deref(),
        Some("title:greeting")
    );

    let response = corrected(
        &engine,
        "\"helo wrld\"^2",
        SpellCorrection::new().replace_below(1),
    )
    .await;
    assert_eq!(
        result(&response).collation.as_deref(),
        Some("\"hello world\"^2")
    );
    assert_eq!(ids(&response), ["d1"]);

    let response = corrected(&engine, "tag:Helo", SpellCorrection::new()).await;
    assert_eq!(words(&response), pairs(&[("Helo", Some("Hello"))]));
    assert_eq!(result(&response).collation.as_deref(), Some("tag:Hello"));
}

/// `field` is where a word with no field is checked, the default field
/// otherwise; it must be an indexed Text field.
#[tokio::test]
async fn field_is_where_a_word_with_no_field_is_checked() {
    let engine = engine().await;
    let response = corrected(&engine, "greting", SpellCorrection::new()).await;
    assert_eq!(result(&response).suggestions[0].field, "body");
    assert!(result(&response).suggestions[0].words.is_empty());

    let response = corrected(&engine, "greting", SpellCorrection::new().field("title")).await;
    assert_eq!(result(&response).suggestions[0].field, "title");
    assert_eq!(words(&response), pairs(&[("greting", Some("greeting"))]));

    for (field, reason) in [
        ("count", "not a Text field"),
        ("vec", "not a Text field"),
        ("nope", "unknown field"),
    ] {
        let reason_got = refused(
            engine
                .search(request("greting", SpellCorrection::new().field(field)))
                .await,
        );
        assert!(reason_got.contains(reason), "{field}: {reason_got}");
    }
}

/// In `MorePopular`, a misspelling the index holds is corrected; in
/// `Always`, a word the index holds is its own first suggestion, as in
/// Solr, so a correctly spelled word is kept.
#[tokio::test]
async fn the_suggest_mode_decides_which_words_get_suggestions() {
    let typo = engine_of(&["hello world", "hello there", "helo typo"]).await;
    let response = corrected(&typo, "helo", SpellCorrection::new()).await;
    assert_eq!(words(&response), pairs(&[("helo", None)]));
    let more_popular = SpellCorrection::new().suggest_mode(SuggestMode::MorePopular);
    let response = corrected(&typo, "helo", more_popular).await;
    assert_eq!(result(&response).collation.as_deref(), Some("hello"));

    let fixture = engine().await;
    let always = || {
        SpellCorrection::new()
            .suggest_mode(SuggestMode::Always)
            .num_sug(2)
    };
    let response = corrected(&fixture, "hello", always()).await;
    let first: Vec<&str> = result(&response).suggestions[0]
        .words
        .iter()
        .map(|w| w.string.as_str())
        .collect();
    assert_eq!(first.first(), Some(&"hello"));
    assert_eq!(result(&response).collation, None);
    // Written with a capital, the word is still its own suggestion: the
    // query is not rewritten to lower case.
    let response = corrected(&fixture, "Hello", always()).await;
    assert_eq!(result(&response).collation, None);
    let response = corrected(&fixture, "helo", always()).await;
    assert_eq!(result(&response).collation.as_deref(), Some("hello"));
}

/// A hybrid query's collation keeps its vectors: d3 holds no "hello" and is
/// found by its vector alone.
#[tokio::test]
async fn a_hybrid_collation_keeps_its_vectors() {
    let engine = engine().await;
    let correction = || SpellCorrection::new().replace_below(10);
    let dsl_with_vectors = SearchRequestBuilder::new()
        .query_dsl("helo")
        .vector_query(vector([0.0, 1.0]))
        .spell_correction(correction())
        .build();
    let hybrid = SearchRequestBuilder::new()
        .lexical_query(LexicalSearchQuery::from("body:helo"))
        .vector_query(vector([0.0, 1.0]))
        .spell_correction(correction())
        .build();
    for (request, collation) in [(dsl_with_vectors, "hello"), (hybrid, "body:hello")] {
        let response = engine.search(request).await.unwrap();
        assert_eq!(result(&response).collation.as_deref(), Some(collation));
        assert!(result(&response).replaced);
        let found = ids(&response);
        for id in ["d1", "d2", "d3"] {
            assert!(found.contains(&id.to_string()), "{collation}: {found:?}");
        }
    }

    // A lexical query string is corrected as the unified one is.
    let lexical = SearchRequestBuilder::new()
        .lexical_query(LexicalSearchQuery::from("helo"))
        .spell_correction(SpellCorrection::new().replace_below(1))
        .build();
    let response = engine.search(lexical).await.unwrap();
    assert_eq!(result(&response).collation.as_deref(), Some("hello"));
    assert_eq!(ids(&response), ["d1", "d2"]);
}

/// A query that is not a query string has no words to correct, and a
/// setting the checker refuses is refused, before anything is searched.
#[tokio::test]
async fn what_cannot_be_corrected_is_refused() {
    let engine = engine().await;
    let vector_only = SearchRequestBuilder::new()
        .vector_query(vector([1.0, 0.0]))
        .spell_correction(SpellCorrection::new())
        .build();
    let object = SearchRequestBuilder::new()
        .lexical_query(LexicalSearchQuery::Obj(Box::new(TermQuery::new(
            "body", "helo",
        ))))
        .spell_correction(SpellCorrection::new())
        .build();
    for request in [vector_only, object] {
        let reason = refused(engine.search(request).await);
        assert!(reason.contains("query string"), "{reason}");
    }
    for (correction, name) in [
        (SpellCorrection::new().num_sug(0), "num_sug"),
        (SpellCorrection::new().max_inspections(0), "max_inspections"),
        (SpellCorrection::new().accuracy(f32::NAN), "accuracy"),
        (SpellCorrection::new().max_edits(3), "max_edits"),
    ] {
        let reason = refused(engine.search(request("helo", correction)).await);
        assert!(reason.contains(name), "{reason}");
    }
}

/// An analyzer that raises `flag` at its `at`-th call (from 1), and counts
/// its calls.
#[derive(Debug)]
struct Tripwire {
    inner: Arc<dyn Analyzer>,
    calls: AtomicUsize,
    at: AtomicUsize,
    flag: CancelFlag,
}

impl Analyzer for Tripwire {
    fn analyze(&self, text: &str) -> laurus::Result<TokenStream> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        if call == self.at.load(Ordering::SeqCst) {
            self.flag.raise();
        }
        self.inner.analyze(text)
    }

    fn name(&self) -> &str {
        "tripwire"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// An engine whose `body` analyzer is a [`Tripwire`], with two documents.
async fn tripwire_engine() -> (Engine, Arc<Tripwire>) {
    let tripwire = Arc::new(Tripwire {
        inner: Arc::new(
            PipelineAnalyzer::new(Arc::new(WhitespaceTokenizer::new()))
                .add_filter(Arc::new(LowercaseFilter::new())),
        ),
        calls: AtomicUsize::new(0),
        at: AtomicUsize::new(0),
        flag: CancelFlag::new(),
    });
    let storage =
        StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default())).unwrap();
    let schema = Schema::from_toml(
        r#"
default_fields = ["body"]

[fields.body.Text]
analyzer = "tripwire"
"#,
    )
    .unwrap();
    let engine = Engine::builder(storage, schema)
        .register_runtime_analyzer("tripwire", tripwire.clone())
        .build()
        .await
        .unwrap();
    for (id, body) in [("d1", "hello world"), ("d2", "hello there")] {
        let doc = Document::builder().add_text("body", body).build();
        engine.put_document(id, doc).await.unwrap();
    }
    engine.commit().await.unwrap();
    (engine, tripwire)
}

/// The analyzer's calls in a search of `query` under `interrupt`, with or
/// without the correction, which must not raise the flag.
async fn calls(
    engine: &Engine,
    tripwire: &Tripwire,
    interrupt: &Interrupt,
    query: &str,
    correct: bool,
) -> usize {
    tripwire.calls.store(0, Ordering::SeqCst);
    let mut builder = SearchRequestBuilder::new().query_dsl(query);
    if correct {
        builder = builder.spell_correction(SpellCorrection::new());
    }
    engine
        .search_with(builder.build(), interrupt)
        .await
        .unwrap();
    tripwire.calls.load(Ordering::SeqCst)
}

/// A corrected search of `query` whose analyzer raises the flag at its
/// `at`-th call.
async fn search_raising_at(
    engine: &Engine,
    tripwire: &Tripwire,
    interrupt: &Interrupt,
    query: &str,
    at: usize,
) -> laurus::Result<SearchResponse> {
    tripwire.calls.store(0, Ordering::SeqCst);
    tripwire.at.store(at, Ordering::SeqCst);
    engine
        .search_with(request(query, SpellCorrection::new()), interrupt)
        .await
}

/// Raised while the words are read, the correction stops before they get
/// suggestions. Neither word has one, so nothing is searched after its
/// words are read: the first call past the search's own is the
/// correction's. "zzzz" would also stop in the walk over the field's terms;
/// "zz", shorter than `min_query_length`, is not walked, so only the check
/// before each word stops it.
#[tokio::test]
async fn the_suggestions_stop_at_the_interrupt() {
    for query in ["zzzz", "zz"] {
        let (engine, tripwire) = tripwire_engine().await;
        let interrupt = Interrupt::after(Duration::from_secs(600), "the test's limit")
            .cancelled_by(&tripwire.flag);
        let plain = calls(&engine, &tripwire, &interrupt, query, false).await;
        let with = calls(&engine, &tripwire, &interrupt, query, true).await;
        assert!(
            with > plain,
            "{query}: the words are read with the analyzer"
        );
        let stopped = search_raising_at(&engine, &tripwire, &interrupt, query, plain + 1).await;
        assert!(
            matches!(stopped, Err(LaurusError::OperationCancelled(_))),
            "{query}: {stopped:?}"
        );
    }
}

/// Raised while the collation is searched, the search fails, instead of
/// dropping the collation as one whose search fails otherwise: the last
/// call is the collation's.
#[tokio::test]
async fn the_collation_s_search_stops_at_the_interrupt() {
    let (engine, tripwire) = tripwire_engine().await;
    let interrupt =
        Interrupt::after(Duration::from_secs(600), "the test's limit").cancelled_by(&tripwire.flag);
    let with = calls(&engine, &tripwire, &interrupt, "helo", true).await;
    let stopped = search_raising_at(&engine, &tripwire, &interrupt, "helo", with).await;
    assert!(
        matches!(stopped, Err(LaurusError::OperationCancelled(_))),
        "{stopped:?}"
    );
}

/// An embedder that records the texts it embeds: "peace" is `[0, 1]`, any
/// other text `[1, 0]`.
#[derive(Debug, Default)]
struct RecordingEmbedder {
    texts: Mutex<Vec<String>>,
}

#[async_trait]
impl Embedder for RecordingEmbedder {
    async fn embed(&self, input: &EmbedInput<'_>) -> laurus::Result<Vector> {
        match input {
            EmbedInput::Text(text) => {
                self.texts.lock().unwrap().push(text.to_string());
                let vector = if *text == "peace" {
                    [0.0, 1.0]
                } else {
                    [1.0, 0.0]
                };
                Ok(Vector::new(vector.to_vec()))
            }
            _ => Err(LaurusError::invalid_argument("text only")),
        }
    }

    fn supported_input_types(&self) -> Vec<EmbedInputType> {
        vec![EmbedInputType::Text]
    }

    fn name(&self) -> &str {
        "recording"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// A vector clause of the DSL is not checked, and the collation keeps it
/// as written: its misspelled text is embedded as it is, also in the
/// collation's search.
#[tokio::test]
async fn a_vector_clause_is_kept_as_written() {
    let embedder = Arc::new(RecordingEmbedder::default());
    let storage =
        StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default())).unwrap();
    let engine = Engine::builder(storage, Schema::from_toml(SCHEMA_TOML).unwrap())
        .embedder(embedder.clone())
        .build()
        .await
        .unwrap();
    for (id, body, vec) in [
        ("d1", "hello world", [1.0, 0.0]),
        ("d3", "world peace", [0.0, 1.0]),
    ] {
        let doc = Document::builder()
            .add_text("body", body)
            .add_vector("vec", vec.to_vec())
            .build();
        engine.put_document(id, doc).await.unwrap();
    }
    engine.commit().await.unwrap();

    let response = corrected(&engine, "helo vec:\"pecae\"", SpellCorrection::new()).await;
    assert_eq!(words(&response), pairs(&[("helo", Some("hello"))]));
    assert_eq!(
        result(&response).collation.as_deref(),
        Some("hello vec:\"pecae\"")
    );
    let texts = embedder.texts.lock().unwrap().clone();
    assert_eq!(
        texts,
        ["pecae", "pecae"],
        "the query's, then the collation's"
    );
}

/// Unless the results may be replaced, the collation is searched only to
/// count what it finds: without the request's highlighting, which reads
/// the hits' text with the field's analyzer.
#[tokio::test]
async fn the_collation_is_searched_for_a_count_unless_it_may_replace_the_results() {
    let (engine, tripwire) = tripwire_engine().await;
    let interrupt = Interrupt::never();
    let calls_for = async |correction: SpellCorrection, highlight: bool| {
        tripwire.calls.store(0, Ordering::SeqCst);
        let mut builder = SearchRequestBuilder::new()
            .query_dsl("helo")
            .spell_correction(correction);
        if highlight {
            builder = builder.highlight(vec!["body".to_string()]);
        }
        let response = engine
            .search_with(builder.build(), &interrupt)
            .await
            .unwrap();
        assert_eq!(result(&response).collation.as_deref(), Some("hello"));
        tripwire.calls.load(Ordering::SeqCst)
    };
    // Control: the replacing search highlights its hits.
    let replace = || SpellCorrection::new().replace_below(1);
    assert!(calls_for(replace(), true).await > calls_for(replace(), false).await);
    // The count does not.
    assert_eq!(
        calls_for(SpellCorrection::new(), true).await,
        calls_for(SpellCorrection::new(), false).await
    );
}
