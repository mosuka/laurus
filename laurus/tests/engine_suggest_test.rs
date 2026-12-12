//! Issue #1945: `Engine::suggest` analyzes a text with a field's analyzer
//! and suggests corrections for each token from the field's terms, as
//! Elasticsearch's term suggester does.

use std::sync::Arc;

use laurus::analysis::analyzer::analyzer::Analyzer;
use laurus::analysis::analyzer::pipeline::PipelineAnalyzer;
use laurus::analysis::synonym::dictionary::SynonymDictionary;
use laurus::analysis::token_filter::lowercase::LowercaseFilter;
use laurus::analysis::token_filter::stop::StopFilter;
use laurus::analysis::token_filter::synonym_graph::SynonymGraphFilter;
use laurus::analysis::tokenizer::whitespace::WhitespaceTokenizer;
use laurus::storage::memory::MemoryStorageConfig;
use laurus::{
    Document, Engine, FieldOption, LaurusError, Schema, StorageConfig, StorageFactory,
    StringDistance, SuggestMode, SuggestRequest, SuggestResponse, SuggestWordComparator,
    TextOption,
};

/// `body` takes the default analyzer, `tag` the keyword analyzer, `syn` one
/// with "colour" and "color" as synonyms, and `stop` one that marks "thee"
/// stopped and keeps it. `raw` is not indexed; `count` and `vec` are not
/// Text fields.
const SCHEMA_TOML: &str = r#"
default_fields = ["body"]

[fields.body.Text]

[fields.tag.Text]
analyzer = "keyword"

[fields.syn.Text]
analyzer = "syn"

[fields.stop.Text]
analyzer = "stop"

[fields.raw.Text]
indexed = false

[fields.count.Integer]

[fields.vec.Flat]
dimension = 2
"#;

fn synonyms() -> Arc<dyn Analyzer> {
    let mut dict = SynonymDictionary::new(None).unwrap();
    dict.add_synonym_group(vec!["colour".to_string(), "color".to_string()]);
    Arc::new(
        PipelineAnalyzer::new(Arc::new(WhitespaceTokenizer::new()))
            .add_filter(Arc::new(LowercaseFilter::new()))
            .add_filter(Arc::new(SynonymGraphFilter::new(dict, true))),
    )
}

fn stop_words() -> Arc<dyn Analyzer> {
    Arc::new(
        PipelineAnalyzer::new(Arc::new(WhitespaceTokenizer::new()))
            .add_filter(Arc::new(LowercaseFilter::new()))
            .add_filter(Arc::new(
                StopFilter::from_words(vec!["thee"]).remove_stopped(false),
            )),
    )
}

/// The `body` documents, each repeated as often as its count. Of the words
/// near "qrst", "qrsa" and "qrsb" are 1 edit away (score 0.75) and held by 1
/// and 3 documents, "qrxx" 2 edits away (score 0.5) and held by 5.
const BODIES: [(&str, usize); 12] = [
    ("search engine", 1),
    ("engine room", 1),
    ("engin", 1),
    ("abcdu", 1),
    ("abcdv", 1),
    ("abcdw", 1),
    ("abcdx", 1),
    ("abcdy", 1),
    ("abcdz", 1),
    ("qrsa", 1),
    ("qrsb", 3),
    ("qrxx", 5),
];

async fn engine() -> Engine {
    let storage =
        StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default())).unwrap();
    let engine = Engine::builder(storage, Schema::from_toml(SCHEMA_TOML).unwrap())
        .register_runtime_analyzer("syn", synonyms())
        .register_runtime_analyzer("stop", stop_words())
        .build()
        .await
        .unwrap();
    let mut id = 0;
    for (body, count) in BODIES {
        for _ in 0..count {
            id += 1;
            let doc = Document::builder().add_text("body", body).build();
            engine.put_document(&format!("d{id}"), doc).await.unwrap();
        }
    }
    let doc = Document::builder()
        .add_text("tag", "Search Engine")
        .add_text("syn", "colours")
        .add_text("stop", "three")
        .build();
    engine.put_document("other", doc).await.unwrap();
    engine.commit().await.unwrap();
    engine
}

/// Each token and its suggested words.
fn words(response: &SuggestResponse) -> Vec<(String, Vec<String>)> {
    response
        .tokens
        .iter()
        .map(|token| {
            let words = token.words.iter().map(|w| w.string.clone()).collect();
            (token.token.clone(), words)
        })
        .collect()
}

/// The first suggestion of the only token.
fn first(response: &SuggestResponse) -> Option<String> {
    assert_eq!(response.tokens.len(), 1, "{response:?}");
    response.tokens[0].words.first().map(|w| w.string.clone())
}

/// A token, its byte offsets and its best suggestion.
type Located<'a> = (&'a str, usize, usize, Option<&'a str>);

/// Each token of the text gets its suggestions, with its byte offsets in
/// the text: in UTF-8 bytes past a two-byte character, and each time for a
/// repeated token.
#[tokio::test]
async fn each_token_gets_its_suggestions_and_offsets() {
    let engine = engine().await;
    let cases: [(&str, &[Located]); 3] = [
        (
            "serch engne",
            &[
                ("serch", 0, 5, Some("search")),
                ("engne", 6, 11, Some("engine")),
            ],
        ),
        (
            "café serch",
            &[("café", 0, 5, None), ("serch", 6, 11, Some("search"))],
        ),
        (
            "serch serch",
            &[
                ("serch", 0, 5, Some("search")),
                ("serch", 6, 11, Some("search")),
            ],
        ),
    ];
    for (text, expected) in cases {
        let response = engine.suggest(SuggestRequest::new("body", text)).unwrap();
        let tokens: Vec<Located> = response
            .tokens
            .iter()
            .map(|t| {
                let best = t.words.first().map(|w| w.string.as_str());
                (t.token.as_str(), t.start_offset, t.end_offset, best)
            })
            .collect();
        assert_eq!(tokens, expected, "{text:?}");
        assert!(
            response.tokens.iter().all(|t| t.field == "body"),
            "{text:?}"
        );
    }
}

/// The text is analyzed with the field's analyzer, and the tokens are not
/// lowercased again: the keyword analyzer keeps "Serch Engine" whole and
/// in its case, and its 1-edit neighbour "Search Engine" is suggested.
#[tokio::test]
async fn the_fields_analyzer_analyzes_the_text() {
    let engine = engine().await;
    let response = engine
        .suggest(SuggestRequest::new("tag", "Serch Engine"))
        .unwrap();
    assert_eq!(
        words(&response),
        [(
            "Serch Engine".to_string(),
            vec!["Search Engine".to_string()]
        )]
    );
}

/// A token the index holds is listed, with no suggestions, by default.
#[tokio::test]
async fn a_held_token_is_listed_without_suggestions() {
    let engine = engine().await;
    let response = engine
        .suggest(SuggestRequest::new("body", "search engne"))
        .unwrap();
    assert_eq!(
        words(&response),
        [
            ("search".to_string(), vec![]),
            (
                "engne".to_string(),
                vec!["engine".to_string(), "engin".to_string()]
            ),
        ]
    );
}

/// The list is cut to `num_sug`, 5 by default.
#[tokio::test]
async fn num_sug_cuts_the_list() {
    let engine = engine().await;
    let count = |request: SuggestRequest| engine.suggest(request).unwrap().tokens[0].words.len();
    assert_eq!(count(SuggestRequest::new("body", "abcdq")), 5);
    assert_eq!(count(SuggestRequest::new("body", "abcdq").num_sug(2)), 2);
}

/// The three modes for "engin", which 1 document holds next to "engine",
/// which 2 hold. Even in `Always`, a word is never its own suggestion.
#[tokio::test]
async fn the_modes_decide_when_a_held_token_gets_suggestions() {
    let engine = engine().await;
    let suggest = |mode| {
        let request = SuggestRequest::new("body", "engin").suggest_mode(mode);
        words(&engine.suggest(request).unwrap())
    };
    let engin = |words: Vec<&str>| {
        let words = words.into_iter().map(str::to_string).collect();
        vec![("engin".to_string(), words)]
    };
    assert_eq!(suggest(SuggestMode::WhenNotInIndex), engin(vec![]));
    assert_eq!(suggest(SuggestMode::MorePopular), engin(vec!["engine"]));
    assert_eq!(suggest(SuggestMode::Always), engin(vec!["engine"]));
}

/// Each of the checker's settings reaches it: each changes the first
/// suggestion of "qrst", "abcqq", "xbcdu" or "engine" from the default's.
#[tokio::test]
async fn each_setting_changes_the_suggestions() {
    let engine = engine().await;
    let best = |request: SuggestRequest| first(&engine.suggest(request).unwrap());
    let qrst = || SuggestRequest::new("body", "qrst").num_sug(1);
    let cases: Vec<(&str, Option<String>, Option<String>)> = vec![
        (
            "max_edits",
            best(SuggestRequest::new("body", "abcqq")),
            best(SuggestRequest::new("body", "abcqq").max_edits(1)),
        ),
        (
            "min_prefix",
            best(SuggestRequest::new("body", "xbcdu")),
            best(SuggestRequest::new("body", "xbcdu").min_prefix(0)),
        ),
        (
            "max_inspections",
            best(qrst()),
            best(qrst().max_inspections(1)),
        ),
        ("accuracy", best(qrst()), best(qrst().accuracy(0.9))),
        (
            "threshold_frequency",
            best(qrst()),
            best(qrst().threshold_frequency(4.0)),
        ),
        (
            "min_query_length",
            best(qrst()),
            best(qrst().min_query_length(5)),
        ),
        (
            "max_query_length",
            best(qrst()),
            best(qrst().min_query_length(1).max_query_length(3)),
        ),
        (
            "max_query_frequency",
            best(SuggestRequest::new("body", "engine").suggest_mode(SuggestMode::Always)),
            best(
                SuggestRequest::new("body", "engine")
                    .suggest_mode(SuggestMode::Always)
                    .max_query_frequency(0.5),
            ),
        ),
        (
            "comparator",
            best(qrst()),
            best(qrst().comparator(SuggestWordComparator::Frequency)),
        ),
    ];
    let expected: [(&str, Option<&str>, Option<&str>); 9] = [
        ("max_edits", Some("abcdu"), None),
        ("min_prefix", None, Some("abcdu")),
        ("max_inspections", Some("qrsb"), Some("qrsa")),
        ("accuracy", Some("qrsb"), None),
        ("threshold_frequency", Some("qrsb"), Some("qrxx")),
        ("min_query_length", Some("qrsb"), None),
        ("max_query_length", Some("qrsb"), None),
        ("max_query_frequency", None, Some("engin")),
        ("comparator", Some("qrsb"), Some("qrxx")),
    ];
    let actual: Vec<(&str, Option<&str>, Option<&str>)> = cases
        .iter()
        .map(|(name, default, set)| (*name, default.as_deref(), set.as_deref()))
        .collect();
    assert_eq!(actual, expected);
}

/// Issue #1994: the request's string distance scores the candidates. For
/// "martha", "marhta" is one swap away: 0.83 internally, kept by an
/// accuracy of 0.7, but two edits by Levenshtein, which does not count a
/// swap as one, 0.67, and left out.
#[tokio::test]
async fn the_string_distance_scores_the_suggestions() {
    let storage =
        StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default())).unwrap();
    let engine = Engine::builder(storage, Schema::from_toml(SCHEMA_TOML).unwrap())
        .register_runtime_analyzer("syn", synonyms())
        .register_runtime_analyzer("stop", stop_words())
        .build()
        .await
        .unwrap();
    for (id, body) in ["marhta", "marta", "mantha", "martin"].iter().enumerate() {
        let doc = Document::builder().add_text("body", *body).build();
        engine.put_document(&format!("d{id}"), doc).await.unwrap();
    }
    engine.commit().await.unwrap();
    let suggested = |distance: StringDistance| {
        let request = SuggestRequest::new("body", "martha")
            .accuracy(0.7)
            .string_distance(distance);
        let mut words = words(&engine.suggest(request).unwrap())[0].1.clone();
        words.sort();
        words
    };
    assert_eq!(
        suggested(StringDistance::Internal),
        ["mantha", "marhta", "marta"]
    );
    assert_eq!(suggested(StringDistance::Levenshtein), ["mantha", "marta"]);
}

/// Only an indexed Text field of the schema can be asked for suggestions:
/// not a field the schema lacks, `_id` (document ids), a field whose terms
/// are not analyzed words, or a Text field that is not indexed.
#[tokio::test]
async fn a_field_that_is_not_an_indexed_text_field_is_refused() {
    let engine = engine().await;
    for (field, reason) in [
        ("missing", "unknown field 'missing'"),
        ("_id", "holds the document ids"),
        ("count", "is not a Text field"),
        ("vec", "is not a Text field"),
        ("raw", "is not indexed"),
    ] {
        let error = engine
            .suggest(SuggestRequest::new(field, "serch"))
            .unwrap_err();
        assert!(
            matches!(error, LaurusError::InvalidArgument(_)),
            "{field}: {error}"
        );
        assert!(error.to_string().contains(reason), "{field}: {error}");
    }
}

/// An empty or blank text has no tokens, and gets none.
#[tokio::test]
async fn an_empty_text_gets_no_tokens() {
    let engine = engine().await;
    for text in ["", "   "] {
        let response = engine.suggest(SuggestRequest::new("body", text)).unwrap();
        assert!(response.tokens.is_empty(), "{text:?}: {response:?}");
    }
}

/// Tokens the analyzer stacks at one position are each listed, with the
/// same offsets.
#[tokio::test]
async fn stacked_tokens_are_each_listed() {
    let engine = engine().await;
    let response = engine
        .suggest(SuggestRequest::new("syn", "colour"))
        .unwrap();
    let mut tokens: Vec<(&str, usize, usize)> = response
        .tokens
        .iter()
        .map(|t| (t.token.as_str(), t.start_offset, t.end_offset))
        .collect();
    tokens.sort();
    assert_eq!(tokens, [("color", 0, 6), ("colour", 0, 6)]);
}

/// A token the analyzer marks stopped and keeps is checked like any other,
/// and the index keeps it as a term: once a document holds "thee", the
/// default mode suggests nothing for it.
#[tokio::test]
async fn a_stopped_token_is_checked() {
    let engine = engine().await;
    let suggest = || words(&engine.suggest(SuggestRequest::new("stop", "thee")).unwrap());
    assert_eq!(suggest(), [("thee".to_string(), vec!["three".to_string()])]);

    let thee = Document::builder().add_text("stop", "thee").build();
    engine.put_document("thee", thee).await.unwrap();
    engine.commit().await.unwrap();
    assert_eq!(suggest(), [("thee".to_string(), vec![])]);
}

/// A document is suggested from once it is committed, as searches see it.
#[tokio::test]
async fn an_uncommitted_document_is_not_suggested_from() {
    let engine = engine().await;
    let suggest = || {
        words(
            &engine
                .suggest(SuggestRequest::new("body", "zebar"))
                .unwrap(),
        )
    };
    let zebra = Document::builder().add_text("body", "zebra").build();
    engine.put_document("zebra", zebra).await.unwrap();
    assert_eq!(suggest(), [("zebar".to_string(), vec![])]);
    engine.commit().await.unwrap();
    assert_eq!(
        suggest(),
        [("zebar".to_string(), vec!["zebra".to_string()])]
    );
}

/// A Text field added after the engine was built is analyzed with its own
/// analyzer: the keyword analyzer keeps "Late Blomer" whole.
#[tokio::test]
async fn a_field_added_later_takes_its_analyzer() {
    let engine = engine().await;
    let keyword = FieldOption::Text(TextOption::default().analyzer("keyword"));
    engine.add_field("late", keyword).await.unwrap();
    let late = Document::builder().add_text("late", "Late Bloomer").build();
    engine.put_document("late", late).await.unwrap();
    engine.commit().await.unwrap();
    let response = engine
        .suggest(SuggestRequest::new("late", "Late Blomer"))
        .unwrap();
    assert_eq!(
        words(&response),
        [("Late Blomer".to_string(), vec!["Late Bloomer".to_string()])]
    );
}
