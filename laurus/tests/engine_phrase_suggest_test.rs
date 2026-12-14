//! `Engine::suggest_phrase` (Issue #2004): corrections of a whole text,
//! scored by a noisy channel model over the word n-grams of a field
//! analyzed with shingles, as Elasticsearch's phrase suggester scores them.

use laurus::storage::memory::MemoryStorageConfig;
use laurus::{
    Document, Engine, PhraseSuggestRequest, Schema, StorageConfig, StorageFactory, SuggestMode,
};

const SCHEMA_TOML: &str = r#"
[analyzers.shingles]
tokenizer = { type = "regex" }
token_filters = [
    { type = "lowercase" },
    { type = "shingle", min_shingle_size = 2, max_shingle_size = 3 },
]

[analyzers.pairs]
tokenizer = { type = "regex" }
token_filters = [
    { type = "lowercase" },
    { type = "shingle", output_unigrams = false },
]

[fields.title.Text]
analyzer = "shingles"

[fields.pairs.Text]
analyzer = "pairs"

[fields.plain.Text]
"#;

/// An engine over `batches` of titles, each batch committed on its own,
/// so that each makes a segment.
async fn engine_of(batches: &[&[&str]]) -> Engine {
    let schema = Schema::from_toml(SCHEMA_TOML).unwrap();
    let storage =
        StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default())).unwrap();
    let engine = Engine::new(storage, schema).await.unwrap();
    let mut id = 0;
    for batch in batches {
        for title in *batch {
            id += 1;
            let doc = Document::builder()
                .add_text("title", *title)
                .add_text("plain", *title)
                .add_text("pairs", *title)
                .build();
            engine.put_document(&id.to_string(), doc).await.unwrap();
        }
        engine.commit().await.unwrap();
    }
    engine
}

/// Elasticsearch's docs request: `always`, one suggestion, highlighted.
fn docs_request(field: &str, text: &str) -> PhraseSuggestRequest {
    PhraseSuggestRequest::new(field, text)
        .size(1)
        .suggest_mode(SuggestMode::Always)
        .highlight("<em>", "</em>")
}

/// Elasticsearch's docs example: two documents indexed with separate
/// refreshes, so two segments, and the language model takes the 2
/// documents for the distinct terms. The gram size, 3, comes from the
/// field's shingle filter.
#[tokio::test]
async fn the_docs_example_scores_as_elasticsearch() {
    let engine = engine_of(&[&["noble warriors"], &["nobel prize"]]).await;
    let response = engine
        .suggest_phrase(docs_request("title", "noble prize"))
        .unwrap();
    assert_eq!(response.suggestions.len(), 1);
    let best = &response.suggestions[0];
    assert_eq!(best.text, "nobel prize");
    assert_eq!(best.highlighted.as_deref(), Some("<em>nobel</em> prize"));
    assert_eq!(best.score, 0.486_145_94_f32);
}

/// In one segment, the distinct terms (6) are the field's, and the same
/// correction scores 0.4077.
#[tokio::test]
async fn one_segment_takes_the_distinct_terms() {
    let engine = engine_of(&[&["noble warriors", "nobel prize"]]).await;
    let response = engine
        .suggest_phrase(docs_request("title", "noble prize"))
        .unwrap();
    assert_eq!(response.suggestions[0].text, "nobel prize");
    assert_eq!(response.suggestions[0].score, 0.407_653_53_f32);
}

/// "atomc" is one edit from both "atomic" and "atoms", and "atoms" is the
/// more frequent; the bigram "atomic bomb" makes "atomic" the correction
/// before "bomb". Without shingles, the unigram frequencies alone choose
/// "atoms".
#[tokio::test]
async fn the_next_word_decides_between_candidates() {
    let engine = engine_of(&[&[
        "the atomic bomb",
        "atoms are small",
        "atoms and molecules",
        "atoms of carbon",
        "a bomb shelter",
    ]])
    .await;
    let request = |field: &str| PhraseSuggestRequest::new(field, "atomc bomb").size(3);
    let response = engine.suggest_phrase(request("title")).unwrap();
    let texts: Vec<&str> = response
        .suggestions
        .iter()
        .map(|s| s.text.as_str())
        .collect();
    assert_eq!(texts[0], "atomic bomb", "{texts:?}");
    assert!(texts.contains(&"atoms bomb"), "{texts:?}");
    assert!(response.suggestions[0].highlighted.is_none());

    // Of one suggestion, a word keeps 5 candidates still, as Elasticsearch's
    // `shard_size`: "atomic", the rarer, is not cut.
    let one = engine.suggest_phrase(request("title").size(1)).unwrap();
    assert_eq!(one.suggestions.len(), 1);
    assert_eq!(one.suggestions[0].text, "atomic bomb");

    // Without shingles the gram size is 1: "atoms" (0.8 × 4/17) and "bomb"
    // (0.95 × 3/17), over the standard analyzer's 10 term occurrences and 7
    // distinct terms, the stop words removed.
    let plain = engine.suggest_phrase(request("plain")).unwrap();
    assert_eq!(plain.suggestions[0].text, "atoms bomb");
    let expected =
        ((f64::from(0.8_f32) * 4.0 / 17.0).log10() + (0.95_f64 * 3.0 / 17.0).log10()).exp();
    let score = f64::from(plain.suggestions[0].score);
    assert!((score - expected).abs() < 1e-6, "{score} {expected}");
}

/// A word keeps at most `max(size, 5)` candidates, the most promising by
/// the similarity times the candidate's frequency, as Elasticsearch keeps
/// them. "kotter", two edits from "kitten" but frequent, is kept before
/// the five candidates one edit away; "kittez", the rarest of those, is
/// cut, though "kittez bomb" would score best.
#[tokio::test]
async fn a_word_keeps_its_most_promising_candidates() {
    let mut titles = vec!["kotter"; 50];
    for (word, count) in [("kitted", 5), ("kittex", 4), ("kitteb", 3), ("kittey", 2)] {
        titles.extend(std::iter::repeat_n(word, count));
    }
    titles.push("kittez bomb");
    let engine = engine_of(&[&titles]).await;
    let request = PhraseSuggestRequest::new("title", "kitten bomb").num_sug(10);
    let response = engine.suggest_phrase(request).unwrap();
    let texts: Vec<&str> = response
        .suggestions
        .iter()
        .map(|s| s.text.as_str())
        .collect();
    assert_eq!(texts[0], "kotter bomb", "{texts:?}");
    assert!(!texts.contains(&"kittez bomb"), "{texts:?}");
}

/// A field whose shingle filter emits no unigrams gives no words, so no
/// suggestions: its shingles are not words of the text.
#[tokio::test]
async fn a_field_without_unigrams_gives_no_suggestions() {
    let engine = engine_of(&[&["the atomic bomb", "atoms are small"]]).await;
    let response = engine
        .suggest_phrase(PhraseSuggestRequest::new("pairs", "atomc bomb"))
        .unwrap();
    assert!(
        response.suggestions.is_empty(),
        "{:?}",
        response.suggestions
    );
}

/// A shingle of the field is one edit from a word that runs two words
/// together ("ice cream" from "icecream"), but it is several words, so
/// no candidate for the word's one position.
#[tokio::test]
async fn a_shingle_is_no_candidate_for_a_word() {
    let engine = engine_of(&[&["ice cream", "ice cream cone", "ice cream bar", "icecreams"]]).await;
    let response = engine
        .suggest_phrase(PhraseSuggestRequest::new("title", "icecream"))
        .unwrap();
    let texts: Vec<&str> = response
        .suggestions
        .iter()
        .map(|s| s.text.as_str())
        .collect();
    assert_eq!(texts, ["icecreams"]);
}

/// A text of `token_limit` words or more gets no suggestions; a field that
/// is not an indexed Text field, and a refused setting, are errors.
#[tokio::test]
async fn limits_and_errors() {
    let engine = engine_of(&[&["the atomic bomb", "atoms are small"]]).await;
    let long = PhraseSuggestRequest::new("title", "atomc bomb atomc bomb atomc").token_limit(5);
    assert!(engine.suggest_phrase(long).unwrap().suggestions.is_empty());
    let short = PhraseSuggestRequest::new("title", "atomc bomb").token_limit(5);
    assert!(!engine.suggest_phrase(short).unwrap().suggestions.is_empty());
    let error = engine
        .suggest_phrase(PhraseSuggestRequest::new("missing", "atomc"))
        .unwrap_err()
        .to_string();
    // The error names this API, not the term suggester's.
    assert!(
        error.contains("suggest_phrase: unknown field 'missing'"),
        "{error}"
    );
    let error = engine
        .suggest_phrase(PhraseSuggestRequest::new("title", "atomc").max_errors(0.0))
        .unwrap_err()
        .to_string();
    assert!(error.contains("max_errors"), "{error}");
}
