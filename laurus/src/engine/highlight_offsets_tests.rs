//! Highlighting from the tokens a field stores (`highlight_offsets`,
//! Issue #596): the same highlights as analyzing each hit's text again,
//! through each path that highlights, after merges and schema changes, and
//! the cases that analyze the text again instead.
//!
//! Every test compares an engine whose fields store their tokens with one
//! whose fields do not, over the same documents on `FileStorage` (mapped
//! files, the `Lazy` loading the engine uses by default). The highlights
//! must be equal; a thread-local count tells which values were highlighted
//! from stored tokens, as the highlights alone cannot.

use std::collections::BTreeMap;

use tempfile::TempDir;

use super::search::{GroupBy, HighlightOptions, SearchResult};
use super::{Engine, UpdateFieldOptions, schema, test_hooks};
use crate::data::{DataValue, Document};
use crate::lexical::core::field::TextOption;
use crate::lexical::search::features::highlight::HighlightConfig;
use crate::lexical::search::searcher::HighlightTokensLookup;
use crate::storage::file::FileStorageConfig;
use crate::storage::{StorageConfig, StorageFactory};

/// `(body, tags, ja, cat)` per document.
const DOCS: &[(&str, &[&str], &str, &str)] = &[
    (
        "Rust is fast. The rust compiler checks every borrow.",
        &["alpha", "rust tools"],
        "吾輩は猫である。名前はまだ無い。",
        "lang",
    ),
    (
        "A rusty bike rests by the river; nothing about rust here.",
        &["beta"],
        "猫も杓子も検索する。",
        "misc",
    ),
    (
        "Systems code: the rust checks, then the compiler runs.",
        &["alpha", "beta", "gamma"],
        "全文検索エンジンは文書を索引に登録する。",
        "lang",
    ),
    (
        "Nothing to see in this one at all.",
        &["delta"],
        "東京の天気は晴れです。",
        "misc",
    ),
    (
        "Rust and rust and RUST again, for a second fragment far from the first one, rust.",
        &["rust", "alpha"],
        "猫が好きだ。猫は可愛い。",
        "lang",
    ),
];

/// The schema, with every highlighted field storing its tokens or not.
fn schema_with(highlight_offsets: bool) -> schema::Schema {
    serde_json::from_str(&format!(
        r#"{{
            "default_fields": ["body"],
            "fields": {{
                "body": {{ "Text": {{ "highlight_offsets": {h} }} }},
                "tags": {{ "Text": {{ "multi_valued": true, "highlight_offsets": {h} }} }},
                "ja": {{ "Text": {{
                    "highlight_offsets": {h},
                    "analyzer": {{ "language": "japanese", "mode": "normal", "dict": "embedded://ipadic" }}
                }} }},
                "cat": {{ "Text": {{ "analyzer": "keyword" }} }}
            }}
        }}"#,
        h = highlight_offsets
    ))
    .expect("a valid schema")
}

/// An engine over `dir` with `DOCS`, committed in three segments.
async fn engine_with(dir: &TempDir, highlight_offsets: bool) -> Engine {
    let storage =
        StorageFactory::create(StorageConfig::File(FileStorageConfig::new(dir.path()))).unwrap();
    let engine = Engine::new(storage, schema_with(highlight_offsets))
        .await
        .unwrap();
    for (i, (body, tags, ja, cat)) in DOCS.iter().enumerate() {
        let tags = DataValue::TextArray(tags.iter().map(|t| t.to_string()).collect());
        let document = Document::builder()
            .add_field("body", *body)
            .add_field("tags", tags)
            .add_field("ja", *ja)
            .add_field("cat", *cat)
            .build();
        engine
            .put_document(&format!("d{i}"), document)
            .await
            .unwrap();
        if i % 2 == 1 {
            engine.commit().await.unwrap();
        }
    }
    engine.commit().await.unwrap();
    engine
}

/// One hit's id and highlights; a group's inner hits follow it.
type Highlights = Vec<(String, BTreeMap<String, Vec<String>>)>;

fn flatten(results: Vec<SearchResult>, out: &mut Highlights) {
    for result in results {
        out.push((result.id, result.highlights.into_iter().collect()));
        flatten(result.inner_hits, out);
    }
}

/// The highlights of `dsl`'s top 10 hits over `fields`, grouped by `cat`
/// with `group`, under `config`.
async fn highlights_of(
    engine: &Engine,
    dsl: &str,
    fields: &[&str],
    group: bool,
    config: HighlightConfig,
) -> Highlights {
    let mut request = engine
        .unified_query_parser()
        .unwrap()
        .parse(dsl)
        .await
        .unwrap();
    request.limit = 10;
    request.lexical_options.highlight = Some(
        HighlightOptions::new(fields.iter().map(|f| f.to_string()).collect()).with_config(config),
    );
    if group {
        request.group_by = Some(GroupBy::new("cat").group_size(3));
    }
    let mut out = Vec::new();
    flatten(engine.search(request).await.unwrap().results, &mut out);
    out
}

const QUERIES: &[&str] = &[
    "body:rust",
    "body:\"rust compiler\"",
    "body:\"rust checks\"~1",
    "body:rus*",
    "body:r?st",
    "body:rust~1",
    "tags:alpha",
    "tags:rust",
    "ja:猫",
    "body:rust OR tags:beta OR ja:検索",
];

/// Run every query, plain and grouped, on both engines: the highlights are
/// the same, something highlights, and only `stored`'s values come from
/// stored tokens.
async fn assert_same_highlights(stored: &Engine, analyzed: &Engine) {
    let fields = ["body", "tags", "ja"];
    for query in QUERIES {
        for group in [false, true] {
            let before = test_hooks::highlighted_from_stored_tokens();
            let from_tokens =
                highlights_of(stored, query, &fields, group, HighlightConfig::default()).await;
            let used = test_hooks::highlighted_from_stored_tokens() - before;

            let before = test_hooks::highlighted_from_stored_tokens();
            let fresh =
                highlights_of(analyzed, query, &fields, group, HighlightConfig::default()).await;
            assert_eq!(
                test_hooks::highlighted_from_stored_tokens(),
                before,
                "{query}: a field without stored tokens is analyzed"
            );

            assert_eq!(from_tokens, fresh, "{query} (grouped: {group})");
            assert!(
                fresh.iter().any(|(_, h)| !h.is_empty()),
                "{query}: something highlights"
            );
            assert!(used > 0, "{query}: the stored tokens were used");
        }
    }
}

#[tokio::test]
async fn stored_tokens_highlight_as_a_fresh_analysis_does() {
    let (dir_on, dir_off) = (TempDir::new().unwrap(), TempDir::new().unwrap());
    let stored = engine_with(&dir_on, true).await;
    let analyzed = engine_with(&dir_off, false).await;
    assert_same_highlights(&stored, &analyzed).await;
}

/// A merge copies the records of its source segments, so the merged
/// segment highlights from stored tokens too.
#[tokio::test]
async fn a_merge_keeps_the_stored_tokens() {
    let (dir_on, dir_off) = (TempDir::new().unwrap(), TempDir::new().unwrap());
    let stored = engine_with(&dir_on, true).await;
    let analyzed = engine_with(&dir_off, false).await;
    stored.lexical.optimize().unwrap();
    analyzed.lexical.optimize().unwrap();
    assert_same_highlights(&stored, &analyzed).await;
}

/// A text longer than `max_analyzed_chars` is analyzed again, cut: its
/// stored tokens cover the whole text. Every body here is longer than 30
/// bytes.
#[tokio::test]
async fn a_text_past_max_analyzed_chars_is_analyzed_again() {
    let (dir_on, dir_off) = (TempDir::new().unwrap(), TempDir::new().unwrap());
    let stored = engine_with(&dir_on, true).await;
    let analyzed = engine_with(&dir_off, false).await;
    let config = || HighlightConfig {
        max_analyzed_chars: 30,
        ..HighlightConfig::default()
    };
    let before = test_hooks::highlighted_from_stored_tokens();
    let from_tokens = highlights_of(&stored, "body:rust", &["body"], false, config()).await;
    assert_eq!(test_hooks::highlighted_from_stored_tokens(), before);
    let fresh = highlights_of(&analyzed, "body:rust", &["body"], false, config()).await;
    assert_eq!(from_tokens, fresh);
}

/// The internal id of `external_id`'s live document.
fn internal_id(engine: &Engine, external_id: &str) -> u64 {
    engine
        .log
        .find_by_external_id(external_id)
        .unwrap()
        .unwrap()
}

fn has_tokens(engine: &Engine, field: &str, doc_id: u64) -> bool {
    let lookup = engine
        .lexical
        .highlight_tokens_batch(field, &[doc_id])
        .unwrap();
    matches!(lookup[..], [HighlightTokensLookup::Tokens(_)])
}

/// A deleted or replaced document answers no stored tokens, so a hit that
/// a commit removed after the search ranked it is analyzed again from its
/// pinned text; the live copy answers.
#[tokio::test]
async fn a_deleted_or_replaced_document_has_no_stored_tokens() {
    let dir = TempDir::new().unwrap();
    let engine = engine_with(&dir, true).await;
    let (d0, d1) = (internal_id(&engine, "d0"), internal_id(&engine, "d1"));
    assert!(has_tokens(&engine, "body", d0));
    assert!(has_tokens(&engine, "body", d1));

    engine.delete_documents("d0").await.unwrap();
    engine
        .put_document(
            "d1",
            Document::builder().add_field("body", "rust anew").build(),
        )
        .await
        .unwrap();
    engine.commit().await.unwrap();
    assert!(!has_tokens(&engine, "body", d0), "deleted");
    assert!(!has_tokens(&engine, "body", d1), "the replaced copy");
    assert!(has_tokens(&engine, "body", internal_id(&engine, "d1")));
}

/// Turning `highlight_offsets` on rebuilds the field with its tokens;
/// turning it off stops reading them, and the next merge drops them.
#[tokio::test]
async fn turning_the_option_on_rebuilds_the_tokens_and_off_drops_them() {
    let (dir_on, dir_off) = (TempDir::new().unwrap(), TempDir::new().unwrap());
    let engine = engine_with(&dir_on, false).await;
    let analyzed = engine_with(&dir_off, false).await;
    let body = |highlight_offsets: bool| {
        schema::FieldOption::Text(TextOption::default().highlight_offsets(highlight_offsets))
    };
    let d4 = internal_id(&engine, "d4");
    assert!(!has_tokens(&engine, "body", d4));

    engine
        .update_field(
            "body",
            body(true),
            UpdateFieldOptions {
                reindex: true,
                ..UpdateFieldOptions::default()
            },
        )
        .await
        .unwrap();
    assert!(has_tokens(&engine, "body", d4), "rebuilt with tokens");
    let before = test_hooks::highlighted_from_stored_tokens();
    let from_tokens = highlights_of(
        &engine,
        "body:rust",
        &["body"],
        false,
        HighlightConfig::default(),
    )
    .await;
    assert!(test_hooks::highlighted_from_stored_tokens() > before);
    let fresh = highlights_of(
        &analyzed,
        "body:rust",
        &["body"],
        false,
        HighlightConfig::default(),
    )
    .await;
    assert_eq!(from_tokens, fresh);

    engine
        .update_field("body", body(false), UpdateFieldOptions::default())
        .await
        .unwrap();
    let before = test_hooks::highlighted_from_stored_tokens();
    let after_off = highlights_of(
        &engine,
        "body:rust",
        &["body"],
        false,
        HighlightConfig::default(),
    )
    .await;
    assert_eq!(
        test_hooks::highlighted_from_stored_tokens(),
        before,
        "off: analyzed again"
    );
    assert_eq!(after_off, fresh);
    assert!(has_tokens(&engine, "body", d4), "kept until a merge");
    engine.lexical.optimize().unwrap();
    assert!(!has_tokens(&engine, "body", d4), "the merge dropped them");
}
