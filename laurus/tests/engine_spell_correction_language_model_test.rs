//! A search's spell correction with a language model (Issue #2004): the
//! collations are tried in the order of their score by an n-gram model over
//! a field of shingles, instead of Solr's rank.

use laurus::storage::memory::MemoryStorageConfig;
use laurus::{
    CollationLanguageModel, Document, Engine, LaurusError, Schema, SearchRequestBuilder,
    SpellCorrection, StorageConfig, StorageFactory, SuggestMode,
};

/// `body` is the default field; `body_lm` holds the same text with
/// shingles of 2 to 3 words, for the language model, and `body_us` with
/// their words joined by `_`.
const SCHEMA_TOML: &str = r#"
default_fields = ["body"]

[analyzers.shingles]
tokenizer = { type = "regex" }
token_filters = [
    { type = "lowercase" },
    { type = "shingle", min_shingle_size = 2, max_shingle_size = 3 },
]

[analyzers.underscored]
tokenizer = { type = "regex" }
token_filters = [
    { type = "lowercase" },
    { type = "shingle", max_shingle_size = 3, token_separator = "_" },
]

[fields.body.Text]

[fields.body_lm.Text]
analyzer = "shingles"

[fields.body_us.Text]
analyzer = "underscored"

[fields.count.Integer]
"#;

/// An engine over `bodies`, each in `body`, and in `body_lm` too when
/// `with_shingles`, committed.
async fn engine_of(bodies: &[&str], with_shingles: bool) -> Engine {
    let storage =
        StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default())).unwrap();
    let engine = Engine::new(storage, Schema::from_toml(SCHEMA_TOML).unwrap())
        .await
        .unwrap();
    for (id, body) in bodies.iter().enumerate() {
        let mut doc = Document::builder().add_text("body", *body);
        if with_shingles {
            doc = doc.add_text("body_lm", *body).add_text("body_us", *body);
        }
        engine
            .put_document(&id.to_string(), doc.build())
            .await
            .unwrap();
    }
    engine.commit().await.unwrap();
    engine
}

/// The queries of the collations a search of `query` found, with
/// `correction`.
async fn collations(engine: &Engine, query: &str, correction: SpellCorrection) -> Vec<String> {
    let request = SearchRequestBuilder::new()
        .query_dsl(query)
        .spell_correction(correction)
        .build();
    let response = engine.search(request).await.unwrap();
    response
        .spell_correction
        .unwrap()
        .collations
        .into_iter()
        .map(|collation| collation.query)
        .collect()
}

/// "bell" is more frequent than "ball", so the checker suggests it first
/// for "bxll", and Solr's order tries "bell game" first; the language model
/// tries "ball game" first, since the field holds that bigram.
#[tokio::test]
async fn the_language_model_tries_first_the_collation_the_next_word_fits() {
    let engine = engine_of(
        &["ball game", "bell tower", "bell tower", "bell tower"],
        true,
    )
    .await;
    let correction = SpellCorrection::new()
        .num_sug(2)
        .max_collations(2)
        .max_collation_tries(2);
    assert_eq!(
        collations(&engine, "bxll game", correction.clone()).await,
        ["bell game", "ball game"]
    );
    let with_model = correction.language_model(CollationLanguageModel::new("body_lm"));
    assert_eq!(
        collations(&engine, "bxll game", with_model).await,
        ["ball game", "bell game"]
    );
}

/// `max_errors` bounds the words a collation changes: with 1, "bxll gamz"
/// cannot become "ball game", which changes both.
#[tokio::test]
async fn max_errors_bounds_the_words_a_collation_changes() {
    let engine = engine_of(
        &["ball game", "bell tower", "bell tower", "bell tower"],
        true,
    )
    .await;
    let correction = |model: CollationLanguageModel| {
        SpellCorrection::new()
            .num_sug(2)
            .max_collations(2)
            .max_collation_tries(2)
            .language_model(model)
    };
    let every = collations(
        &engine,
        "bxll gamz",
        correction(CollationLanguageModel::new("body_lm")),
    )
    .await;
    assert_eq!(every[0], "ball game");
    let one = collations(
        &engine,
        "bxll gamz",
        correction(CollationLanguageModel::new("body_lm").max_errors(1.0)),
    )
    .await;
    assert!(!one.is_empty());
    assert!(!one.contains(&"ball game".to_string()), "{one:?}");
}

/// The separator joins the n-grams' words as the field's shingle filter
/// does: with `_`, the bigram "ball_game" picks "ball"; with a space, no
/// n-gram is found, and the more frequent "bell" wins.
#[tokio::test]
async fn the_separator_joins_the_n_grams_words() {
    let engine = engine_of(
        &["ball game", "bell tower", "bell tower", "bell tower"],
        true,
    )
    .await;
    let correction = |model: CollationLanguageModel| {
        SpellCorrection::new()
            .num_sug(2)
            .max_collations(2)
            .max_collation_tries(2)
            .language_model(model)
    };
    let joined = collations(
        &engine,
        "bxll game",
        correction(CollationLanguageModel::new("body_us").separator("_")),
    )
    .await;
    assert_eq!(joined[0], "ball game");
    let spaced = collations(
        &engine,
        "bxll game",
        correction(CollationLanguageModel::new("body_us")),
    )
    .await;
    assert_eq!(spaced[0], "bell game");
}

/// The real word error likelihood is the channel score of a word kept as
/// written: in `Always`, "game" is its own suggestion, and "ball game", which
/// keeps it, comes first; with a low likelihood, "bell gate", which changes
/// it, does.
#[tokio::test]
async fn the_real_word_error_likelihood_scores_a_kept_word() {
    let engine = engine_of(
        &["ball game", "bell gate", "bell tower", "bell tower"],
        true,
    )
    .await;
    let correction = |model: CollationLanguageModel| {
        SpellCorrection::new()
            .suggest_mode(SuggestMode::Always)
            .num_sug(2)
            .max_collations(2)
            .max_collation_tries(2)
            .language_model(model)
    };
    let likely = collations(
        &engine,
        "bxll game",
        correction(CollationLanguageModel::new("body_lm")),
    )
    .await;
    assert_eq!(likely[0], "ball game", "{likely:?}");
    let unlikely = collations(
        &engine,
        "bxll game",
        correction(CollationLanguageModel::new("body_lm").real_word_error_likelihood(0.1)),
    )
    .await;
    assert_eq!(unlikely[0], "bell gate", "{unlikely:?}");
}

/// In `Always`, "noble" is its own first suggestion, so Solr's first
/// combination keeps the query as written and uses up the one try; with the
/// language model the query as written uses no try, and "nobel prize" is
/// tried and found.
#[tokio::test]
async fn the_query_as_written_uses_no_try() {
    let engine = engine_of(&["noble warriors", "nobel prize"], true).await;
    let correction = SpellCorrection::new().suggest_mode(SuggestMode::Always);
    assert!(
        collations(&engine, "noble prize", correction.clone())
            .await
            .is_empty()
    );
    let with_model = correction.language_model(CollationLanguageModel::new("body_lm"));
    assert_eq!(
        collations(&engine, "noble prize", with_model).await,
        ["nobel prize"]
    );
}

/// A language model over a field with no terms leaves Solr's order.
#[tokio::test]
async fn a_field_without_terms_leaves_solrs_order() {
    let engine = engine_of(
        &["ball game", "bell tower", "bell tower", "bell tower"],
        false,
    )
    .await;
    let correction = SpellCorrection::new()
        .num_sug(2)
        .max_collations(2)
        .max_collation_tries(2)
        .language_model(CollationLanguageModel::new("body_lm"));
    assert_eq!(
        collations(&engine, "bxll game", correction).await,
        ["bell game", "ball game"]
    );
}

/// The language model's field must be an indexed Text field, and its
/// settings are checked.
#[tokio::test]
async fn a_refused_language_model_is_an_error() {
    let engine = engine_of(&["ball game"], true).await;
    let cases = [
        (CollationLanguageModel::new("missing"), "unknown field"),
        (CollationLanguageModel::new("count"), "not a Text field"),
        (
            CollationLanguageModel::new("body_lm").separator(""),
            "separator",
        ),
    ];
    for (model, expected) in cases {
        let request = SearchRequestBuilder::new()
            .query_dsl("bxll")
            .spell_correction(SpellCorrection::new().language_model(model))
            .build();
        match engine.search(request).await {
            Err(LaurusError::InvalidArgument(reason)) => {
                assert!(
                    reason.starts_with("spell_correction: language_model.")
                        && reason.contains(expected),
                    "{reason}"
                );
            }
            other => panic!("{expected}: {other:?}"),
        }
    }
}
