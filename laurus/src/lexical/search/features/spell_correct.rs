//! Spell-corrected search: a lexical search that, when its query finds too
//! few documents, suggests corrections for the query's words from the
//! index's own terms and searches the corrected query (Issue #598).
//!
//! It follows Solr's spell-check component with collation:
//!
//! 1. The query is searched as written.
//! 2. If it finds fewer documents than [`SpellCorrectStrategy`] asks for
//!    (the role of Solr's `spellcheck.maxResultsForSuggest`), each word of
//!    the query is analyzed as the query parser analyzes it, and
//!    [`DirectSpellChecker`] suggests corrections for each token from the
//!    terms of its field (Solr's `DirectSolrSpellChecker`), all from one
//!    snapshot of the index.
//! 3. The best suggestion of each token replaces the token in the query
//!    string, giving one collation (Solr's `spellcheck.collate` with
//!    `spellcheck.maxCollations` 1).
//! 4. The collation is searched once, and kept only if it finds documents
//!    (`spellcheck.maxCollationTries` 1). It then becomes the "did you mean"
//!    suggestion, or, with [`SpellCorrectedSearchConfig::retry_with_correction`],
//!    the search whose results are returned.

use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::lexical::query::parser::{LexicalQueryParser, SpellingToken, reads_as_plain_term};
use crate::lexical::query::{LexicalSearchResults, Query};
use crate::lexical::search::searcher::{LexicalSearchRequest, TrackTotalHits};
use crate::lexical::store::LexicalStore;
use crate::spelling::{DirectSpellChecker, SuggestMode, SuggestWord};

/// The value of a search's total, 0 when it counted none (Issue #1472).
fn total_value(results: &LexicalSearchResults) -> u64 {
    results.total_hits.map_or(0, |total| total.value)
}

/// The suggestions for one token of a text: a query, as Solr reports them
/// per token, or the text of an [`Engine::suggest`] request, as
/// Elasticsearch's term suggester reports them.
///
/// [`Engine::suggest`]: crate::Engine::suggest
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TermSuggestions {
    /// The field whose terms the token was checked against.
    pub field: String,
    /// The token, as analyzed.
    pub token: String,
    /// The byte offset in the text where the token starts, in UTF-8, as
    /// the analyzer gives it
    /// ([`Token::start_offset`](crate::analysis::token::Token::start_offset)).
    /// Past a char filter that changes the text's length, it need not fall
    /// on a character boundary.
    pub start_offset: usize,
    /// The byte offset in the text where the token ends, likewise.
    pub end_offset: usize,
    /// The suggested words, best first; none if the token needs no
    /// correction or has none. In a spell-corrected search in
    /// [`SuggestMode::Always`], a token the index holds is its own first
    /// word, as in Solr; [`Engine::suggest`](crate::Engine::suggest) never
    /// suggests the token itself.
    pub words: Vec<SuggestWord>,
}

/// Search results with spelling correction information.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpellCorrectedSearchResults {
    /// The results: those of the collation if [`Self::used_correction`],
    /// else those of the query as written.
    pub results: LexicalSearchResults,
    /// The suggestions for each token of the query that was checked, in the
    /// order of the query string. Empty when no correction was asked for.
    pub suggestions: Vec<TermSuggestions>,
    /// The query with each token replaced by its best suggestion, if that
    /// changed the query and the changed query finds documents.
    pub collation: Option<String>,
    /// Whether [`Self::results`] are those of the collation.
    pub used_correction: bool,
    /// The collation, to show as "did you mean", when the results are those
    /// of the query as written and
    /// [`SpellCorrectedSearchConfig::show_did_you_mean`] is set.
    pub did_you_mean: Option<String>,
}

impl SpellCorrectedSearchResults {
    /// Results of the query as written, with no correction.
    pub fn new(results: LexicalSearchResults) -> Self {
        SpellCorrectedSearchResults {
            results,
            suggestions: Vec::new(),
            collation: None,
            used_correction: false,
            did_you_mean: None,
        }
    }

    /// Whether any token of the query has a suggestion.
    pub fn has_suggestions(&self) -> bool {
        self.suggestions.iter().any(|s| !s.words.is_empty())
    }
}

/// Strategy controlling when [`SpellCorrectedSearchEngine`] asks for
/// suggestions (#411), the role of Solr's `spellcheck.maxResultsForSuggest`.
///
/// Asking costs a walk of the terms near each word of the query, then a
/// search of the corrected query; for queries that already return plenty
/// of hits the work is wasted. The default `OnLowResults { threshold: 10 }`
/// asks only when the original search returns fewer than 10 hits. (Solr
/// asks when the query finds at most `maxResultsForSuggest` documents, so
/// `OnLowResults { threshold: n }` is its `n − 1`; and with the parameter
/// unset, Solr always asks.)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SpellCorrectStrategy {
    /// Always ask for suggestions.
    Always,
    /// Ask for suggestions only when the original search returned fewer
    /// than `threshold` hits. The default strategy.
    OnLowResults { threshold: u64 },
    /// Never ask for suggestions.
    Never,
}

impl Default for SpellCorrectStrategy {
    fn default() -> Self {
        // Skip suggestions for any query that already returns at least 10
        // hits — the typo-free common case in production workloads.
        SpellCorrectStrategy::OnLowResults { threshold: 10 }
    }
}

/// Configuration for spell-corrected search.
#[derive(Debug, Clone)]
pub struct SpellCorrectedSearchConfig {
    /// Whether to correct spelling at all.
    pub enabled: bool,
    /// How suggestions are chosen. The tokens passed to it are already
    /// analyzed, so it is used with lowercasing off, as Elasticsearch's term
    /// suggester does.
    pub checker: DirectSpellChecker,
    /// When a token gets suggestions. The default,
    /// [`SuggestMode::WhenNotInIndex`], is Solr's and Elasticsearch's;
    /// [`SuggestMode::MorePopular`] also corrects a misspelling that some
    /// documents hold.
    pub suggest_mode: SuggestMode,
    /// The most suggestions reported per token (Solr's `spellcheck.count`).
    /// The default is 1. The collation uses the best of them.
    pub suggestion_count: usize,
    /// Whether to return the collation's results when the query as written
    /// finds fewer than [`Self::min_results_for_suggestions`] documents.
    pub retry_with_correction: bool,
    /// How many documents the query as written must find for its results
    /// to be kept over the collation's.
    pub min_results_for_suggestions: usize,
    /// Whether to report the collation as "did you mean" when the results
    /// are those of the query as written.
    pub show_did_you_mean: bool,
    /// When to ask for suggestions (#411). Defaults to
    /// `OnLowResults { threshold: 10 }`.
    pub strategy: SpellCorrectStrategy,
}

impl Default for SpellCorrectedSearchConfig {
    fn default() -> Self {
        SpellCorrectedSearchConfig {
            enabled: true,
            checker: DirectSpellChecker::default(),
            suggest_mode: SuggestMode::WhenNotInIndex,
            suggestion_count: 1,
            retry_with_correction: true,
            min_results_for_suggestions: 2,
            show_did_you_mean: true,
            strategy: SpellCorrectStrategy::default(),
        }
    }
}

/// A lexical search that corrects the spelling of its query from the
/// index's own terms (see the [module documentation](self)).
///
/// # Example
///
/// ```
/// use std::sync::Arc;
///
/// use laurus::Document;
/// use laurus::lexical::search::features::spell_correct::SpellCorrectedSearchEngine;
/// use laurus::lexical::store::LexicalStore;
/// use laurus::lexical::store::config::LexicalIndexConfig;
/// use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};
///
/// let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
/// let store = LexicalStore::new(storage, LexicalIndexConfig::default())?;
/// for (id, title) in [(1, "search engine"), (2, "search index")] {
///     store.upsert_document(id, Document::builder().add_text("title", title).build())?;
/// }
/// store.commit()?;
///
/// let engine = SpellCorrectedSearchEngine::new(store);
/// let results = engine.search_with_correction("serch engne", "title")?;
/// assert_eq!(results.collation.as_deref(), Some("search engine"));
/// assert!(results.used_correction);
/// assert_eq!(results.results.hits.len(), 2);
/// # Ok::<(), laurus::LaurusError>(())
/// ```
pub struct SpellCorrectedSearchEngine {
    /// The store searched and corrected against.
    engine: LexicalStore,
    /// Spell correction configuration.
    config: SpellCorrectedSearchConfig,
}

impl SpellCorrectedSearchEngine {
    /// Create a spell-corrected search over `engine` with the default
    /// configuration.
    pub fn new(engine: LexicalStore) -> Self {
        Self::with_config(engine, SpellCorrectedSearchConfig::default())
    }

    /// Create a spell-corrected search over `engine` with `config`.
    pub fn with_config(engine: LexicalStore, config: SpellCorrectedSearchConfig) -> Self {
        SpellCorrectedSearchEngine { engine, config }
    }

    /// Get the underlying search engine.
    pub fn engine(&self) -> &LexicalStore {
        &self.engine
    }

    /// Get mutable access to the underlying search engine.
    pub fn engine_mut(&mut self) -> &mut LexicalStore {
        &mut self.engine
    }

    /// The spell correction configuration.
    pub fn spell_config(&self) -> &SpellCorrectedSearchConfig {
        &self.config
    }

    /// Replace the spell correction configuration.
    pub fn set_spell_config(&mut self, config: SpellCorrectedSearchConfig) {
        self.config = config;
    }

    /// Search `query_str`, in the syntax of [`LexicalQueryParser::parse`],
    /// correcting its spelling.
    ///
    /// The plain terms and phrases of the query are checked, each in its
    /// field, a term with no field in `default_field`; a term under a `-` or
    /// `NOT` is not, nor a fuzzy, wildcard, range or geo value, nor a term or
    /// phrase with an escape.
    ///
    /// # Errors
    ///
    /// Returns an error if the query cannot be parsed, or a search or a
    /// terms dictionary cannot be read.
    pub fn search_with_correction(
        &self,
        query_str: &str,
        default_field: &str,
    ) -> Result<SpellCorrectedSearchResults> {
        let parser =
            LexicalQueryParser::new(self.engine.analyzer()?).with_default_field(default_field);
        self.search_corrected(
            query_str,
            |query: &str| parser.parse(query),
            || parser.spelling_tokens(query_str),
        )
    }

    /// Search `query_str` in `field`, as [`LexicalQueryParser::parse_field`]
    /// reads it, correcting its spelling.
    ///
    /// # Errors
    ///
    /// Returns an error if the query cannot be parsed, or a search or a
    /// terms dictionary cannot be read.
    pub fn search_field_with_correction(
        &self,
        field: &str,
        query_str: &str,
    ) -> Result<SpellCorrectedSearchResults> {
        let parser = LexicalQueryParser::new(self.engine.analyzer()?);
        self.search_corrected(
            query_str,
            |query: &str| parser.parse_field(field, query),
            || parser.field_spelling_tokens(field, query_str),
        )
    }

    /// The flow of the [module documentation](self): `parse` reads a query
    /// string, `tokens` gives the tokens of `query_str` to check.
    fn search_corrected(
        &self,
        query_str: &str,
        parse: impl Fn(&str) -> Result<Box<dyn Query>>,
        tokens: impl FnOnce() -> Result<Vec<SpellingToken>>,
    ) -> Result<SpellCorrectedSearchResults> {
        if !self.config.enabled {
            let results = self
                .engine
                .search(LexicalSearchRequest::new(parse(query_str)?))?;
            return Ok(SpellCorrectedSearchResults::new(results));
        }

        // The original query first, so that the strategy can decide whether
        // suggestions are worth asking for (#411).
        let original = self.engine.search(
            LexicalSearchRequest::new(parse(query_str)?).track_total_hits(self.track_total_hits()),
        )?;
        let total = total_value(&original);
        let mut results = SpellCorrectedSearchResults::new(original);
        if !self.should_suggest(total) {
            return Ok(results);
        }

        let tokens = tokens()?;
        results.suggestions = self.suggest(&tokens)?;
        let Some(collation) = collate(query_str, &tokens, &results.suggestions) else {
            return Ok(results);
        };
        // Solr's `maxCollationTries` 1: the collation is kept only if it
        // finds documents. One that the grammar cannot read is dropped, and
        // so is one whose search fails, as Solr logs and drops it: the search
        // as written has succeeded.
        let Ok(query) = parse(&collation) else {
            return Ok(results);
        };
        let corrected = match self.engine.search(LexicalSearchRequest::new(query)) {
            Ok(corrected) => corrected,
            Err(err) => {
                log::warn!("searching the spelling collation {collation:?} failed: {err}");
                return Ok(results);
            }
        };
        if corrected.hits.is_empty() {
            return Ok(results);
        }
        if self.config.retry_with_correction
            && total < self.config.min_results_for_suggestions as u64
        {
            results.results = corrected;
            results.used_correction = true;
        } else if self.config.show_did_you_mean {
            results.did_you_mean = Some(collation.clone());
        }
        results.collation = Some(collation);
        Ok(results)
    }

    /// The suggestions for each of `tokens`, all from one snapshot.
    ///
    /// In [`SuggestMode::Always`], a token that the index holds is its own
    /// first suggestion, as Solr's `DirectSolrSpellChecker` makes it with
    /// `spellcheck.alternativeTermCount`, so that the collation keeps a
    /// correctly spelled word. Its score is 1, a word's score against
    /// itself (Solr leaves it unset).
    fn suggest(&self, tokens: &[SpellingToken]) -> Result<Vec<TermSuggestions>> {
        let checker = self.config.checker.clone().with_lower_case_terms(false);
        let mode = self.config.suggest_mode;
        let count = self.config.suggestion_count;
        let words = self.engine.with_index_reader(|reader| {
            tokens
                .iter()
                .map(|token| {
                    let mut words =
                        checker.suggest_similar(reader, &token.field, &token.text, count, mode)?;
                    if mode == SuggestMode::Always {
                        let freq = reader.term_doc_freq(&token.field, &token.text)?;
                        if freq > 0 && !words.iter().any(|word| word.string == token.text) {
                            let own = SuggestWord {
                                string: token.text.clone(),
                                score: 1.0,
                                freq,
                            };
                            words.insert(0, own);
                        }
                    }
                    Ok(words)
                })
                .collect::<Result<Vec<_>>>()
        })?;
        let mut words = words.unwrap_or_default().into_iter();
        Ok(tokens
            .iter()
            .map(|token| TermSuggestions {
                field: token.field.clone(),
                token: token.text.clone(),
                start_offset: token.start,
                end_offset: token.end,
                words: words.next().unwrap_or_default(),
            })
            .collect())
    }

    /// How many matches the original query must count for the two
    /// decisions on its hit count (Issue #1472): the larger of the
    /// [`SpellCorrectStrategy::OnLowResults`] threshold and, with
    /// `retry_with_correction`, `min_results_for_suggestions`. Counted
    /// exactly up to it, a total below either is exact, and one that
    /// reaches it compares as not below either. Without either decision,
    /// no total is counted.
    fn track_total_hits(&self) -> TrackTotalHits {
        let on_low = match self.config.strategy {
            SpellCorrectStrategy::OnLowResults { threshold } => threshold,
            _ => 0,
        };
        let retry = if self.config.retry_with_correction {
            self.config.min_results_for_suggestions as u64
        } else {
            0
        };
        match on_low.max(retry) {
            0 => TrackTotalHits::Disabled,
            n => TrackTotalHits::UpTo(n),
        }
    }

    /// Whether to ask for suggestions, by the configured
    /// [`SpellCorrectStrategy`] and the original query's hit count (#411).
    fn should_suggest(&self, original_total_hits: u64) -> bool {
        match self.config.strategy {
            SpellCorrectStrategy::Always => true,
            SpellCorrectStrategy::Never => false,
            SpellCorrectStrategy::OnLowResults { threshold } => original_total_hits < threshold,
        }
    }
}

/// `query_str` with each token replaced by its best suggestion (Solr's
/// collation), or `None` if that leaves the query as it is.
///
/// A token stacked on the one before it (position increment 0, such as a
/// synonym) is skipped, as Solr's collator skips it, and so is any token
/// over text an earlier token covers. A token whose best suggestion is the
/// token itself is kept. A suggestion is put in only where the grammar
/// reads it as the same kind of text: in a phrase, one without a quote or a
/// backslash; in a plain term, a plain term with no escape that does not
/// start with `-` (which would prohibit the clause) and is not an operator.
fn collate(
    query_str: &str,
    tokens: &[SpellingToken],
    suggestions: &[TermSuggestions],
) -> Option<String> {
    let mut collation = String::with_capacity(query_str.len());
    let mut at = 0;
    let mut covered = 0;
    for (token, suggestion) in tokens.iter().zip(suggestions) {
        if token.position_increment == 0 || token.start < covered {
            continue;
        }
        covered = token.end;
        let Some(best) = suggestion.words.first() else {
            continue;
        };
        if best.string == token.text || !fits(&best.string, token.in_phrase) {
            continue;
        }
        collation.push_str(&query_str[at..token.start]);
        collation.push_str(&best.string);
        at = token.end;
    }
    collation.push_str(&query_str[at..]);
    (collation != query_str).then_some(collation)
}

/// Whether `word` reads as the same kind of text where a token stood
/// ([`collate`]).
fn fits(word: &str, in_phrase: bool) -> bool {
    if in_phrase {
        return !word.contains(['"', '\\']);
    }
    reads_as_plain_term(word) && !word.starts_with('-') && !matches!(word, "AND" | "OR" | "NOT")
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::data::Document;
    use crate::lexical::store::config::LexicalIndexConfig;
    use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

    /// A store whose documents hold `(body, title)` pairs, committed.
    fn store(docs: &[(&str, &str)]) -> LexicalStore {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        for (id, (body, title)) in (1..).zip(docs) {
            let doc = Document::builder()
                .add_text("body", *body)
                .add_text("title", *title)
                .build();
            store.upsert_document(id, doc).unwrap();
        }
        store.commit().unwrap();
        store
    }

    fn engine() -> SpellCorrectedSearchEngine {
        SpellCorrectedSearchEngine::new(store(&[
            ("hello world", "greeting"),
            ("hello there", "greeting"),
            ("world peace", "politics"),
        ]))
    }

    fn words(results: &SpellCorrectedSearchResults) -> Vec<(String, Option<String>)> {
        results
            .suggestions
            .iter()
            .map(|s| (s.token.clone(), s.words.first().map(|w| w.string.clone())))
            .collect()
    }

    /// `should_suggest` must honour each [`SpellCorrectStrategy`] (#411).
    #[test]
    fn strategy_gates_the_suggestions() {
        let mut wrapper = engine();

        wrapper.config.strategy = SpellCorrectStrategy::Always;
        assert!(wrapper.should_suggest(0));
        assert!(wrapper.should_suggest(1_000_000));

        wrapper.config.strategy = SpellCorrectStrategy::Never;
        assert!(!wrapper.should_suggest(0));
        assert!(!wrapper.should_suggest(1_000_000));

        wrapper.config.strategy = SpellCorrectStrategy::OnLowResults { threshold: 10 };
        assert!(wrapper.should_suggest(0)); // below threshold
        assert!(wrapper.should_suggest(9));
        assert!(!wrapper.should_suggest(10)); // at threshold (exclusive)
        assert!(!wrapper.should_suggest(50));
    }

    /// Issue #1472: the gate counts the original query's matches exactly up
    /// to its threshold. Before, it read a top-10 search's count, which
    /// block-max pruning keeps far below the number of matches, so a query
    /// with many matches looked like one with few and was corrected.
    #[test]
    fn the_low_results_gate_counts_the_matches_up_to_its_threshold() {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let engine = LexicalStore::new(storage, LexicalIndexConfig::default()).unwrap();
        // 128 short documents with `alpha` four times, then 1,000 long ones
        // with it once: a top-10 search prunes the later blocks. One more
        // holds `hello`, the correction of `helo`.
        let filler: String = (0..40).map(|i| format!(" filler{i}")).collect();
        for i in 0..1_128u64 {
            let body = if i < 128 {
                "alpha alpha alpha alpha".to_string()
            } else {
                format!("alpha{filler}")
            };
            engine
                .upsert_document(i, Document::builder().add_text("body", body).build())
                .unwrap();
        }
        engine
            .upsert_document(2_000, Document::builder().add_text("body", "hello").build())
            .unwrap();
        engine.commit().unwrap();
        let mut spell_engine = SpellCorrectedSearchEngine::new(engine);
        spell_engine.config.retry_with_correction = false;
        // `helo` matches nothing and has a correction; `alpha` matches 1,128
        // documents.
        let mut suggested = |threshold: u64| {
            spell_engine.config.strategy = SpellCorrectStrategy::OnLowResults { threshold };
            spell_engine
                .search_with_correction("alpha helo", "body")
                .unwrap()
                .has_suggestions()
        };
        // Control: more than the matches, so suggestions are asked for.
        assert!(suggested(5_000), "nothing is suggested for `helo`");
        // Fewer than the matches: none.
        assert!(!suggested(500));
    }

    #[test]
    fn default_strategy_is_on_low_results_threshold_10() {
        let cfg = SpellCorrectedSearchConfig::default();
        assert_eq!(
            cfg.strategy,
            SpellCorrectStrategy::OnLowResults { threshold: 10 }
        );
        assert_eq!(cfg.suggest_mode, SuggestMode::WhenNotInIndex);
        assert_eq!(cfg.suggestion_count, 1);
    }

    #[test]
    fn a_disabled_search_corrects_nothing() {
        let mut wrapper = engine();
        wrapper.config.enabled = false;
        let results = wrapper.search_with_correction("helo", "body").unwrap();
        assert!(results.results.hits.is_empty());
        assert!(results.suggestions.is_empty());
        assert_eq!(results.collation, None);
        assert!(!results.used_correction);
    }

    /// A query that finds too few documents is searched again corrected, the
    /// tokens' places in the query string reported, its capitals replaced.
    #[test]
    fn a_query_that_finds_too_few_documents_is_corrected_and_searched_again() {
        let results = engine()
            .search_with_correction("Helo wrld", "body")
            .unwrap();
        assert_eq!(
            words(&results),
            [
                ("helo".to_string(), Some("hello".to_string())),
                ("wrld".to_string(), Some("world".to_string())),
            ]
        );
        assert_eq!(
            (
                results.suggestions[0].start_offset,
                results.suggestions[0].end_offset
            ),
            (0, 4)
        );
        assert_eq!(
            (
                results.suggestions[1].start_offset,
                results.suggestions[1].end_offset
            ),
            (5, 9)
        );
        assert_eq!(results.collation.as_deref(), Some("hello world"));
        assert!(results.used_correction);
        assert_eq!(results.results.hits.len(), 3);
        assert_eq!(results.did_you_mean, None);
    }

    /// Without retrying, the collation is the "did you mean" and the results
    /// are those of the query as written.
    #[test]
    fn without_retrying_the_collation_is_did_you_mean() {
        let mut wrapper = engine();
        wrapper.config.retry_with_correction = false;
        let results = wrapper.search_with_correction("helo", "body").unwrap();
        assert!(results.results.hits.is_empty());
        assert!(!results.used_correction);
        assert_eq!(results.did_you_mean.as_deref(), Some("hello"));
        assert_eq!(results.collation.as_deref(), Some("hello"));
    }

    /// A collation that finds nothing is not reported (Solr's
    /// `maxCollationTries`): "hello" and "peace" are in no document together.
    #[test]
    fn a_collation_that_finds_nothing_is_dropped() {
        let results = engine()
            .search_with_correction("+helo +peaec", "body")
            .unwrap();
        assert!(results.has_suggestions());
        assert_eq!(results.collation, None);
        assert_eq!(results.did_you_mean, None);
        assert!(!results.used_correction);
        assert!(results.results.hits.is_empty());
    }

    /// A prohibited word is not checked, nor a fuzzy or wildcard one; a
    /// word the index holds gets no suggestion.
    #[test]
    fn only_the_words_a_search_looks_for_are_checked() {
        let results = engine()
            .search_with_correction("world -helo", "body")
            .unwrap();
        assert_eq!(words(&results), [("world".to_string(), None)]);
        assert_eq!(results.collation, None);

        let results = engine()
            .search_with_correction("helo~1 wrl*", "body")
            .unwrap();
        assert!(results.suggestions.is_empty());
    }

    /// A field's term is checked in that field, and a phrase's words are
    /// replaced inside its quotes.
    #[test]
    fn fields_and_phrases_are_corrected_in_place() {
        let results = engine()
            .search_with_correction("title:greting", "body")
            .unwrap();
        assert_eq!(results.suggestions[0].field, "title");
        assert_eq!(results.collation.as_deref(), Some("title:greeting"));
        assert!(results.used_correction);

        let results = engine()
            .search_with_correction("\"helo wrld\"^2", "body")
            .unwrap();
        assert_eq!(results.collation.as_deref(), Some("\"hello world\"^2"));
        assert_eq!(results.results.hits.len(), 1);
    }

    #[test]
    fn a_field_search_is_corrected_as_one_value() {
        let results = engine()
            .search_field_with_correction("body", "helo wrld")
            .unwrap();
        assert_eq!(results.collation.as_deref(), Some("hello world"));
        assert!(results.used_correction);
        // The phrase "hello world" is in one document.
        assert_eq!(results.results.hits.len(), 1);
    }

    /// `MorePopular` corrects a misspelling that a document holds.
    #[test]
    fn more_popular_corrects_a_misspelling_the_index_holds() {
        let mut wrapper = SpellCorrectedSearchEngine::new(store(&[
            ("hello world", "a"),
            ("hello there", "a"),
            ("helo typo", "a"),
        ]));
        wrapper.config.retry_with_correction = false;
        let results = wrapper.search_with_correction("helo", "body").unwrap();
        assert!(!results.has_suggestions());

        wrapper.config.suggest_mode = SuggestMode::MorePopular;
        let results = wrapper.search_with_correction("helo", "body").unwrap();
        assert_eq!(results.did_you_mean.as_deref(), Some("hello"));
    }

    /// The tokens are checked as the field's analyzer leaves them, not
    /// lowercased again, as Elasticsearch's term suggester does: a field
    /// that keeps capitals gets suggestions with capitals.
    #[test]
    fn the_tokens_are_checked_as_analyzed() {
        use crate::analysis::analyzer::keyword::KeywordAnalyzer;
        use crate::lexical::index::config::InvertedIndexConfig;

        let config = InvertedIndexConfig {
            analyzer: Arc::new(KeywordAnalyzer::new()),
            ..Default::default()
        };
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let store = LexicalStore::new(storage, LexicalIndexConfig::Inverted(config)).unwrap();
        store
            .upsert_document(1, Document::builder().add_text("name", "Hello").build())
            .unwrap();
        store.commit().unwrap();
        let wrapper = SpellCorrectedSearchEngine::new(store);
        let results = wrapper.search_with_correction("Helo", "name").unwrap();
        assert_eq!(
            words(&results),
            [("Helo".to_string(), Some("Hello".to_string()))]
        );
        assert_eq!(results.collation.as_deref(), Some("Hello"));
    }

    fn token(start: usize, end: usize, in_phrase: bool) -> SpellingToken {
        SpellingToken {
            field: "body".to_string(),
            text: String::new(),
            start,
            end,
            in_phrase,
            position_increment: 1,
        }
    }

    /// A token stacked on the one before it, as a synonym is.
    fn stacked(start: usize, end: usize) -> SpellingToken {
        SpellingToken {
            position_increment: 0,
            ..token(start, end, false)
        }
    }

    fn suggestion(word: Option<&str>) -> TermSuggestions {
        TermSuggestions {
            field: "body".to_string(),
            token: String::new(),
            start_offset: 0,
            end_offset: 0,
            words: word
                .map(|w| SuggestWord {
                    string: w.to_string(),
                    score: 0.75,
                    freq: 1,
                })
                .into_iter()
                .collect(),
        }
    }

    /// A suggestion that the grammar would read as something else is left
    /// out of the collation, and of two tokens over the same text only the
    /// first is replaced.
    #[test]
    fn the_collation_keeps_the_query_readable() {
        let query = "abcd efgh";
        let first = [token(0, 4, false), token(5, 9, false)];
        // A Devanagari vowel sign is alphabetic but not a letter of the
        // grammar (`LETTER`), so the grammar cannot read "कि" as a term.
        for bad in ["a:b", "-ab", "AND", "a b", "", "कि"] {
            assert_eq!(
                collate(query, &first, &[suggestion(Some(bad)), suggestion(None)]),
                None,
                "{bad:?}"
            );
        }
        assert_eq!(
            collate(
                query,
                &first,
                &[suggestion(Some("ab-c'd")), suggestion(None)]
            )
            .as_deref(),
            Some("ab-c'd efgh")
        );
        // In a phrase, anything but a quote or a backslash.
        let phrase = [token(1, 5, true)];
        assert_eq!(
            collate("\"abcd\"", &phrase, &[suggestion(Some("a:b c"))]).as_deref(),
            Some("\"a:b c\"")
        );
        assert_eq!(
            collate("\"abcd\"", &phrase, &[suggestion(Some("a\"b"))]),
            None
        );
        // A synonym stacked on a token is never put in, whether or not the
        // token itself has a suggestion, as Solr's collator skips it.
        let synonyms = [token(0, 4, false), stacked(0, 4)];
        assert_eq!(
            collate(
                "abcd",
                &synonyms,
                &[suggestion(Some("abce")), suggestion(Some("abcf"))]
            )
            .as_deref(),
            Some("abce")
        );
        assert_eq!(
            collate(
                "abcd",
                &synonyms,
                &[suggestion(None), suggestion(Some("abcf"))]
            ),
            None
        );
        // A stacked token is skipped even where its offsets do not overlap
        // the token before it.
        assert_eq!(
            collate(
                "abcd efgh",
                &[token(0, 4, false), stacked(5, 9)],
                &[suggestion(None), suggestion(Some("xy"))]
            ),
            None
        );
        // Nor is a token over text an earlier token covers.
        let overlapping = [token(0, 4, false), token(2, 4, false)];
        assert_eq!(
            collate(
                "abcd",
                &overlapping,
                &[suggestion(None), suggestion(Some("xy"))]
            ),
            None
        );
        // A token whose best suggestion is itself is kept, and a collation
        // that leaves the query as it is is none.
        let mut own = token(0, 4, false);
        own.text = "abcd".to_string();
        assert_eq!(collate("abcd", &[own], &[suggestion(Some("abcd"))]), None);
    }

    /// The query's results are kept when it finds
    /// `min_results_for_suggestions` documents, and the collation is then
    /// the "did you mean"; without `show_did_you_mean`, it is not.
    #[test]
    fn enough_results_are_kept_and_the_collation_shown_if_asked() {
        let mut wrapper = SpellCorrectedSearchEngine::new(store(&[
            ("hello world", "a"),
            ("hello there", "a"),
            ("hello again", "a"),
            ("helo typo", "a"),
            ("helo again", "a"),
        ]));
        wrapper.config.suggest_mode = SuggestMode::MorePopular;
        // "helo" is in 2 of 5 documents, more than the default 1% allows.
        wrapper.config.checker = DirectSpellChecker::default()
            .with_max_query_frequency(0.5)
            .unwrap();
        // "helo" is in 2 documents, "hello" in 3: 2 is not below 2.
        let results = wrapper.search_with_correction("helo", "body").unwrap();
        assert_eq!(results.results.hits.len(), 2);
        assert!(!results.used_correction);
        assert_eq!(results.collation.as_deref(), Some("hello"));
        assert_eq!(results.did_you_mean.as_deref(), Some("hello"));

        wrapper.config.show_did_you_mean = false;
        let results = wrapper.search_with_correction("helo", "body").unwrap();
        assert_eq!(results.collation.as_deref(), Some("hello"));
        assert_eq!(results.did_you_mean, None);
    }

    /// In `Always`, a word the index holds is its own first suggestion, as
    /// in Solr, so a correctly spelled word is kept; a misspelling is still
    /// corrected.
    #[test]
    fn always_keeps_a_correctly_spelled_word() {
        let mut wrapper = engine();
        wrapper.config.suggest_mode = SuggestMode::Always;
        wrapper.config.suggestion_count = 2;
        let results = wrapper.search_with_correction("hello", "body").unwrap();
        let words: Vec<&str> = results.suggestions[0]
            .words
            .iter()
            .map(|w| w.string.as_str())
            .collect();
        assert_eq!(words.first(), Some(&"hello"));
        assert_eq!(results.collation, None);
        // Written with a capital, the word is still its own suggestion: the
        // query is not rewritten to lower case.
        let results = wrapper.search_with_correction("Hello", "body").unwrap();
        assert_eq!(results.collation, None);

        let results = wrapper.search_with_correction("helo", "body").unwrap();
        assert_eq!(results.collation.as_deref(), Some("hello"));
    }
}
