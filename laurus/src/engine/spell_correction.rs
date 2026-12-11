//! A search's spell correction (Issue #1960): the option of a
//! [`SearchRequest`](super::search::SearchRequest) that asks for it, and the
//! section of the [`SearchResponse`](super::search::SearchResponse) that
//! reports it, in the shape of Solr's spell-check component with collation.
//!
//! When the search finds fewer documents than
//! [`SpellCorrection::suggest_below`], the words of its query string are
//! checked against the terms of their fields, the best suggestion of each
//! replaces the word in the query string (the collation), and the collation
//! is searched once to see whether it finds documents. The search's own
//! results are kept unless it found fewer than
//! [`SpellCorrection::replace_below`], as Solr and Elasticsearch keep them.

use super::Engine;
use super::interrupt::{Interrupt, Site};
use super::search::{SearchQuery, SearchRequest, SearchResponse};
use super::suggest::{CheckerSettings, field_problem};
use crate::error::{LaurusError, Result};
use crate::lexical::query::parser::SpellingToken;
use crate::lexical::search::features::spell_correct::{TermSuggestions, collate, suggest_tokens};
use crate::lexical::search::searcher::{LexicalSearchQuery, TotalHits, TrackTotalHits};
use crate::spelling::{DirectSpellChecker, SuggestMode, SuggestWordComparator};

/// How a search corrects the spelling of its query, when it finds few
/// documents (Issue #1960).
///
/// The settings of the spell checker have the names and defaults of
/// [`SuggestRequest`](super::suggest::SuggestRequest), but for `num_sug`,
/// whose default is Solr's `spellcheck.count`, 1.
///
/// # Example
///
/// ```
/// # tokio_test::block_on(async {
/// use laurus::storage::memory::MemoryStorageConfig;
/// use laurus::{
///     Document, Engine, FieldOption, Schema, SearchRequestBuilder, SpellCorrection,
///     StorageConfig, StorageFactory, TextOption,
/// };
///
/// let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
/// let schema = Schema::builder()
///     .add_field("title", FieldOption::Text(TextOption::default()))
///     .add_default_field("title")
///     .build();
/// let engine = Engine::new(storage, schema).await?;
/// for (id, title) in [("1", "search engine"), ("2", "search index")] {
///     let doc = Document::builder().add_text("title", title).build();
///     engine.put_document(id, doc).await?;
/// }
/// engine.commit().await?;
///
/// let request = SearchRequestBuilder::new()
///     .query_dsl("serch engne")
///     .spell_correction(SpellCorrection::new().replace_below(1))
///     .build();
/// let response = engine.search(request).await?;
/// let correction = response.spell_correction.unwrap();
/// assert_eq!(correction.collation.as_deref(), Some("search engine"));
/// assert!(correction.replaced);
/// assert_eq!(response.results.len(), 2);
/// # Ok::<(), laurus::LaurusError>(())
/// # }).unwrap();
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct SpellCorrection {
    /// The field a word of the query that names none is checked in, an
    /// indexed lexical Text field. `None`, the default, takes the schema's
    /// first default field, the one the query parser searches first.
    pub field: Option<String>,
    /// The search's words get suggestions when its total, as
    /// [`SearchResponse::total_hits`] counts it, is below this (Solr's
    /// `spellcheck.maxResultsForSuggest` plus one). The total of a hybrid
    /// search counts its vector hits too, so a hybrid search whose vector
    /// part finds enough documents gets none. Defaults to 10; `u64::MAX`
    /// always asks, and 0 never does.
    pub suggest_below: u64,
    /// When the search's total is below this and the collation finds
    /// documents, the response's results and total are the collation's.
    /// Defaults to 0: the results are never replaced, as in Solr and
    /// Elasticsearch.
    pub replace_below: u64,
    /// The most suggestions per word, 1 or more. Defaults to 1.
    pub num_sug: usize,
    /// When a word gets suggestions. Defaults to
    /// [`SuggestMode::WhenNotInIndex`].
    pub suggest_mode: SuggestMode,
    /// See [`DirectSpellChecker::max_edits`].
    pub max_edits: u32,
    /// See [`DirectSpellChecker::min_prefix`].
    pub min_prefix: usize,
    /// See [`DirectSpellChecker::max_inspections`]; 1 or more.
    pub max_inspections: usize,
    /// See [`DirectSpellChecker::accuracy`]. Must be finite.
    pub accuracy: f32,
    /// See [`DirectSpellChecker::threshold_frequency`]. Must be finite.
    pub threshold_frequency: f32,
    /// See [`DirectSpellChecker::min_query_length`].
    pub min_query_length: usize,
    /// See [`DirectSpellChecker::max_query_length`]; `None`, the default,
    /// sets no limit.
    pub max_query_length: Option<usize>,
    /// See [`DirectSpellChecker::max_query_frequency`]. Must be finite.
    pub max_query_frequency: f32,
    /// See [`DirectSpellChecker::comparator`].
    pub comparator: SuggestWordComparator,
}

impl Default for SpellCorrection {
    fn default() -> Self {
        Self::new()
    }
}

impl SpellCorrection {
    /// The default correction: suggestions below 10 documents, no results
    /// replaced, one suggestion per word, the checker's defaults.
    pub fn new() -> Self {
        let defaults = DirectSpellChecker::default();
        Self {
            field: None,
            suggest_below: 10,
            replace_below: 0,
            num_sug: 1,
            suggest_mode: SuggestMode::WhenNotInIndex,
            max_edits: defaults.max_edits(),
            min_prefix: defaults.min_prefix(),
            max_inspections: defaults.max_inspections(),
            accuracy: defaults.accuracy(),
            threshold_frequency: defaults.threshold_frequency(),
            min_query_length: defaults.min_query_length(),
            max_query_length: None,
            max_query_frequency: defaults.max_query_frequency(),
            comparator: defaults.comparator(),
        }
    }

    /// Sets [`Self::field`].
    pub fn field(mut self, field: impl Into<String>) -> Self {
        self.field = Some(field.into());
        self
    }

    /// Sets [`Self::suggest_below`].
    pub fn suggest_below(mut self, suggest_below: u64) -> Self {
        self.suggest_below = suggest_below;
        self
    }

    /// Sets [`Self::replace_below`].
    pub fn replace_below(mut self, replace_below: u64) -> Self {
        self.replace_below = replace_below;
        self
    }

    /// Sets [`Self::num_sug`].
    pub fn num_sug(mut self, num_sug: usize) -> Self {
        self.num_sug = num_sug;
        self
    }

    /// Sets [`Self::suggest_mode`].
    pub fn suggest_mode(mut self, suggest_mode: SuggestMode) -> Self {
        self.suggest_mode = suggest_mode;
        self
    }

    /// Sets [`Self::max_edits`].
    pub fn max_edits(mut self, max_edits: u32) -> Self {
        self.max_edits = max_edits;
        self
    }

    /// Sets [`Self::min_prefix`].
    pub fn min_prefix(mut self, min_prefix: usize) -> Self {
        self.min_prefix = min_prefix;
        self
    }

    /// Sets [`Self::max_inspections`].
    pub fn max_inspections(mut self, max_inspections: usize) -> Self {
        self.max_inspections = max_inspections;
        self
    }

    /// Sets [`Self::accuracy`].
    pub fn accuracy(mut self, accuracy: f32) -> Self {
        self.accuracy = accuracy;
        self
    }

    /// Sets [`Self::threshold_frequency`].
    pub fn threshold_frequency(mut self, threshold_frequency: f32) -> Self {
        self.threshold_frequency = threshold_frequency;
        self
    }

    /// Sets [`Self::min_query_length`].
    pub fn min_query_length(mut self, min_query_length: usize) -> Self {
        self.min_query_length = min_query_length;
        self
    }

    /// Sets [`Self::max_query_length`].
    pub fn max_query_length(mut self, max_query_length: usize) -> Self {
        self.max_query_length = Some(max_query_length);
        self
    }

    /// Sets [`Self::max_query_frequency`].
    pub fn max_query_frequency(mut self, max_query_frequency: f32) -> Self {
        self.max_query_frequency = max_query_frequency;
        self
    }

    /// Sets [`Self::comparator`].
    pub fn comparator(mut self, comparator: SuggestWordComparator) -> Self {
        self.comparator = comparator;
        self
    }

    /// The checker, its settings checked as a
    /// [`SuggestRequest`](super::suggest::SuggestRequest)'s are.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`] if `num_sug` or
    /// `max_inspections` is 0, if `accuracy`, `threshold_frequency` or
    /// `max_query_frequency` is not finite, or if a setter of
    /// [`DirectSpellChecker`] refuses its value.
    pub(super) fn checker(&self) -> Result<DirectSpellChecker> {
        if self.num_sug == 0 {
            return Err(invalid("num_sug must be 1 or more, got 0".to_string()));
        }
        CheckerSettings {
            max_edits: self.max_edits,
            min_prefix: self.min_prefix,
            max_inspections: self.max_inspections,
            accuracy: self.accuracy,
            threshold_frequency: self.threshold_frequency,
            min_query_length: self.min_query_length,
            max_query_length: self.max_query_length,
            max_query_frequency: self.max_query_frequency,
            comparator: self.comparator,
        }
        .checker(invalid)
    }

    /// How many matches the search must count to make its two decisions:
    /// exactly up to the larger of [`Self::suggest_below`] and
    /// [`Self::replace_below`], or more if `asked` counts more.
    pub(super) fn track_total_hits(&self, asked: TrackTotalHits) -> TrackTotalHits {
        let needed = self.suggest_below.max(self.replace_below);
        match (asked, needed) {
            // `UpTo(0)` is left for the search to refuse.
            (_, 0) | (TrackTotalHits::Exact, _) | (TrackTotalHits::UpTo(0), _) => asked,
            (TrackTotalHits::Disabled, n) => TrackTotalHits::UpTo(n),
            (TrackTotalHits::UpTo(k), n) => TrackTotalHits::UpTo(k.max(n)),
        }
    }
}

/// The error of a refused setting of a search's spell correction.
fn invalid(reason: String) -> LaurusError {
    LaurusError::invalid_argument(format!("spell_correction: {reason}"))
}

/// `total`, counted under [`SpellCorrection::track_total_hits`], as `asked`
/// would have counted it: none for [`TrackTotalHits::Disabled`], and at
/// least `k` from `k` on for [`TrackTotalHits::UpTo`]`(k)`.
pub(super) fn as_asked(total: Option<TotalHits>, asked: TrackTotalHits) -> Option<TotalHits> {
    match asked {
        TrackTotalHits::Disabled => None,
        TrackTotalHits::Exact => total,
        TrackTotalHits::UpTo(k) => total.map(|total| {
            if total.value >= k {
                TotalHits::at_least(k)
            } else {
                total
            }
        }),
    }
}

/// What a search's spell correction found (Issue #1960), in
/// [`SearchResponse::spell_correction`](super::search::SearchResponse::spell_correction)
/// when the request asked for it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SpellCorrectionResult {
    /// The suggestions for each word of the query string that was checked,
    /// in the order of the query, with their byte offsets in it; empty when
    /// the search found enough documents not to ask.
    pub suggestions: Vec<TermSuggestions>,
    /// The query string with each word replaced by its best suggestion,
    /// when that changes it and the collation finds documents (Solr's
    /// `maxCollationTries` 1).
    pub collation: Option<String>,
    /// The collation's total, counted as the request's
    /// [`track_total_hits`](super::search::SearchRequest::track_total_hits)
    /// asks; `None` when it asks for none or there is no collation. Unless
    /// the results are replaced, the collation is searched for a page of
    /// one hit, so the total of a hybrid search, which counts the fused
    /// candidates of its page, is a lower bound of the one its own search
    /// would report.
    pub collation_total_hits: Option<TotalHits>,
    /// Whether the response's results and total are the collation's
    /// ([`SpellCorrection::replace_below`]).
    pub replaced: bool,
}

/// The query string of `query`, which a spell correction checks and
/// rewrites.
///
/// # Errors
///
/// Returns [`LaurusError::InvalidArgument`] for a query that is not a
/// string: a lexical query object or a vector query.
fn query_string(query: &SearchQuery) -> Result<String> {
    match query {
        SearchQuery::Dsl(dsl)
        | SearchQuery::DslWithVectors { dsl, .. }
        | SearchQuery::Lexical(LexicalSearchQuery::Dsl(dsl))
        | SearchQuery::Hybrid {
            lexical: LexicalSearchQuery::Dsl(dsl),
            ..
        } => Ok(dsl.clone()),
        _ => Err(invalid(
            "the query must be a query string to be corrected, not a query object or a \
             vector query"
                .to_string(),
        )),
    }
}

/// `query` with its query string replaced by `collation`, the rest as it is.
fn with_query_string(query: SearchQuery, collation: String) -> SearchQuery {
    match query {
        SearchQuery::Dsl(_) => SearchQuery::Dsl(collation),
        SearchQuery::DslWithVectors { vectors, .. } => SearchQuery::DslWithVectors {
            dsl: collation,
            vectors,
        },
        SearchQuery::Lexical(_) => SearchQuery::Lexical(LexicalSearchQuery::Dsl(collation)),
        SearchQuery::Hybrid { vector, mode, .. } => SearchQuery::Hybrid {
            lexical: LexicalSearchQuery::Dsl(collation),
            vector,
            mode,
        },
        vector @ SearchQuery::Vector(_) => vector,
    }
}

/// Whether `error` stops the search: its time limit or its cancellation
/// (Issue #1965), which a failed collation must not hide.
fn stops_the_search(error: &LaurusError) -> bool {
    matches!(
        error,
        LaurusError::DeadlineExceeded(_) | LaurusError::OperationCancelled(_)
    )
}

impl Engine {
    /// [`Engine::search_with`] for a request with a spell correction
    /// (Issue #1960).
    ///
    /// The search runs as written, counting its matches as far as the
    /// correction's thresholds need. Below [`SpellCorrection::suggest_below`]
    /// matches, the words of its query string get suggestions, all on one
    /// reader, and the collation, if it changes the query, is searched once:
    /// with the request's settings when the results may be replaced
    /// ([`SpellCorrection::replace_below`]), otherwise for a single hit, to
    /// see that it finds documents. The suggestions and the collation's
    /// search stop at `interrupt` as the search does. A search that allows
    /// partial results and reaches its time limit keeps what it found,
    /// marked partial: uncorrected when the search or the suggestions were
    /// cut, and without the collation when its search was cut before it
    /// found a document (Issue #1980).
    ///
    /// # Errors
    ///
    /// As [`Engine::search_with`], and [`LaurusError::InvalidArgument`] for
    /// a query that is not a query string, a setting the checker refuses,
    /// a [`SpellCorrection::field`] that is not an indexed lexical Text
    /// field, or more words than the engine's limit on suggested tokens. A
    /// collation the parser cannot read or whose search fails otherwise is
    /// dropped and logged.
    pub(super) async fn correct_spelling(
        &self,
        mut request: SearchRequest,
        correction: SpellCorrection,
        interrupt: &Interrupt,
    ) -> Result<SearchResponse> {
        let query = query_string(&request.query)?;
        let checker = correction.checker()?;
        if let Some(reason) = correction
            .field
            .as_deref()
            .and_then(|field| field_problem(&self.schema.read(), field))
        {
            return Err(invalid(reason));
        }

        let asked = request.track_total_hits;
        request.track_total_hits = correction.track_total_hits(asked);
        let template = request.clone();
        let mut response = Box::pin(self.search_with(request, interrupt)).await?;
        let total = response.total_hits.map_or(0, |total| total.value);
        response.total_hits = as_asked(response.total_hits, asked);

        let mut result = SpellCorrectionResult::default();
        // Issue #1980: a search that allows partial results keeps what it
        // found, uncorrected, when it was cut, as its count is then only a
        // lower bound, which cannot decide a correction; its lexical
        // `timeout_ms` cuts it without cutting the suggestions. So it does
        // when its suggestions are cut. A collation whose search was cut
        // stands if it found documents, and is dropped below if not, as any
        // collation that finds none.
        if total < correction.suggest_below && interrupt.cut().is_none() {
            let tokens = self.spelling_tokens(&query, correction.field.as_deref())?;
            result.suggestions =
                match self.suggest_spelling(&checker, &correction, &tokens, interrupt) {
                    Ok(suggestions) => suggestions,
                    Err(err) => {
                        interrupt.keep_at_cut(err)?;
                        Vec::new()
                    }
                };
            if let Some(collation) = collate(&query, &tokens, &result.suggestions) {
                let replace = total < correction.replace_below;
                let mut corrected = template;
                corrected.query = with_query_string(corrected.query, collation.clone());
                corrected.track_total_hits = asked;
                if !replace {
                    // Only whether it finds documents, and how many.
                    corrected.limit = 1;
                    corrected.offset = 0;
                    corrected.lexical_options.highlight = None;
                    corrected.rescore = None;
                    corrected.group_by = None;
                }
                match Box::pin(self.search_with(corrected, interrupt)).await {
                    Ok(found)
                        if !found.results.is_empty()
                            || found.total_hits.is_some_and(|total| total.value > 0) =>
                    {
                        result.collation = Some(collation);
                        result.collation_total_hits = found.total_hits;
                        if replace {
                            response.results = found.results;
                            response.total_hits = found.total_hits;
                            result.replaced = true;
                        }
                    }
                    // Solr's `maxCollationTries` 1: kept only if it finds
                    // documents.
                    Ok(_) => {}
                    Err(error) if stops_the_search(&error) => return Err(error),
                    Err(error) => {
                        log::warn!(
                            "searching the spelling collation {collation:?} failed: {error}"
                        );
                    }
                }
            }
        }
        response.spell_correction = Some(result);
        Ok(response)
    }

    /// The tokens of `query` a correction checks: those of its terms and
    /// phrases on indexed lexical Text fields, read with the lexical grammar
    /// from the query string itself, so that their byte offsets are the
    /// string's. A word with no field takes `field`, or the schema's first
    /// default field.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`] for more tokens than the
    /// engine's limit on suggested tokens (Issue #1965). A query string the
    /// lexical grammar cannot read, which the search read with its own
    /// parser, gives no tokens, and is logged.
    fn spelling_tokens(&self, query: &str, field: Option<&str>) -> Result<Vec<SpellingToken>> {
        let mut parser = self.lexical_query_parser()?;
        if let Some(field) = field {
            parser = parser.with_default_fields(vec![field.to_string()]);
        }
        let tokens = match parser.spelling_tokens(query) {
            Ok(tokens) => tokens,
            Err(error) => {
                log::warn!("reading the words of {query:?} to correct them failed: {error}");
                return Ok(Vec::new());
            }
        };
        let tokens: Vec<SpellingToken> = {
            let schema = self.schema.read();
            tokens
                .into_iter()
                .filter(|token| field_problem(&schema, &token.field).is_none())
                .collect()
        };
        self.query_limits.check_suggest_tokens(tokens.len())?;
        Ok(tokens)
    }

    /// The suggestions for `tokens`, all on one reader, stopping at
    /// `interrupt`; none for a token when there is no reader yet.
    fn suggest_spelling(
        &self,
        checker: &DirectSpellChecker,
        correction: &SpellCorrection,
        tokens: &[SpellingToken],
        interrupt: &Interrupt,
    ) -> Result<Vec<TermSuggestions>> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        // The walks over the fields' terms read it as this thread's current
        // one (Issue #1965).
        let _entered = interrupt.enter();
        let suggestions = self.lexical.with_index_reader(|reader| {
            suggest_tokens(
                reader,
                checker,
                correction.num_sug,
                correction.suggest_mode,
                tokens,
                || interrupt.check_at(Site::SuggestToken),
            )
        })?;
        Ok(suggestions.unwrap_or_else(|| {
            tokens
                .iter()
                .map(|token| TermSuggestions {
                    field: token.field.clone(),
                    token: token.text.clone(),
                    start_offset: token.start,
                    end_offset: token.end,
                    words: Vec::new(),
                })
                .collect()
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The defaults: suggestions below 10 documents, nothing replaced, one
    /// suggestion per word, and the checker's defaults otherwise.
    #[test]
    fn the_defaults_are_solrs_where_the_checker_has_none() {
        let correction = SpellCorrection::new();
        assert_eq!(correction.field, None);
        assert_eq!(correction.suggest_below, 10);
        assert_eq!(correction.replace_below, 0);
        assert_eq!(correction.num_sug, 1);
        assert_eq!(correction.suggest_mode, SuggestMode::WhenNotInIndex);
        assert_eq!(
            correction.checker().unwrap(),
            DirectSpellChecker::default().with_lower_case_terms(false)
        );
        assert_eq!(SpellCorrection::default(), correction);
    }

    /// A setting the checker refuses is refused, naming the option.
    #[test]
    fn a_bad_setting_is_refused() {
        let cases = [
            SpellCorrection::new().num_sug(0),
            SpellCorrection::new().max_inspections(0),
            SpellCorrection::new().max_edits(3),
            SpellCorrection::new().accuracy(f32::NAN),
        ];
        let mut accepted = Vec::new();
        for (i, correction) in cases.iter().enumerate() {
            match correction.checker() {
                Err(LaurusError::InvalidArgument(reason))
                    if reason.starts_with("spell_correction: ") => {}
                other => accepted.push(format!("{i}: {other:?}")),
            }
        }
        assert!(accepted.is_empty(), "{accepted:?}");
    }

    /// The search counts as far as the two thresholds need, or as far as
    /// the request asks if that is further, and reports what it asked.
    #[test]
    fn the_total_is_counted_for_the_decisions_and_reported_as_asked() {
        let correction = SpellCorrection::new().suggest_below(10).replace_below(2);
        assert_eq!(
            correction.track_total_hits(TrackTotalHits::Disabled),
            TrackTotalHits::UpTo(10)
        );
        assert_eq!(
            correction.track_total_hits(TrackTotalHits::UpTo(5)),
            TrackTotalHits::UpTo(10)
        );
        assert_eq!(
            correction.track_total_hits(TrackTotalHits::UpTo(100)),
            TrackTotalHits::UpTo(100)
        );
        assert_eq!(
            correction.track_total_hits(TrackTotalHits::Exact),
            TrackTotalHits::Exact
        );
        assert_eq!(
            SpellCorrection::new()
                .suggest_below(0)
                .track_total_hits(TrackTotalHits::Disabled),
            TrackTotalHits::Disabled
        );

        let eight = Some(TotalHits::exact(8));
        assert_eq!(as_asked(eight, TrackTotalHits::Disabled), None);
        assert_eq!(
            as_asked(eight, TrackTotalHits::UpTo(5)),
            Some(TotalHits::at_least(5))
        );
        assert_eq!(as_asked(eight, TrackTotalHits::UpTo(10)), eight);
        assert_eq!(as_asked(eight, TrackTotalHits::Exact), eight);
    }
}
