//! A search's spell correction (Issue #1960): the option of a
//! [`SearchRequest`](super::search::SearchRequest) that asks for it, and the
//! section of the [`SearchResponse`](super::search::SearchResponse) that
//! reports it, in the shape of Solr's spell-check component with collation.
//!
//! When the search finds fewer documents than
//! [`SpellCorrection::suggest_below`], the words of its query string are
//! checked against the terms of their fields, and the query string with its
//! words replaced by their suggestions (a collation) is searched to see
//! whether it finds documents: the best combination of the suggestions
//! first, then the next ones, up to [`SpellCorrection::max_collation_tries`]
//! tries and [`SpellCorrection::max_collations`] collations found (Issue
//! #1991). The search's own results are kept unless it found fewer than
//! [`SpellCorrection::replace_below`], as Solr and Elasticsearch keep them.

use super::Engine;
use super::interrupt::{Interrupt, Site};
use super::search::{HybridMode, SearchQuery, SearchRequest, SearchResponse};
use super::suggest::{CheckerSettings, field_problem};
use crate::error::{LaurusError, Result};
use crate::lexical::query::parser::SpellingToken;
use crate::lexical::search::features::spell_correct::{
    Correction, TermSuggestions, WordBreaks, collations, suggest_tokens,
};
use crate::lexical::search::searcher::{LexicalSearchQuery, TotalHits, TrackTotalHits};
use crate::spelling::{DirectSpellChecker, StringDistance, SuggestMode, SuggestWordComparator};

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
/// assert_eq!(correction.collations[0].query, "search engine");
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
    /// When the search's total is below this and a collation finds
    /// documents, the response's results and total are the first such
    /// collation's. Defaults to 0: the results are never replaced, as in
    /// Solr and Elasticsearch.
    pub replace_below: u64,
    /// The most collations returned, each one that found documents, 1 or
    /// more (Solr's `spellcheck.maxCollations`, Issue #1991). Defaults to
    /// 1. At most [`Self::max_collation_tries`] can be found.
    pub max_collations: usize,
    /// How many combinations of the words' suggestions are taken, best
    /// first, to find the collations, 1 or more (Solr's
    /// `spellcheck.maxCollationTries`, but never 0: every collation
    /// returned is searched, Issue #1991). Each combination taken uses up a
    /// try, and is searched unless it spells the query as it is or a string
    /// an earlier one spelled. Defaults to 1, at most the engine's
    /// [`QueryLimits::max_collation_tries`](super::limits::QueryLimits::max_collation_tries).
    /// With one suggestion per word ([`Self::num_sug`] 1) outside
    /// [`SuggestMode::Always`] there is only one combination.
    pub max_collation_tries: usize,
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
    /// See [`DirectSpellChecker::string_distance`] (Issue #1994).
    pub string_distance: StringDistance,
    /// Also suggest splitting a word into two terms of its field, put in
    /// a plain term as a phrase (Issue #1998), as Solr's
    /// `WordBreakSolrSpellChecker` with `breakWords`. `false`, the
    /// default, splits nothing.
    pub break_words: bool,
    /// Also suggest joining two adjacent words with only whitespace
    /// between them into one term of their field (Issue #1998), as
    /// Solr's `WordBreakSolrSpellChecker` with `combineWords`. `false`,
    /// the default, joins nothing.
    pub combine_words: bool,
}

impl Default for SpellCorrection {
    fn default() -> Self {
        Self::new()
    }
}

impl SpellCorrection {
    /// The default correction: suggestions below 10 documents, no results
    /// replaced, one collation tried, one suggestion per word, the
    /// checker's defaults.
    pub fn new() -> Self {
        let defaults = DirectSpellChecker::default();
        Self {
            field: None,
            suggest_below: 10,
            replace_below: 0,
            max_collations: 1,
            max_collation_tries: 1,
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
            string_distance: defaults.string_distance(),
            break_words: false,
            combine_words: false,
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

    /// Sets [`Self::max_collations`].
    pub fn max_collations(mut self, max_collations: usize) -> Self {
        self.max_collations = max_collations;
        self
    }

    /// Sets [`Self::max_collation_tries`].
    pub fn max_collation_tries(mut self, max_collation_tries: usize) -> Self {
        self.max_collation_tries = max_collation_tries;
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

    /// Sets [`Self::string_distance`].
    pub fn string_distance(mut self, string_distance: StringDistance) -> Self {
        self.string_distance = string_distance;
        self
    }

    /// Sets [`Self::break_words`].
    pub fn break_words(mut self, break_words: bool) -> Self {
        self.break_words = break_words;
        self
    }

    /// Sets [`Self::combine_words`].
    pub fn combine_words(mut self, combine_words: bool) -> Self {
        self.combine_words = combine_words;
        self
    }

    /// The word breaks the correction asks for.
    fn word_breaks(&self) -> WordBreaks {
        WordBreaks {
            break_words: self.break_words,
            combine_words: self.combine_words,
        }
    }

    /// The checker, its settings checked as a
    /// [`SuggestRequest`](super::suggest::SuggestRequest)'s are.
    ///
    /// # Errors
    ///
    /// Returns [`LaurusError::InvalidArgument`] if `max_collations`,
    /// `max_collation_tries`, `num_sug` or `max_inspections` is 0, if
    /// `accuracy`, `threshold_frequency` or `max_query_frequency` is not
    /// finite, or if a setter of [`DirectSpellChecker`] refuses its value.
    pub(super) fn checker(&self) -> Result<DirectSpellChecker> {
        for (name, value) in [
            ("max_collations", self.max_collations),
            ("max_collation_tries", self.max_collation_tries),
            ("num_sug", self.num_sug),
        ] {
            if value == 0 {
                return Err(invalid(format!("{name} must be 1 or more, got 0")));
            }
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
            string_distance: self.string_distance,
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
    /// The collations that found documents, best first, at most
    /// [`SpellCorrection::max_collations`] (Issue #1991); empty when the
    /// search found enough documents not to ask, or no collation tried
    /// found any.
    pub collations: Vec<Collation>,
    /// Whether the response's results and total are those of the first
    /// collation ([`SpellCorrection::replace_below`]).
    pub replaced: bool,
}

/// A collation that found documents (Issue #1991): the query string with
/// some of its words replaced by their suggestions, as Solr's extended
/// collation results give it.
#[derive(Debug, Clone, PartialEq)]
pub struct Collation {
    /// The query string as corrected.
    pub query: String,
    /// Its total, counted as the request's
    /// [`track_total_hits`](super::search::SearchRequest::track_total_hits)
    /// asks; `None` when it asks for none. For a
    /// [`HybridMode::Union`](super::search::HybridMode::Union) query, the
    /// total of its words alone, the lexical part it was tried with.
    pub total_hits: Option<TotalHits>,
    /// The words it replaced, in the order of the query string, and what it
    /// put in their place.
    pub corrections: Vec<Correction>,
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

/// `asked`, but counting at least one match, so that a collation's try
/// sees whether it finds documents however far the request counts, and
/// whatever page it asks for (Issue #1991).
fn counting_one(asked: TrackTotalHits) -> TrackTotalHits {
    match asked {
        TrackTotalHits::Disabled => TrackTotalHits::UpTo(1),
        asked => asked,
    }
}

/// Whether the search of a collation, counted under [`counting_one`],
/// found documents: a hit on its page, or a total above 0.
fn finds(response: &SearchResponse) -> bool {
    !response.results.is_empty() || response.total_hits.is_some_and(|total| total.value > 0)
}

/// Whether `error` stops the search: its time limit or its cancellation
/// (Issue #1965), which a failed collation must not hide.
fn stops_the_search(error: &LaurusError) -> bool {
    matches!(
        error,
        LaurusError::DeadlineExceeded(_) | LaurusError::OperationCancelled(_)
    )
}

/// What a collation's try found, when it found documents.
struct Found {
    /// Its total, counted as the request asks.
    total_hits: Option<TotalHits>,
    /// The response that replaces the search's, when the try was asked
    /// to replace it and that response found documents too.
    replacement: Option<SearchResponse>,
}

impl Engine {
    /// [`Engine::search_with`] for a request with a spell correction
    /// (Issue #1960).
    ///
    /// The search runs as written, counting its matches as far as the
    /// correction's thresholds need. Below [`SpellCorrection::suggest_below`]
    /// matches, the words of its query string get suggestions, all on one
    /// reader, and the collations, its words replaced by their
    /// suggestions, are tried best first (Issue #1991): each up to
    /// [`SpellCorrection::max_collation_tries`] combinations of the
    /// suggestions is searched, unless it leaves the query as it is or
    /// spells a string tried before, until
    /// [`SpellCorrection::max_collations`] of them find documents. A try
    /// is searched with the request's settings while the first collation
    /// found may replace the results ([`SpellCorrection::replace_below`]),
    /// otherwise for a single hit. The suggestions and the tries stop at
    /// `interrupt` as the search does. A search that allows partial results
    /// and reaches its time limit keeps what it found, marked partial:
    /// uncorrected when the search or the suggestions were cut, and with the
    /// collations found before the cut, the one whose try was cut among them
    /// if it found a document (Issue #1980).
    ///
    /// # Errors
    ///
    /// As [`Engine::search_with`], and [`LaurusError::InvalidArgument`] for
    /// a query that is not a query string, a setting the checker refuses,
    /// more collation tries than the engine's limit, a
    /// [`SpellCorrection::field`] that is not an indexed lexical Text
    /// field, or more words than the engine's limit on suggested tokens. A
    /// collation the parser cannot read or whose search fails otherwise is
    /// dropped and logged, and uses up its try.
    pub(super) async fn correct_spelling(
        &self,
        mut request: SearchRequest,
        correction: SpellCorrection,
        interrupt: &Interrupt,
    ) -> Result<SearchResponse> {
        let query = query_string(&request.query)?;
        let checker = correction.checker()?;
        // Issue #1991: before the search, as the checker's settings.
        self.query_limits
            .check_collation_tries(correction.max_collation_tries)?;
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
        // when its suggestions are cut. A collation whose try was cut stands
        // if it found documents, and is dropped below if not, as any
        // collation that finds none; no try starts after a cut.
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
            let replace = total < correction.replace_below;
            let candidates = collations(
                &query,
                &tokens,
                &result.suggestions,
                correction.max_collation_tries,
                correction.break_words,
            );
            for candidate in candidates {
                if result.collations.len() >= correction.max_collations || interrupt.cut().is_some()
                {
                    break;
                }
                let tried = self
                    .try_collation(
                        &template,
                        &candidate.query,
                        asked,
                        // Only the first collation found may replace the
                        // results, the one the front ends report.
                        replace && result.collations.is_empty(),
                        interrupt,
                    )
                    .await;
                match tried {
                    Ok(Some(found)) => {
                        if let Some(replacement) = found.replacement {
                            response.results = replacement.results;
                            response.total_hits = as_asked(replacement.total_hits, asked);
                            result.replaced = true;
                        }
                        result.collations.push(Collation {
                            query: candidate.query,
                            total_hits: found.total_hits,
                            corrections: candidate.corrections,
                        });
                    }
                    // Solr's tries: one that finds no document is dropped,
                    // and the next is tried.
                    Ok(None) => {}
                    Err(error) if stops_the_search(&error) => return Err(error),
                    Err(error) => {
                        log::warn!(
                            "searching the spelling collation {:?} failed: {error}",
                            candidate.query
                        );
                    }
                }
            }
        }
        response.spell_correction = Some(result);
        Ok(response)
    }

    /// One try of [`Self::correct_spelling`]: whether `collation`, a
    /// collation of the query string of `template`, finds documents, and,
    /// when it does and `replace` asks, the response that replaces the
    /// search's (Issue #1991).
    ///
    /// Each search counts at least one match ([`counting_one`]). The try is
    /// a search for a single hit, or with the request's settings when it
    /// may replace the results. A [`HybridMode::Union`] query is tried on
    /// its words alone, its lexical part ([`Self::words_of`]), since its
    /// vector part finds documents whatever the words; a collation that may
    /// replace the results is then searched once more as the hybrid query,
    /// with the request's settings, and replaces them only if that search
    /// finds documents too, which it fails to only when it is cut.
    ///
    /// # Errors
    ///
    /// What the searches return, and an error of the parser that splits a
    /// hybrid query string.
    async fn try_collation(
        &self,
        template: &SearchRequest,
        collation: &str,
        asked: TrackTotalHits,
        replace: bool,
        interrupt: &Interrupt,
    ) -> Result<Option<Found>> {
        let (query, words_only) = self.words_of(&template.query, collation)?;
        let mut probe = template.clone();
        probe.query = query;
        probe.track_total_hits = counting_one(asked);
        let replaces_here = replace && !words_only;
        if !replaces_here {
            // Only whether it finds documents, and how many.
            probe.limit = 1;
            probe.offset = 0;
            probe.lexical_options.highlight = None;
            probe.rescore = None;
            probe.group_by = None;
        }
        let found = Box::pin(self.search_with(probe, interrupt)).await?;
        if !finds(&found) {
            return Ok(None);
        }
        let total_hits = as_asked(found.total_hits, asked);
        let replacement = if replaces_here {
            Some(found)
        } else if replace {
            let mut hybrid = template.clone();
            hybrid.query = with_query_string(hybrid.query, collation.to_string());
            hybrid.track_total_hits = counting_one(asked);
            Some(Box::pin(self.search_with(hybrid, interrupt)).await?).filter(finds)
        } else {
            None
        };
        Ok(Some(Found {
            total_hits,
            replacement,
        }))
    }

    /// What a try of `collation`, a collation of the query string of
    /// `query`, searches, and whether that is its words alone (Issue
    /// #1991): for a [`HybridMode::Union`] query, the lexical part of the
    /// collation, since the vector part finds documents whatever the words;
    /// otherwise the query with its string replaced. A
    /// [`HybridMode::Intersection`] query finds only the documents its
    /// words find too, so it is tried as it is.
    ///
    /// # Errors
    ///
    /// What [`UnifiedQueryParser::lexical_part`](super::query::UnifiedQueryParser::lexical_part)
    /// returns for a unified query string.
    fn words_of(&self, query: &SearchQuery, collation: &str) -> Result<(SearchQuery, bool)> {
        let words = |words: String| (SearchQuery::Lexical(LexicalSearchQuery::Dsl(words)), true);
        let whole = || {
            (
                with_query_string(query.clone(), collation.to_string()),
                false,
            )
        };
        Ok(match query {
            SearchQuery::Hybrid {
                mode: HybridMode::Union,
                ..
            } => words(collation.to_string()),
            // The extra vectors make a string with no vector clause a union
            // (`Engine::add_vectors_to_parsed_dsl`).
            SearchQuery::DslWithVectors { .. } => {
                match self.unified_query_parser()?.lexical_part(collation)? {
                    (Some(lexical), None | Some(HybridMode::Union)) => words(lexical),
                    _ => whole(),
                }
            }
            SearchQuery::Dsl(_) => match self.unified_query_parser()?.lexical_part(collation)? {
                (Some(lexical), Some(HybridMode::Union)) => words(lexical),
                _ => whole(),
            },
            _ => whole(),
        })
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
                correction.word_breaks(),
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
    /// collation tried and returned, one suggestion per word, and the
    /// checker's defaults otherwise.
    #[test]
    fn the_defaults_are_solrs_where_the_checker_has_none() {
        let correction = SpellCorrection::new();
        assert_eq!(correction.field, None);
        assert_eq!(correction.suggest_below, 10);
        assert_eq!(correction.replace_below, 0);
        assert_eq!(correction.max_collations, 1);
        assert_eq!(correction.max_collation_tries, 1);
        assert_eq!(correction.num_sug, 1);
        assert_eq!(correction.suggest_mode, SuggestMode::WhenNotInIndex);
        assert_eq!(correction.string_distance, StringDistance::Internal);
        assert_eq!(
            correction.checker().unwrap(),
            DirectSpellChecker::default().with_lower_case_terms(false)
        );
        assert_eq!(SpellCorrection::default(), correction);
    }

    /// Issue #1994: the string distance reaches the checker, as every other
    /// setting of it does.
    #[test]
    fn the_checker_takes_the_string_distance() {
        for distance in StringDistance::ALL {
            let checker = SpellCorrection::new()
                .string_distance(distance)
                .checker()
                .unwrap();
            assert_eq!(checker.string_distance(), distance);
        }
    }

    /// Issue #1998: neither words are split nor joined by default.
    #[test]
    fn word_breaks_are_off_by_default() {
        let correction = SpellCorrection::new();
        assert!(!correction.break_words && !correction.combine_words);
        assert_eq!(correction.word_breaks(), WordBreaks::default());
        let breaks = SpellCorrection::new().break_words(true);
        assert!(breaks.word_breaks().break_words && !breaks.word_breaks().combine_words);
        let joins = SpellCorrection::new().combine_words(true);
        assert!(!joins.word_breaks().break_words && joins.word_breaks().combine_words);
        let both = SpellCorrection::new().break_words(true).combine_words(true);
        assert_eq!(
            both.word_breaks(),
            WordBreaks {
                break_words: true,
                combine_words: true
            }
        );
    }

    /// A setting the checker refuses is refused, naming the option.
    #[test]
    fn a_bad_setting_is_refused() {
        let cases = [
            SpellCorrection::new().max_collations(0),
            SpellCorrection::new().max_collation_tries(0),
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
