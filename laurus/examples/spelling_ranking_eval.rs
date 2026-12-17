//! Issue #1944: the accuracy of `DirectSpellChecker`'s ranking, and of two
//! noisy-channel rankings of the same candidates, on two sets of
//! misspellings.
//!
//! Builds an inverted index over the first `--docs` passages of the MS MARCO
//! passage collection (`./scripts/fetch-msmarco.sh`), with the passages in
//! one text field, the standard analyzer and one segment, and caches it
//! under `.cache/spelling_ranking_eval/one_<docs>/`. The evaluation sets come
//! from `./scripts/fetch-spelling-eval.sh`:
//!
//! - `wikipedia`: Wikipedia's "Lists of common misspellings/For machines"
//!   (CC BY-SA 4.0), one pair per line; any of a line's corrections counts.
//! - `webis`: the Webis Query Spelling Corpus 2017 (CC BY 4.0). Each
//!   position where a query and its corrections with the same number of
//!   words all differ from the query's word is a pair; any of those
//!   corrections' words counts. Splits and joins are left out.
//!
//! Only pairs whose misspelling and correction are one token each through
//! the standard analyzer are kept, and pairs with the same misspelling are
//! merged. Neither the data nor the index is committed: MS MARCO is for
//! non-commercial research only.
//!
//! For each set and each of `WhenNotInIndex` and `MorePopular`, it asks the
//! checker for up to 25 candidates (a queue of 125 with the default
//! `max_inspections` of 5) and orders them four ways:
//!
//! 1. `lucene`: the score `1 - edits / min(length)` first, then the document
//!    frequency (Lucene's `SuggestWordScoreComparator`, the default);
//! 2. `frequency`: the document frequency first, then the score
//!    (`SuggestWordFrequencyComparator`);
//! 3. `es`: the score times `(freq + 1) / (docs + 1)`, after the single-word
//!    case of Elasticsearch's phrase suggester;
//! 4. `edit_p`: `ln((freq + 1) / (docs + 1)) + edits · ln p`, the edits
//!    counted as optimal string alignment (a transposition is one edit),
//!    and `p` the value of [`P_GRID`] with the best top-1 accuracy on the
//!    development half, or the one `--p` fixes.
//!
//! It also measures, as a caller of `suggest_similar` with `num_sug` 5 gets
//! them, `lucene_5`, the checker's own top five in Lucene's order, and
//! `noisy_5`, those in the checker's default order, the noisy channel with
//! `p` 0.003. The pool of 25 is asked for in Lucene's order.
//!
//! `--distance <name>` (Issue #1994) scores the candidates by another
//! string distance than the internal edit distance, by Elasticsearch's
//! `string_distance` names: `damerau_levenshtein`, `levenshtein`,
//! `jaro_winkler` or `ngram`. The pool, the rankings that read the score
//! (`lucene` and `es`), `lucene_5` and `noisy_5` then use its scores, and
//! `lucene_5` and `noisy_5` are also compared with the internal
//! distance's, taken in the same run: the difference of their top-1 and
//! top-5 accuracy and its 95% interval over the same bootstrap.
//!
//! `--word-breaks` (Issue #1998) measures `WordBreakSpellChecker` instead,
//! on the pairs that only a split or a join corrects: in the Wikipedia
//! list, a word whose correction is two words that join back to it; in
//! Webis, after the words a query and a correction of another number of
//! words share at both ends, one word whose correction is two that join
//! back to it (a split) or two words whose correction is the one they join
//! into (a join). A part, a word and a joined word must be one token each
//! through the standard analyzer, and the analyzed parts must join into the
//! analyzed word; corrections into three or more words are counted and left
//! out, as the checker splits into two. No setting is tuned, so every pair
//! is used. For each set and each of `WhenNotInIndex` and `Always`, it
//! prints how many pairs the field can correct (both parts, or the joined
//! word, held), how many `WhenNotInIndex` leaves out as the field holds the
//! misspelling, and the share of the correctable pairs whose correction is
//! the checker's first suggestion and among its first five (with `num_sug`
//! 5), with its 95% interval over the same bootstrap.
//!
//! The pairs are split into a development and an evaluation half by the
//! parity of the FNV-1a hash of the misspelling. It prints, per set and
//! mode, the share of pairs whose correction is in the index and among the
//! candidates, and each ranking's top-1 and top-5 accuracy on the
//! evaluation half, over the pairs whose correction is in the index, with
//! the difference from `lucene` and its 95% interval over 1,000 paired
//! bootstrap resamples (a fixed seed), and `edit_p`'s top-1 accuracy for
//! each `p` on both halves. `--json` writes the same as JSON.
//!
//! The decision rule of Issue #1944, fixed before measuring: a ranking
//! replaces Lucene's only if it raises the top-1 accuracy on both sets, with
//! the interval of the difference above zero on both.
//!
//! ```bash
//! ./scripts/fetch-msmarco.sh
//! ./scripts/fetch-spelling-eval.sh
//! cargo run --release -p laurus --example spelling_ranking_eval -- \
//!     [--docs 1000000] [--rebuild] [--json results.json] [--p 0.003] \
//!     [--distance internal] [--word-breaks]
//! ```
//!
//! With `--phrase` (Issue #2004), it reads each Webis query as a whole:
//! those of two words or more whose correction has as many words, each
//! word replaced or kept, through an analyzer of regex words and lowercase.
//! It builds a second index, of the same passages in one field analyzed
//! with shingles of 2 to 3 words with unigrams, cached under
//! `.cache/spelling_ranking_eval/phrase_<docs>/`, and compares how often the
//! first suggestion is a correction: the search spell correction's first
//! collation (each word's best suggestion, `num_sug` 1, `WhenNotInIndex`),
//! from the field of shingles and from the `one_<docs>` index, where a
//! word the standard analyzer drops is left as written,
//! against `PhraseCorrector` with Elasticsearch's phrase suggester's
//! defaults, in `WhenNotInIndex` and in `Always`. A query with no
//! suggestion is left as written. Each share comes with its 95% interval,
//! and the phrase suggester's with the difference from the first
//! collation, over the same bootstrap; a query is correctable when the
//! field holds every word of one of its corrections.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use laurus::Document;
use laurus::analysis::analyzer::analyzer::Analyzer;
use laurus::analysis::analyzer::pipeline::PipelineAnalyzer;
use laurus::analysis::analyzer::standard::StandardAnalyzer;
use laurus::analysis::token::TokenType;
use laurus::analysis::token_filter::lowercase::LowercaseFilter;
use laurus::analysis::token_filter::shingle::ShingleFilter;
use laurus::analysis::tokenizer::regex::RegexTokenizer;
use laurus::lexical::InvertedIndexConfig;
use laurus::lexical::index::LexicalIndex;
use laurus::lexical::index::inverted::InvertedIndex;
use laurus::lexical::index::inverted::reader::InvertedIndexReader;
use laurus::lexical::reader::LexicalIndexReader;
use laurus::spelling::phrase::MAX_STEPS;
use laurus::spelling::{
    Choice, ChoiceSearch, DirectSpellChecker, LanguageModel, NoisyChannel, PhraseCorrector,
    Smoothing, StringDistance, SuggestMode, SuggestWord, SuggestWordComparator, TermFrequencies,
    WordBreakSpellChecker,
};
use laurus::storage::Storage;
use laurus::storage::file::{FileStorage, FileStorageConfig};

const FIELD: &str = "body";

/// Candidates asked for per misspelling, the pool every ranking orders.
const POOL: usize = 25;

/// The suggestions a caller is shown, for `lucene_5` and top-5 accuracy.
const SHOWN: usize = 5;

/// The probabilities of one edit that `edit_p` is tuned over.
const P_GRID: [f64; 6] = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3];

/// Bootstrap resamples of the evaluation half.
const RESAMPLES: usize = 1_000;

/// The bootstrap's seed, fixed so that a run can be repeated.
const SEED: u64 = 0x1944;

/// A misspelling and the words that correct it, after the analyzer.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Pair {
    misspelling: String,
    corrections: BTreeSet<String>,
}

/// A raw pair, before the analyzer: a misspelling and its corrections.
type RawPair = (String, Vec<String>);

/// The pairs of the Wikipedia list: each `misspelling->correction[, …]`
/// line, its corrections split on commas.
fn wikipedia_pairs(text: &str) -> Vec<RawPair> {
    text.lines()
        .filter_map(|line| {
            let (misspelling, corrections) = line.trim().split_once("->")?;
            let corrections: Vec<String> = corrections
                .split(',')
                .map(|c| c.trim().to_string())
                .filter(|c| !c.is_empty())
                .collect();
            let misspelling = misspelling.trim();
            (!misspelling.is_empty() && !corrections.is_empty())
                .then(|| (misspelling.to_string(), corrections))
        })
        .collect()
}

/// The pairs of Webis-QSpell-17's `id;query;correction[;…]` lines: at each
/// position of the query, its word against the words of the corrections
/// with as many words. A position is a pair only if every such correction
/// changes it, since one that keeps the word accepts it as written.
fn webis_pairs(text: &str) -> Vec<RawPair> {
    let mut pairs = Vec::new();
    for line in text.lines() {
        let mut fields = line.split(';');
        let (Some(_id), Some(query)) = (fields.next(), fields.next()) else {
            continue;
        };
        let words: Vec<&str> = query.split_whitespace().collect();
        let corrections: Vec<Vec<&str>> = fields
            .map(|c| c.split_whitespace().collect::<Vec<_>>())
            .filter(|c| c.len() == words.len())
            .collect();
        if corrections.is_empty() {
            continue;
        }
        for (at, word) in words.iter().enumerate() {
            if corrections.iter().all(|c| c[at] != *word) {
                let mut fixes: Vec<String> =
                    corrections.iter().map(|c| c[at].to_string()).collect();
                fixes.sort();
                fixes.dedup();
                pairs.push((word.to_string(), fixes));
            }
        }
    }
    pairs
}

/// The one token `analyzer` makes of `word`, if it makes exactly one.
fn one_token(analyzer: &dyn Analyzer, word: &str) -> Option<String> {
    let mut tokens = analyzer.analyze(word).ok()?.filter(|t| !t.stopped);
    let token = tokens.next()?;
    tokens.next().is_none().then_some(token.text)
}

/// Raw pairs through the analyzer: a pair is kept when its misspelling and
/// at least one correction are one token each and differ; pairs with the
/// same misspelling are merged. Sorted by misspelling.
fn analyzed_pairs(analyzer: &dyn Analyzer, raw: &[RawPair]) -> Vec<Pair> {
    let mut merged: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (misspelling, corrections) in raw {
        let Some(misspelling) = one_token(analyzer, misspelling) else {
            continue;
        };
        let corrections: BTreeSet<String> = corrections
            .iter()
            .filter_map(|c| one_token(analyzer, c))
            .filter(|c| *c != misspelling)
            .collect();
        if !corrections.is_empty() {
            merged.entry(misspelling).or_default().extend(corrections);
        }
    }
    merged
        .into_iter()
        .map(|(misspelling, corrections)| Pair {
            misspelling,
            corrections,
        })
        .collect()
}

/// 64-bit FNV-1a of `text`'s bytes.
fn fnv1a(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Whether `pair` is in the evaluation half (odd hash) rather than the
/// development half.
fn is_evaluation(pair: &Pair) -> bool {
    !fnv1a(&pair.misspelling).is_multiple_of(2)
}

/// The optimal string alignment distance of `a` and `b`, in code points: the
/// edits are insertions, deletions, substitutions and transpositions of two
/// adjacent characters, and no substring is edited twice.
fn osa_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut rows = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    for (i, row) in rows.iter_mut().enumerate() {
        row[0] = i;
    }
    for (j, cell) in rows[0].iter_mut().enumerate() {
        *cell = j;
    }
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            let mut best = (rows[i - 1][j] + 1)
                .min(rows[i][j - 1] + 1)
                .min(rows[i - 1][j - 1] + cost);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                best = best.min(rows[i - 2][j - 2] + 1);
            }
            rows[i][j] = best;
        }
    }
    rows[a.len()][b.len()]
}

/// A way to order the candidates.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Ranking {
    Lucene,
    Frequency,
    Es,
    EditP(f64),
}

impl Ranking {
    fn name(self) -> &'static str {
        match self {
            Ranking::Lucene => "lucene",
            Ranking::Frequency => "frequency",
            Ranking::Es => "es",
            Ranking::EditP(_) => "edit_p",
        }
    }
}

/// The words of `candidates` in `ranking`'s order. Ties keep Lucene's order
/// (score, then frequency, then the word), so that a ranking differs from
/// Lucene's only where its own key differs.
fn ranked(
    misspelling: &str,
    candidates: &[SuggestWord],
    docs: u64,
    ranking: Ranking,
) -> Vec<String> {
    let mut words: Vec<&SuggestWord> = candidates.iter().collect();
    words.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then(b.freq.cmp(&a.freq))
            .then(a.string.cmp(&b.string))
    });
    let prior = |word: &SuggestWord| (word.freq as f64 + 1.0) / (docs as f64 + 1.0);
    match ranking {
        Ranking::Lucene => {}
        Ranking::Frequency => words.sort_by_key(|word| std::cmp::Reverse(word.freq)),
        Ranking::Es => words.sort_by(|a, b| {
            (f64::from(b.score) * prior(b)).total_cmp(&(f64::from(a.score) * prior(a)))
        }),
        Ranking::EditP(p) => {
            let key = |word: &SuggestWord| {
                prior(word).ln() + osa_distance(misspelling, &word.string) as f64 * p.ln()
            };
            words.sort_by(|a, b| key(b).total_cmp(&key(a)));
        }
    }
    words.into_iter().map(|w| w.string.clone()).collect()
}

/// The rank of the first of `corrections` in `words`, if any.
fn rank_of(words: &[String], corrections: &BTreeSet<String>) -> Option<usize> {
    words.iter().position(|w| corrections.contains(w))
}

/// A pair's outcome: whether its correction is in the index and among the
/// candidates, and the rank of the correction under each ranking.
#[derive(Debug, Clone)]
struct Outcome {
    in_index: bool,
    misspelling_in_index: bool,
    in_pool: bool,
    candidates: Vec<SuggestWord>,
    lucene_5: Option<usize>,
    noisy_5: Option<usize>,
    /// `lucene_5` and `noisy_5` by the internal distance, when
    /// `--distance` names another (Issue #1994).
    internal_5: Option<(Option<usize>, Option<usize>)>,
}

/// A deterministic generator for the bootstrap (SplitMix64).
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// The mean of `diffs` and its 95% interval over `RESAMPLES` resamples with
/// replacement (the 2.5th and 97.5th percentiles), from `seed`.
fn bootstrap(diffs: &[f64], seed: u64) -> (f64, f64, f64) {
    if diffs.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mean = diffs.iter().sum::<f64>() / diffs.len() as f64;
    let mut rng = SplitMix64(seed);
    let mut means: Vec<f64> = (0..RESAMPLES)
        .map(|_| {
            let sum: f64 = (0..diffs.len())
                .map(|_| diffs[(rng.next() % diffs.len() as u64) as usize])
                .sum();
            sum / diffs.len() as f64
        })
        .collect();
    means.sort_by(f64::total_cmp);
    let at = |q: f64| means[(q * (RESAMPLES - 1) as f64).round() as usize];
    (mean, at(0.025), at(0.975))
}

/// The share of `outcomes` whose rank under `ranking` is below `k`, over
/// those whose correction is in the index, with one indicator per such pair.
fn hits(pairs: &[&Pair], outcomes: &[&Outcome], docs: u64, ranking: Ranking, k: usize) -> Vec<f64> {
    pairs
        .iter()
        .zip(outcomes)
        .filter(|(_, outcome)| outcome.in_index)
        .map(|(pair, outcome)| {
            let words = ranked(&pair.misspelling, &outcome.candidates, docs, ranking);
            let hit = rank_of(&words, &pair.corrections).is_some_and(|r| r < k);
            f64::from(u8::from(hit))
        })
        .collect()
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

struct Args {
    docs: usize,
    rebuild: bool,
    json: Option<PathBuf>,
    p: Option<f64>,
    distance: StringDistance,
    word_breaks: bool,
    phrase: bool,
}

fn parse_args() -> Args {
    let mut args = Args {
        docs: 1_000_000,
        rebuild: false,
        json: None,
        p: None,
        distance: StringDistance::Internal,
        word_breaks: false,
        phrase: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--docs" => args.docs = it.next().expect("--docs needs a value").parse().unwrap(),
            "--rebuild" => args.rebuild = true,
            "--word-breaks" => args.word_breaks = true,
            "--phrase" => args.phrase = true,
            "--json" => args.json = Some(PathBuf::from(it.next().expect("--json needs a value"))),
            "--p" => args.p = Some(it.next().expect("--p needs a value").parse().unwrap()),
            "--distance" => {
                args.distance = it
                    .next()
                    .expect("--distance needs a value")
                    .parse()
                    .unwrap_or_else(|err| panic!("{err}"))
            }
            other => panic!("unknown argument {other}"),
        }
    }
    args
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

fn config(docs: usize) -> InvertedIndexConfig {
    InvertedIndexConfig {
        analyzer: Arc::new(StandardAnalyzer::new().expect("standard analyzer")),
        // One segment: one flush, no merge.
        max_buffered_docs: docs + 1,
        max_buffer_memory: usize::MAX,
        max_segments: 1_000,
        ..Default::default()
    }
}

fn open_storage(dir: &Path) -> Arc<dyn Storage> {
    std::fs::create_dir_all(dir).expect("create the index directory");
    Arc::new(FileStorage::new(dir, FileStorageConfig::new(dir)).expect("open the FileStorage"))
}

/// Build the index over the first `docs` passages, or open the cached one.
fn index_for(docs: usize, rebuild: bool) -> InvertedIndex {
    cached_index(&format!("one_{docs}"), config(docs), docs, rebuild)
}

/// An index of the first `docs` passages built with `config` in one
/// segment, cached under `.cache/spelling_ranking_eval/<name>/`.
fn cached_index(
    name: &str,
    config: InvertedIndexConfig,
    docs: usize,
    rebuild: bool,
) -> InvertedIndex {
    let dir = repo_root().join(".cache/spelling_ranking_eval").join(name);
    let marker = dir.join("BUILT");
    if rebuild && dir.exists() {
        std::fs::remove_dir_all(&dir).expect("remove the cached index");
    }
    if marker.exists() {
        eprintln!("[eval] opening the cached index at {}", dir.display());
        return InvertedIndex::open(open_storage(&dir), config).expect("open the cached index");
    }
    if dir.exists() {
        std::fs::remove_dir_all(&dir).expect("remove a partial index");
    }
    let tsv = repo_root().join(".cache/msmarco/collection.tsv");
    let file = std::fs::File::open(&tsv)
        .unwrap_or_else(|e| panic!("{}: {e}; run ./scripts/fetch-msmarco.sh", tsv.display()));
    let started = Instant::now();
    let index = InvertedIndex::create(open_storage(&dir), config).expect("create the index");
    {
        let mut writer = index.writer().expect("open the writer");
        for (i, line) in BufReader::new(file).lines().take(docs).enumerate() {
            let line = line.expect("read a passage");
            let passage = line.split_once('\t').map(|(_, p)| p).unwrap_or(&line);
            writer
                .add_document(Document::builder().add_text(FIELD, passage).build())
                .expect("add a passage");
            if (i + 1) % 100_000 == 0 {
                eprintln!("[eval] {} passages in {:.0?}", i + 1, started.elapsed());
            }
        }
        writer.commit().expect("commit");
    }
    std::fs::write(&marker, b"").expect("write the marker");
    eprintln!("[eval] built in {:.0?}", started.elapsed());
    index
}

fn read_set(name: &str) -> String {
    let path = repo_root().join(".cache/spelling-eval").join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "{}: {e}; run ./scripts/fetch-spelling-eval.sh",
            path.display()
        )
    })
}

fn mode_name(mode: SuggestMode) -> &'static str {
    match mode {
        SuggestMode::WhenNotInIndex => "when_not_in_index",
        SuggestMode::MorePopular => "more_popular",
        SuggestMode::Always => "always",
    }
}

/// A pair that a word break corrects (Issue #1998): a word and the two
/// words it splits into, or two words and the word they join into.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum BreakPair {
    /// A word written as one, and its two parts.
    Split(String, [String; 2]),
    /// Two words written apart, and the word they join into.
    Join([String; 2], String),
}

/// The raw pairs that a word break corrects, before the analyzer, and the
/// number of corrections into three or more words, which are left out.
#[derive(Debug, Default, PartialEq, Eq)]
struct RawBreaks {
    pairs: Vec<BreakPair>,
    longer: usize,
}

impl RawBreaks {
    /// Count `wrong` against `right`, the words that differ: a split or a
    /// join that changes nothing but the spaces is a pair.
    fn add(&mut self, wrong: &[&str], right: &[&str]) {
        match (wrong, right) {
            ([word], [left, rest]) if format!("{left}{rest}") == *word => self.pairs.push(
                BreakPair::Split(word.to_string(), [left.to_string(), rest.to_string()]),
            ),
            ([left, rest], [word]) if format!("{left}{rest}") == *word => self.pairs.push(
                BreakPair::Join([left.to_string(), rest.to_string()], word.to_string()),
            ),
            ([word], parts) if parts.len() > 2 && parts.concat() == *word => self.longer += 1,
            (parts, [word]) if parts.len() > 2 && parts.concat() == *word => self.longer += 1,
            _ => {}
        }
    }
}

/// The Wikipedia list's pairs that a split corrects: a correction of two or
/// more words that join back to the misspelling.
fn wikipedia_breaks(text: &str) -> RawBreaks {
    let mut breaks = RawBreaks::default();
    for (misspelling, corrections) in wikipedia_pairs(text) {
        for correction in &corrections {
            let words: Vec<&str> = correction.split_whitespace().collect();
            if words.len() >= 2 {
                breaks.add(&[misspelling.as_str()], &words);
            }
        }
    }
    breaks
}

/// Webis-QSpell-17's pairs that a split or a join corrects: for each
/// correction with another number of words than its query, the words left
/// after those both share at the start and at the end.
fn webis_breaks(text: &str) -> RawBreaks {
    let mut breaks = RawBreaks::default();
    for line in text.lines() {
        let mut fields = line.split(';');
        let (Some(_id), Some(query)) = (fields.next(), fields.next()) else {
            continue;
        };
        let query: Vec<&str> = query.split_whitespace().collect();
        for correction in fields {
            let words: Vec<&str> = correction.split_whitespace().collect();
            if words.is_empty() || words.len() == query.len() {
                continue;
            }
            let shorter = query.len().min(words.len());
            let head = (0..shorter).take_while(|&i| query[i] == words[i]).count();
            let tail = (0..shorter - head)
                .take_while(|&i| query[query.len() - 1 - i] == words[words.len() - 1 - i])
                .count();
            breaks.add(
                &query[head..query.len() - tail],
                &words[head..words.len() - tail],
            );
        }
    }
    breaks
}

/// Raw word-break pairs through the analyzer: each word one token, and the
/// analyzed parts joining into the analyzed word. Sorted and deduplicated.
fn analyzed_breaks(analyzer: &dyn Analyzer, raw: &[BreakPair]) -> Vec<BreakPair> {
    let token = |word: &str| one_token(analyzer, word);
    let mut pairs: BTreeSet<BreakPair> = BTreeSet::new();
    for pair in raw {
        let analyzed = match pair {
            BreakPair::Split(word, [left, right]) => match (token(word), token(left), token(right))
            {
                (Some(w), Some(l), Some(r)) if format!("{l}{r}") == w => {
                    Some(BreakPair::Split(w, [l, r]))
                }
                _ => None,
            },
            BreakPair::Join([left, right], word) => {
                match (token(left), token(right), token(word)) {
                    (Some(l), Some(r), Some(w)) if format!("{l}{r}") == w => {
                        Some(BreakPair::Join([l, r], w))
                    }
                    _ => None,
                }
            }
        };
        pairs.extend(analyzed);
    }
    pairs.into_iter().collect()
}

/// The tally of one kind of word-break pair (Issue #1998).
#[derive(Default)]
struct BreakTally {
    /// The pairs.
    pairs: usize,
    /// Those the field can correct: both parts, or the joined word, held.
    correctable: usize,
    /// Those whose misspelling the field holds.
    held: usize,
    /// Over the correctable pairs, whether the correction is first.
    top1: Vec<f64>,
    /// Over the correctable pairs, whether it is among the first five.
    top5: Vec<f64>,
}

/// Measure `WordBreakSpellChecker` on one set's `pairs` in one mode
/// (Issue #1998); returns its JSON and prints its lines.
fn evaluate_breaks(
    set: &str,
    mode: SuggestMode,
    pairs: &[BreakPair],
    longer: usize,
    reader: &dyn laurus::lexical::LexicalIndexReader,
) -> serde_json::Value {
    let checker = WordBreakSpellChecker;
    let freq = |word: &str| reader.term_doc_freq(FIELD, word).expect("read a frequency");
    let mut kinds: BTreeMap<&str, BreakTally> = BTreeMap::new();
    for pair in pairs {
        let (kind, held, correctable, rank) = match pair {
            BreakPair::Split(word, parts) => {
                let breaks = checker
                    .suggest_word_breaks(reader, FIELD, word, 5, mode)
                    .expect("suggest breaks");
                let rank = breaks.iter().position(|b| b.parts == *parts);
                (
                    "split",
                    freq(word) > 0,
                    parts.iter().all(|p| freq(p) > 0),
                    rank,
                )
            }
            BreakPair::Join(words, word) => {
                let combinations = checker
                    .suggest_word_combinations(
                        reader,
                        FIELD,
                        &[words[0].as_str(), words[1].as_str()],
                        &[true],
                        5,
                        mode,
                    )
                    .expect("suggest combinations");
                let rank = combinations.iter().position(|c| c.word == *word);
                (
                    "join",
                    words.iter().all(|w| freq(w) > 0),
                    freq(word) > 0,
                    rank,
                )
            }
        };
        let tally = kinds.entry(kind).or_default();
        tally.pairs += 1;
        tally.held += usize::from(held);
        if correctable {
            tally.correctable += 1;
            tally.top1.push(f64::from(u8::from(rank == Some(0))));
            tally
                .top5
                .push(f64::from(u8::from(rank.is_some_and(|r| r < 5))));
        }
    }
    let mut json = serde_json::Map::new();
    for (kind, tally) in kinds {
        let BreakTally {
            pairs: all,
            correctable,
            held,
            top1,
            top5,
        } = tally;
        let (t1, t1_lo, t1_hi) = bootstrap(&top1, SEED);
        let (t5, t5_lo, t5_hi) = bootstrap(&top5, SEED ^ 5);
        println!(
            "{set} {} {kind}: {all} pairs, {correctable} correctable, {held} with the misspelling held; \
             top-1 {:.1}% [{:.1}, {:.1}], top-5 {:.1}% [{:.1}, {:.1}]",
            mode_name(mode),
            t1 * 100.0,
            t1_lo * 100.0,
            t1_hi * 100.0,
            t5 * 100.0,
            t5_lo * 100.0,
            t5_hi * 100.0,
        );
        json.insert(
            kind.to_string(),
            serde_json::json!({
                "pairs": all,
                "correctable": correctable,
                "misspelling_held": held,
                "top1": [t1, t1_lo, t1_hi],
                "top5": [t5, t5_lo, t5_hi],
            }),
        );
    }
    serde_json::json!({
        "set": set,
        "mode": mode_name(mode),
        "longer": longer,
        "kinds": json,
    })
}

/// Measure one set in one mode; returns its JSON and prints its table.
fn evaluate(
    set: &str,
    mode: SuggestMode,
    pairs: &[Pair],
    reader: &dyn laurus::lexical::LexicalIndexReader,
    fixed_p: Option<f64>,
    distance: StringDistance,
) -> serde_json::Value {
    // The pool and `lucene_5` in Lucene's order; `noisy_5` in the default;
    // each scored by `distance`, and, for the comparison, by the internal
    // distance.
    let internal = DirectSpellChecker::default().with_comparator(SuggestWordComparator::Score);
    let internal_noisy = DirectSpellChecker::default();
    let checker = internal.clone().with_string_distance(distance);
    let noisy = internal_noisy.clone().with_string_distance(distance);
    let compared = distance != StringDistance::Internal;
    let docs = reader.doc_count();
    let outcomes: Vec<Outcome> = pairs
        .iter()
        .map(|pair| {
            let freq = |word: &str| reader.term_doc_freq(FIELD, word).expect("read a frequency");
            let candidates = checker
                .suggest_similar(reader, FIELD, &pair.misspelling, POOL, mode)
                .expect("suggest");
            let shown = |checker: &DirectSpellChecker| -> Vec<String> {
                checker
                    .suggest_similar(reader, FIELD, &pair.misspelling, SHOWN, mode)
                    .expect("suggest")
                    .into_iter()
                    .map(|w| w.string)
                    .collect()
            };
            Outcome {
                in_index: pair.corrections.iter().any(|c| freq(c) > 0),
                misspelling_in_index: freq(&pair.misspelling) > 0,
                in_pool: candidates
                    .iter()
                    .any(|w| pair.corrections.contains(&w.string)),
                lucene_5: rank_of(&shown(&checker), &pair.corrections),
                noisy_5: rank_of(&shown(&noisy), &pair.corrections),
                internal_5: compared.then(|| {
                    (
                        rank_of(&shown(&internal), &pair.corrections),
                        rank_of(&shown(&internal_noisy), &pair.corrections),
                    )
                }),
                candidates,
            }
        })
        .collect();

    let split = |evaluation: bool| -> (Vec<&Pair>, Vec<&Outcome>) {
        pairs
            .iter()
            .zip(&outcomes)
            .filter(|(pair, _)| is_evaluation(pair) == evaluation)
            .unzip()
    };
    let (dev_pairs, dev_outcomes) = split(false);
    let (eval_pairs, eval_outcomes) = split(true);

    // The top-1 accuracy of each p on both halves; the p with the best on
    // the development half is the one reported, the smallest such p on a
    // tie. The evaluation half's curve shows how much the choice matters.
    let curve: Vec<(f64, f64, f64)> = P_GRID
        .iter()
        .map(|&p| {
            let top1 = |pairs: &[&Pair], outcomes: &[&Outcome]| {
                mean(&hits(pairs, outcomes, docs, Ranking::EditP(p), 1))
            };
            (
                p,
                top1(&dev_pairs, &dev_outcomes),
                top1(&eval_pairs, &eval_outcomes),
            )
        })
        .collect();
    let tuned = curve
        .iter()
        .fold((P_GRID[0], f64::MIN), |best, &(p, dev, _)| {
            if dev > best.1 { (p, dev) } else { best }
        })
        .0;
    let p = fixed_p.unwrap_or(tuned);

    let in_index: Vec<&Outcome> = eval_outcomes
        .iter()
        .copied()
        .filter(|o| o.in_index)
        .collect();
    let share = |count: usize, of: usize| {
        if of == 0 {
            0.0
        } else {
            count as f64 / of as f64
        }
    };
    let in_index_share = share(in_index.len(), eval_outcomes.len());
    let in_pool_share = share(
        in_index.iter().filter(|o| o.in_pool).count(),
        in_index.len(),
    );
    let misspelling_in_index_share = share(
        eval_outcomes
            .iter()
            .filter(|o| o.misspelling_in_index)
            .count(),
        eval_outcomes.len(),
    );

    println!(
        "\n== {set} / {} : {} pairs ({} evaluation), correction in index {:.1}%, among the \
         candidates {:.1}% of those, misspelling in index {:.1}%, p = {p}, distance {distance}",
        mode_name(mode),
        pairs.len(),
        eval_pairs.len(),
        100.0 * in_index_share,
        100.0 * in_pool_share,
        100.0 * misspelling_in_index_share,
    );
    println!(
        "{:<10} {:>7} {:>7} {:>26} {:>26}",
        "ranking", "top1", "top5", "top1 - lucene [95%]", "top5 - lucene [95%]"
    );
    let base1 = hits(&eval_pairs, &eval_outcomes, docs, Ranking::Lucene, 1);
    let base5 = hits(&eval_pairs, &eval_outcomes, docs, Ranking::Lucene, SHOWN);
    let mut rankings = serde_json::Map::new();
    for ranking in [
        Ranking::Lucene,
        Ranking::Frequency,
        Ranking::Es,
        Ranking::EditP(p),
    ] {
        let top1 = hits(&eval_pairs, &eval_outcomes, docs, ranking, 1);
        let top5 = hits(&eval_pairs, &eval_outcomes, docs, ranking, SHOWN);
        let diff =
            |a: &[f64], b: &[f64]| -> Vec<f64> { a.iter().zip(b).map(|(x, y)| x - y).collect() };
        let (d1, lo1, hi1) = bootstrap(&diff(&top1, &base1), SEED);
        let (d5, lo5, hi5) = bootstrap(&diff(&top5, &base5), SEED);
        println!(
            "{:<10} {:>6.1}% {:>6.1}% {:>+8.1} [{:>+5.1}, {:>+5.1}] {:>+8.1} [{:>+5.1}, {:>+5.1}]",
            ranking.name(),
            100.0 * mean(&top1),
            100.0 * mean(&top5),
            100.0 * d1,
            100.0 * lo1,
            100.0 * hi1,
            100.0 * d5,
            100.0 * lo5,
            100.0 * hi5,
        );
        let all1 = mean(&hits(
            &pairs.iter().collect::<Vec<_>>(),
            &outcomes.iter().collect::<Vec<_>>(),
            docs,
            ranking,
            1,
        ));
        rankings.insert(
            ranking.name().to_string(),
            serde_json::json!({
                "top1": mean(&top1),
                "top5": mean(&top5),
                "top1_diff": [d1, lo1, hi1],
                "top5_diff": [d5, lo5, hi5],
                "top1_all_pairs": all1,
            }),
        );
    }
    // Top-1 and top-5 of a caller's five suggestions, over the pairs whose
    // correction is in the index.
    let shown = |rank: fn(&Outcome) -> Option<usize>| -> (Vec<f64>, Vec<f64>) {
        let in_index = eval_outcomes.iter().filter(|o| o.in_index);
        (
            in_index
                .clone()
                .map(|o| f64::from(u8::from(rank(o) == Some(0))))
                .collect(),
            in_index
                .map(|o| f64::from(u8::from(rank(o).is_some())))
                .collect(),
        )
    };
    let (lucene_5, lucene_5_top5) = shown(|o| o.lucene_5);
    let (noisy_5, noisy_5_top5) = shown(|o| o.noisy_5);
    let (noisy_d, noisy_lo, noisy_hi) = bootstrap(
        &noisy_5
            .iter()
            .zip(&lucene_5)
            .map(|(n, l)| n - l)
            .collect::<Vec<_>>(),
        SEED,
    );
    println!(
        "{:<10} {:>6.1}% {:>6.1}%   (num_sug 5, as a caller gets them)",
        "lucene_5",
        100.0 * mean(&lucene_5),
        100.0 * mean(&lucene_5_top5),
    );
    println!(
        "{:<10} {:>6.1}% {:>6.1}% {:>+8.1} [{:>+5.1}, {:>+5.1}]   (num_sug 5, the default)",
        "noisy_5",
        100.0 * mean(&noisy_5),
        100.0 * mean(&noisy_5_top5),
        100.0 * noisy_d,
        100.0 * noisy_lo,
        100.0 * noisy_hi,
    );
    // Issue #1994: each of a caller's top fives against the internal
    // distance's, on the same pairs.
    let mut internal_json = serde_json::Map::new();
    if compared {
        let (internal_lucene_5, internal_lucene_5_top5) =
            shown(|o| o.internal_5.and_then(|(lucene, _)| lucene));
        let (internal_noisy_5, internal_noisy_5_top5) =
            shown(|o| o.internal_5.and_then(|(_, noisy)| noisy));
        for (name, top1, top5, base1, base5) in [
            (
                "lucene_5",
                &lucene_5,
                &lucene_5_top5,
                &internal_lucene_5,
                &internal_lucene_5_top5,
            ),
            (
                "noisy_5",
                &noisy_5,
                &noisy_5_top5,
                &internal_noisy_5,
                &internal_noisy_5_top5,
            ),
        ] {
            let diff = |a: &[f64], b: &[f64]| -> Vec<f64> {
                a.iter().zip(b).map(|(x, y)| x - y).collect()
            };
            let (d1, lo1, hi1) = bootstrap(&diff(top1, base1), SEED);
            let (d5, lo5, hi5) = bootstrap(&diff(top5, base5), SEED);
            println!(
                "{name:<10} internal {:>5.1}% {:>5.1}%, {distance} - internal: top1 {:>+5.1} \
                 [{:>+5.1}, {:>+5.1}], top5 {:>+5.1} [{:>+5.1}, {:>+5.1}]",
                100.0 * mean(base1),
                100.0 * mean(base5),
                100.0 * d1,
                100.0 * lo1,
                100.0 * hi1,
                100.0 * d5,
                100.0 * lo5,
                100.0 * hi5,
            );
            internal_json.insert(
                name.to_string(),
                serde_json::json!({
                    "internal_top1": mean(base1),
                    "internal_top5": mean(base5),
                    "top1_diff_from_internal": [d1, lo1, hi1],
                    "top5_diff_from_internal": [d5, lo5, hi5],
                }),
            );
        }
    }
    let curve_line: Vec<String> = curve
        .iter()
        .map(|(p, dev, eval)| format!("{p}: {:.1}/{:.1}", 100.0 * dev, 100.0 * eval))
        .collect();
    println!(
        "edit_p top1 by p (development/evaluation %): {}",
        curve_line.join(", ")
    );
    let curve_json: Vec<serde_json::Value> = curve
        .iter()
        .map(|(p, dev, eval)| serde_json::json!({ "p": p, "top1_development": dev, "top1_evaluation": eval }))
        .collect();
    serde_json::json!({
        "p_curve": curve_json,
        "set": set,
        "mode": mode_name(mode),
        "distance": distance.as_str(),
        "against_internal": internal_json,
        "pairs": pairs.len(),
        "evaluation_pairs": eval_pairs.len(),
        "correction_in_index": in_index_share,
        "correction_among_candidates": in_pool_share,
        "misspelling_in_index": misspelling_in_index_share,
        "p": p,
        "rankings": rankings,
        "lucene_5": { "top1": mean(&lucene_5), "top5": mean(&lucene_5_top5) },
        "noisy_5": {
            "top1": mean(&noisy_5),
            "top5": mean(&noisy_5_top5),
            "top1_diff_from_lucene_5": [noisy_d, noisy_lo, noisy_hi],
        },
    })
}

fn main() {
    let args = parse_args();
    let analyzer = StandardAnalyzer::new().expect("standard analyzer");
    if args.word_breaks {
        main_word_breaks(&args, &analyzer);
        return;
    }
    if args.phrase {
        main_phrase(&args);
        return;
    }
    let sets = [
        (
            "wikipedia",
            analyzed_pairs(
                &analyzer,
                &wikipedia_pairs(&read_set("wikipedia-misspellings.txt")),
            ),
        ),
        (
            "webis",
            analyzed_pairs(
                &analyzer,
                &webis_pairs(&read_set("corpus-webis-qspell-17.csv")),
            ),
        ),
    ];
    let index = index_for(args.docs, args.rebuild);
    let reader = index.reader().expect("open a reader");
    eprintln!("[eval] {} documents", reader.doc_count());

    let mut results = Vec::new();
    for (set, pairs) in &sets {
        for mode in [SuggestMode::WhenNotInIndex, SuggestMode::MorePopular] {
            results.push(evaluate(
                set,
                mode,
                pairs,
                reader.as_ref(),
                args.p,
                args.distance,
            ));
        }
    }
    if let Some(path) = args.json {
        let json = serde_json::json!({ "docs": reader.doc_count(), "results": results });
        std::fs::write(
            &path,
            serde_json::to_string_pretty(&json).expect("serialize"),
        )
        .expect("write the JSON");
        eprintln!("[eval] wrote {}", path.display());
    }
}

/// A Webis query read as a whole (Issue #2004): its words, and its
/// corrections of as many words.
type RawPhrase = (Vec<String>, Vec<Vec<String>>);

/// The Webis queries whose corrections keep their number of words.
fn webis_phrases(text: &str) -> Vec<RawPhrase> {
    let mut phrases = Vec::new();
    for line in text.lines() {
        let mut fields = line.split(';');
        let (Some(_id), Some(query)) = (fields.next(), fields.next()) else {
            continue;
        };
        let words: Vec<String> = query.split_whitespace().map(str::to_string).collect();
        let corrections: Vec<Vec<String>> = fields
            .map(|c| c.split_whitespace().map(str::to_string).collect::<Vec<_>>())
            .filter(|c| c.len() == words.len())
            .collect();
        if !corrections.is_empty() {
            phrases.push((words, corrections));
        }
    }
    phrases
}

/// The analyzer of the phrase index's field: regex words, lowercase, and
/// shingles of 2 to 3 words with unigrams.
fn shingle_analyzer() -> Arc<dyn Analyzer> {
    Arc::new(
        PipelineAnalyzer::new(Arc::new(RegexTokenizer::new().expect("regex tokenizer")))
            .add_filter(Arc::new(LowercaseFilter::new()))
            .add_filter(Arc::new(ShingleFilter::new(2, 3).expect("shingle filter"))),
    )
}

/// The words of `text` through `analyzer`, its shingles left out.
fn phrase_words(analyzer: &dyn Analyzer, text: &str) -> Vec<String> {
    analyzer
        .analyze(text)
        .expect("analyze")
        .filter(|token| {
            token.position_increment > 0
                && token.metadata.as_ref().and_then(|m| m.token_type) != Some(TokenType::Shingle)
        })
        .map(|token| token.text)
        .collect()
}

/// A query to correct: its analyzed words, and its corrections.
type Phrase = (Vec<String>, BTreeSet<Vec<String>>);

/// The phrases of `raw` through `analyzer`: two words or more, each
/// correction as many words and different; queries with the same words
/// merged.
fn analyzed_phrases(analyzer: &dyn Analyzer, raw: &[RawPhrase]) -> Vec<Phrase> {
    let mut merged: BTreeMap<Vec<String>, BTreeSet<Vec<String>>> = BTreeMap::new();
    for (words, corrections) in raw {
        let query = phrase_words(analyzer, &words.join(" "));
        if query.len() < 2 {
            continue;
        }
        for correction in corrections {
            let fixed = phrase_words(analyzer, &correction.join(" "));
            if fixed.len() == query.len() && fixed != query {
                merged.entry(query.clone()).or_default().insert(fixed);
            }
        }
    }
    merged.into_iter().collect()
}

/// The index of the phrase evaluation: the passages in one field analyzed
/// with shingles, built once and cached.
fn phrase_index_for(docs: usize, rebuild: bool) -> InvertedIndex {
    let config = InvertedIndexConfig {
        analyzer: shingle_analyzer(),
        ..config(docs)
    };
    cached_index(&format!("phrase_{docs}"), config, docs, rebuild)
}

/// A field's total term frequencies, read from a reader (Issue #2004).
struct FieldFrequencies<'r> {
    reader: &'r dyn LexicalIndexReader,
    field: &'r str,
}

impl TermFrequencies for FieldFrequencies<'_> {
    fn total_frequency(&self, term: &str) -> laurus::Result<u64> {
        Ok(self
            .reader
            .term_info(self.field, term)?
            .map_or(0, |info| info.total_freq))
    }
}

/// The language model's statistics of `field`: its total term
/// occurrences, and its distinct terms with one segment, the number of
/// documents with several, as `Engine::suggest_phrase` takes them.
fn model_statistics(reader: &dyn LexicalIndexReader, field: &str) -> (u64, u64) {
    let stats = reader
        .field_stats(field)
        .expect("field stats")
        .expect("the field's stats");
    let single = reader
        .as_any()
        .downcast_ref::<InvertedIndexReader>()
        .is_some_and(|inverted| inverted.segment_count() == 1);
    let distinct = if single {
        stats.unique_terms
    } else {
        reader.max_doc()
    };
    (stats.total_terms, distinct)
}

/// The first collation a search's spell correction with a language model
/// tries (Issue #2004): each word's choices are its suggestions, which a
/// word the index holds gets only in `Always`, and the word as written; the
/// best combination that changes a word, with no limit on how many. The
/// words are plain words of the query, so no suggestion is left out for the
/// grammar, as the engine leaves out one it would read differently; and the
/// word as written is the last choice, which only breaks ties.
fn ranked_collation<F: TermFrequencies + ?Sized>(
    model: &LanguageModel<'_, F>,
    query: &[String],
    suggestions: &[Vec<SuggestWord>],
) -> Vec<String> {
    let positions: Vec<Vec<Choice>> = query
        .iter()
        .zip(suggestions)
        .map(|(word, suggested)| {
            let mut choices: Vec<Choice> = suggested
                .iter()
                .filter(|s| s.string != *word)
                .map(|s| Choice {
                    words: vec![s.string.clone()],
                    channel: f64::from(s.score),
                    change: true,
                })
                .collect();
            choices.push(Choice {
                words: vec![word.clone()],
                channel: 0.95,
                change: false,
            });
            choices
        })
        .collect();
    let search = ChoiceSearch {
        most_changes: positions.len(),
        size: 1,
        require_change: true,
    };
    let ranking = search
        .best(model, &positions, MAX_STEPS, || Ok(()))
        .expect("rank the collations");
    ranking.best.first().map_or_else(
        || query.to_vec(),
        |best| {
            best.choices
                .iter()
                .zip(&positions)
                .map(|(&choice, choices)| choices[choice].words.join(" "))
                .collect()
        },
    )
}

/// The share of `hits` and its 95% interval, as fractions.
fn share(hits: &[f64], seed: u64) -> serde_json::Value {
    let (mean, lo, hi) = bootstrap(hits, seed);
    serde_json::json!({ "share": mean, "lo": lo, "hi": hi })
}

fn main_phrase(args: &Args) {
    let analyzer = shingle_analyzer();
    let phrases = analyzed_phrases(
        analyzer.as_ref(),
        &webis_phrases(&read_set("corpus-webis-qspell-17.csv")),
    );
    let index = phrase_index_for(args.docs, args.rebuild);
    let reader = index.reader().expect("open a reader");
    // The first collation over the field a search would correct: the
    // standard analyzer's, without shingles among the candidates.
    let plain_index = index_for(args.docs, args.rebuild);
    let plain_reader = plain_index.reader().expect("open a reader");
    let standard = StandardAnalyzer::new().expect("standard analyzer");
    eprintln!(
        "[eval] {} documents, {} queries",
        reader.doc_count(),
        phrases.len()
    );
    let first = DirectSpellChecker::default().with_lower_case_terms(false);
    let phrase_checker = DirectSpellChecker::default()
        .with_comparator(SuggestWordComparator::Score)
        .with_lower_case_terms(false);
    let corrector = |suggest_mode| PhraseCorrector {
        checker: &phrase_checker,
        num_sug: 5,
        suggest_mode,
        separator: " ",
        gram_size: 3,
        smoothing: Smoothing::default(),
        channel: NoisyChannel {
            real_word_error_likelihood: 0.95,
            max_errors: 0.5,
            confidence: 1.0,
            size: 5,
        },
    };
    let modes = [SuggestMode::WhenNotInIndex, SuggestMode::Always];
    // Issue #2004: the language model of a search's spell correction, over
    // the field of shingles, its words' suggestions from the standard field.
    let frequencies = FieldFrequencies {
        reader: reader.as_ref(),
        field: FIELD,
    };
    let (vocabulary, distinct) = model_statistics(reader.as_ref(), FIELD);
    let model = LanguageModel::new(
        &frequencies,
        " ",
        3,
        vocabulary,
        distinct,
        Smoothing::default(),
    );
    let mut base = Vec::new();
    let mut base_plain = Vec::new();
    let mut hits = vec![Vec::new(); modes.len()];
    let mut ranked_hits = vec![Vec::new(); modes.len()];
    let mut micros = vec![Vec::new(); modes.len()];
    let mut ranked_micros = vec![Vec::new(); modes.len()];
    let mut correctable = Vec::new();
    for (query, corrections) in &phrases {
        let held = corrections.iter().any(|correction| {
            correction.iter().all(|word| {
                reader
                    .term_doc_freq(FIELD, word)
                    .map(|df| df > 0)
                    .unwrap_or(false)
            })
        });
        correctable.push(held);
        let collation: Vec<String> = query
            .iter()
            .map(|word| {
                first
                    .suggest_similar(reader.as_ref(), FIELD, word, 1, SuggestMode::WhenNotInIndex)
                    .expect("suggest")
                    .first()
                    .map_or_else(|| word.clone(), |s| s.string.clone())
            })
            .collect();
        base.push(f64::from(u8::from(corrections.contains(&collation))));
        // A word the standard analyzer drops (a stop word) or changes is
        // left as written, as a search's spell correction leaves it.
        let checked = |word: &String| {
            let tokens: Vec<String> = standard
                .analyze(word)
                .expect("analyze")
                .map(|token| token.text)
                .collect();
            tokens.len() == 1 && tokens[0] == *word
        };
        let plain_collation: Vec<String> = query
            .iter()
            .map(|word| {
                if !checked(word) {
                    return word.clone();
                }
                first
                    .suggest_similar(
                        plain_reader.as_ref(),
                        FIELD,
                        word,
                        1,
                        SuggestMode::WhenNotInIndex,
                    )
                    .expect("suggest")
                    .first()
                    .map_or_else(|| word.clone(), |s| s.string.clone())
            })
            .collect();
        base_plain.push(f64::from(u8::from(corrections.contains(&plain_collation))));
        for (at, &mode) in modes.iter().enumerate() {
            // Issue #2004: 5 suggestions per word from the standard field,
            // the collations ordered by the language model.
            let started = Instant::now();
            let suggestions: Vec<Vec<SuggestWord>> = query
                .iter()
                .map(|word| {
                    if !checked(word) {
                        return Vec::new();
                    }
                    first
                        .suggest_similar(plain_reader.as_ref(), FIELD, word, 5, mode)
                        .expect("suggest")
                })
                .collect();
            let top = ranked_collation(&model, query, &suggestions);
            ranked_micros[at].push(started.elapsed().as_secs_f64() * 1e6);
            ranked_hits[at].push(f64::from(u8::from(corrections.contains(&top))));
            let started = Instant::now();
            let found = corrector(mode)
                .corrections(reader.as_ref(), FIELD, query, &[], || Ok(()))
                .expect("phrase corrections");
            micros[at].push(started.elapsed().as_secs_f64() * 1e6);
            let top = found
                .first()
                .map_or_else(|| query.clone(), |c| c.words.clone());
            hits[at].push(f64::from(u8::from(corrections.contains(&top))));
        }
    }
    let pick = |values: &[f64], only: bool| -> Vec<f64> {
        values
            .iter()
            .zip(&correctable)
            .filter(|(_, held)| !only || **held)
            .map(|(v, _)| *v)
            .collect()
    };
    let mut results = Vec::new();
    for only in [false, true] {
        let base_hits = pick(&base, only);
        let plain_hits = pick(&base_plain, only);
        let mut row = serde_json::json!({
            "queries": if only { "correctable" } else { "all" },
            "count": base_hits.len(),
            "first_collation": share(&base_hits, SEED),
            "first_collation_plain": share(&plain_hits, SEED ^ 21),
        });
        for (at, mode) in modes.iter().enumerate() {
            let mode_hits = pick(&hits[at], only);
            let diffs: Vec<f64> = mode_hits
                .iter()
                .zip(&base_hits)
                .map(|(a, b)| a - b)
                .collect();
            let plain_diffs: Vec<f64> = mode_hits
                .iter()
                .zip(&plain_hits)
                .map(|(a, b)| a - b)
                .collect();
            row[format!("phrase_{mode:?}")] = serde_json::json!({
                "top1": share(&mode_hits, SEED ^ (at as u64 + 1)),
                "minus_first_collation": share(&diffs, SEED ^ (at as u64 + 11)),
                "minus_first_collation_plain": share(&plain_diffs, SEED ^ (at as u64 + 31)),
            });
            let ranked = pick(&ranked_hits[at], only);
            let ranked_diffs: Vec<f64> =
                ranked.iter().zip(&plain_hits).map(|(a, b)| a - b).collect();
            row[format!("ranked_collation_{mode:?}")] = serde_json::json!({
                "top1": share(&ranked, SEED ^ (at as u64 + 41)),
                "minus_first_collation_plain": share(&ranked_diffs, SEED ^ (at as u64 + 51)),
            });
        }
        eprintln!("[eval] {row}");
        results.push(row);
    }
    let mut times = serde_json::Map::new();
    for (at, mode) in modes.iter().enumerate() {
        for (name, samples) in [("", &micros[at]), ("ranked_collation_", &ranked_micros[at])] {
            let mut sorted = samples.clone();
            if sorted.is_empty() {
                continue;
            }
            sorted.sort_by(f64::total_cmp);
            let q = |f: f64| sorted[((sorted.len() - 1) as f64 * f).round() as usize];
            times.insert(
                format!("{name}{mode:?}"),
                serde_json::json!({ "median_us": q(0.5), "p90_us": q(0.9), "max_us": q(1.0) }),
            );
        }
    }
    eprintln!(
        "[eval] phrase times {}",
        serde_json::Value::Object(times.clone())
    );
    if let Some(path) = &args.json {
        let json = serde_json::json!({
            "docs": reader.doc_count(),
            "phrase": results,
            "times": times,
        });
        std::fs::write(
            path,
            serde_json::to_string_pretty(&json).expect("serialize"),
        )
        .expect("write the JSON");
        eprintln!("[eval] wrote {}", path.display());
    }
}

/// `--word-breaks` (Issue #1998): measure `WordBreakSpellChecker` on both
/// sets' split and join pairs, in `WhenNotInIndex` and `Always`.
fn main_word_breaks(args: &Args, analyzer: &dyn Analyzer) {
    let sets = [
        (
            "wikipedia",
            wikipedia_breaks(&read_set("wikipedia-misspellings.txt")),
        ),
        (
            "webis",
            webis_breaks(&read_set("corpus-webis-qspell-17.csv")),
        ),
    ];
    let index = index_for(args.docs, args.rebuild);
    let reader = index.reader().expect("open a reader");
    eprintln!("[eval] {} documents", reader.doc_count());
    let mut results = Vec::new();
    for (set, raw) in &sets {
        let pairs = analyzed_breaks(analyzer, &raw.pairs);
        for mode in [SuggestMode::WhenNotInIndex, SuggestMode::Always] {
            results.push(evaluate_breaks(
                set,
                mode,
                &pairs,
                raw.longer,
                reader.as_ref(),
            ));
        }
    }
    if let Some(path) = &args.json {
        let json = serde_json::json!({ "docs": reader.doc_count(), "word_breaks": results });
        std::fs::write(
            path,
            serde_json::to_string_pretty(&json).expect("serialize"),
        )
        .expect("write the JSON");
        eprintln!("[eval] wrote {}", path.display());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(words: &[&str]) -> BTreeSet<String> {
        words.iter().map(|w| w.to_string()).collect()
    }

    #[test]
    fn wikipedia_lines_give_every_correction() {
        let text =
            "<pre>\n abandonned->abandoned\n buring->burin, burning, during\nno arrow\n</pre>";
        assert_eq!(
            wikipedia_pairs(text),
            vec![
                ("abandonned".to_string(), vec!["abandoned".to_string()]),
                (
                    "buring".to_string(),
                    vec![
                        "burin".to_string(),
                        "burning".to_string(),
                        "during".to_string()
                    ]
                ),
            ]
        );
    }

    /// Issue #2004: a Webis query is read as a whole, with its corrections
    /// of as many words; through the analyzer, one-word queries and
    /// corrections that change nothing or the number of words are left out.
    #[test]
    fn webis_phrases_are_read_as_wholes() {
        let text = "1;atomc bomb;atomic bomb\n2;icecream;ice cream\n3;New York;new york\n4;nyc;new york city\n";
        let raw = webis_phrases(text);
        assert_eq!(raw.len(), 2);
        let phrases = analyzed_phrases(shingle_analyzer().as_ref(), &raw);
        assert_eq!(phrases.len(), 1);
        let (query, corrections) = &phrases[0];
        assert_eq!(query, &["atomc", "bomb"]);
        assert_eq!(
            corrections.iter().collect::<Vec<_>>(),
            [&vec!["atomic".to_string(), "bomb".to_string()]]
        );
    }

    /// Issue #2004: the phrase index's analyzer gives one word per position.
    #[test]
    fn phrase_words_leave_out_shingles() {
        assert_eq!(
            phrase_words(shingle_analyzer().as_ref(), "The Atomic Bomb"),
            ["the", "atomic", "bomb"]
        );
    }

    #[test]
    fn webis_takes_only_positions_every_correction_changes() {
        // A correction with another number of words is left out; a
        // position that one correction keeps is accepted as written.
        let text = "1;helo wrld foo;hello world foo;helo word foo;hello wrld foo bar\n\
                    2;nothing wrong;nothing wrong\n\
                    3;split it;sp lit it";
        assert_eq!(
            webis_pairs(text),
            vec![(
                "wrld".to_string(),
                vec!["word".to_string(), "world".to_string()]
            )]
        );
    }

    #[test]
    fn the_analyzer_keeps_one_token_pairs_and_merges_misspellings() {
        let analyzer = StandardAnalyzer::new().unwrap();
        let raw = vec![
            ("Helo".to_string(), vec!["hello".to_string()]),
            (
                "helo".to_string(),
                vec!["halo".to_string(), "two words".to_string()],
            ),
            ("two words".to_string(), vec!["x".to_string()]),
            ("same".to_string(), vec!["Same".to_string()]),
        ];
        assert_eq!(
            analyzed_pairs(&analyzer, &raw),
            vec![Pair {
                misspelling: "helo".to_string(),
                corrections: set(&["halo", "hello"]),
            }]
        );
    }

    #[test]
    fn osa_counts_a_transposition_as_one_edit() {
        assert_eq!(osa_distance("teh", "the"), 1);
        assert_eq!(osa_distance("recieve", "receive"), 1);
        assert_eq!(osa_distance("helo", "hello"), 1);
        assert_eq!(osa_distance("kitten", "sitting"), 3);
        assert_eq!(osa_distance("", "abc"), 3);
        // Not Damerau's unrestricted distance: "ca" -> "abc" is 3, not 2.
        assert_eq!(osa_distance("ca", "abc"), 3);
    }

    fn word(string: &str, score: f32, freq: u64) -> SuggestWord {
        SuggestWord {
            string: string.to_string(),
            score,
            freq,
        }
    }

    #[test]
    fn each_ranking_orders_by_its_key_and_breaks_ties_as_lucene() {
        // "helo": hello is one edit at a high frequency, halo one edit at
        // a low one, help one edit at the same score as halo.
        let candidates = vec![
            word("halo", 0.75, 5),
            word("hello", 0.75, 500),
            word("held", 0.75, 50),
            word("hero", 0.75, 50),
            word("he", 0.5, 10_000),
        ];
        let docs = 100_000;
        assert_eq!(
            ranked("helo", &candidates, docs, Ranking::Lucene),
            ["hello", "held", "hero", "halo", "he"]
        );
        assert_eq!(
            ranked("helo", &candidates, docs, Ranking::Frequency),
            ["he", "hello", "held", "hero", "halo"]
        );
        // es: 0.5 * 10001 = 5000.5 against 0.75 * 501 = 375.75.
        assert_eq!(ranked("helo", &candidates, docs, Ranking::Es)[0], "he");
        // With p small, an edit outweighs a lot of frequency: "he", two
        // edits (ln 0.100 + 2 ln 0.001 = -16.1), falls below the frequent
        // one-edit words but stays above the rare "halo" (ln 0.00006 +
        // ln 0.001 = -16.6). Ties ("held", "hero") keep Lucene's order.
        assert_eq!(
            ranked("helo", &candidates, docs, Ranking::EditP(0.001)),
            ["hello", "held", "hero", "he", "halo"]
        );
        // With p large, frequency wins.
        assert_eq!(
            ranked("helo", &candidates, docs, Ranking::EditP(0.3))[0],
            "he"
        );
    }

    #[test]
    fn rank_of_takes_any_correction() {
        let words: Vec<String> = ["a", "b", "c"].iter().map(|w| w.to_string()).collect();
        assert_eq!(rank_of(&words, &set(&["c", "b"])), Some(1));
        // The first correction in the set's order, "aa", is not among the
        // words; the second is.
        assert_eq!(rank_of(&words, &set(&["c", "aa"])), Some(2));
        assert_eq!(rank_of(&words, &set(&["z"])), None);
    }

    #[test]
    fn the_split_is_fixed_by_the_misspelling() {
        let pair = |m: &str| Pair {
            misspelling: m.to_string(),
            corrections: set(&["x"]),
        };
        // FNV-1a of "a" is 0xaf63dc4c8601ec8c (even), of "b" 0xaf63df4c8601f1a5
        // (odd).
        assert_eq!(fnv1a("a"), 0xaf63_dc4c_8601_ec8c);
        assert!(!is_evaluation(&pair("a")));
        assert!(is_evaluation(&pair("b")));
    }

    #[test]
    fn the_bootstrap_is_repeatable_and_brackets_the_mean() {
        let diffs: Vec<f64> = (0..200).map(|i| f64::from(u8::from(i % 4 == 0))).collect();
        let (mean, lo, hi) = bootstrap(&diffs, SEED);
        assert_eq!((mean, lo, hi), bootstrap(&diffs, SEED));
        assert!((mean - 0.25).abs() < 1e-12);
        assert!(lo < mean && mean < hi, "{lo} {mean} {hi}");
        assert_eq!(bootstrap(&[], SEED), (0.0, 0.0, 0.0));
        // A constant difference has no spread.
        assert_eq!(bootstrap(&[1.0; 10], SEED), (1.0, 1.0, 1.0));
    }

    #[test]
    fn an_index_of_a_few_passages_is_evaluated_end_to_end() {
        use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage, config(10)).unwrap();
        {
            let mut writer = index.writer().unwrap();
            for text in [
                "hello world",
                "hello there",
                "world peace",
                "help me",
                "abcdefgg",
                "abcdefhg",
            ] {
                writer
                    .add_document(Document::builder().add_text(FIELD, text).build())
                    .unwrap();
            }
            writer.commit().unwrap();
        }
        let reader = index.reader().unwrap();
        let pairs = vec![
            Pair {
                misspelling: "helo".to_string(),
                corrections: set(&["hello"]),
            },
            Pair {
                misspelling: "wrold".to_string(),
                corrections: set(&["world"]),
            },
        ];
        let evaluated = |pairs: &[Pair], distance: StringDistance| {
            evaluate(
                "synthetic",
                SuggestMode::WhenNotInIndex,
                pairs,
                reader.as_ref(),
                None,
                distance,
            )
        };
        let result = evaluated(&pairs, StringDistance::Internal);
        assert_eq!(result["pairs"], 2);
        assert_eq!(result["rankings"]["lucene"]["top1_all_pairs"], 1.0);
        assert_eq!(result["distance"], "internal");
        assert_eq!(result["against_internal"], serde_json::json!({}));

        // Issue #1994: another distance is compared with the internal one.
        // For "abcdefgh", both terms are one edit away with one document
        // each, so the internal distance puts "abcdefgg" first in term order
        // and Jaro-Winkler "abcdefhg" (0.983 against 0.975), the correction.
        let swapped = Pair {
            misspelling: "abcdefgh".to_string(),
            corrections: set(&["abcdefhg"]),
        };
        assert!(
            is_evaluation(&swapped),
            "the pair must be in the evaluation half"
        );
        let with_swap = [pairs.clone(), vec![swapped]].concat();
        let result = evaluated(&with_swap, StringDistance::JaroWinkler);
        assert_eq!(result["distance"], "jaro_winkler");
        for top5 in ["lucene_5", "noisy_5"] {
            let gain = &result["against_internal"][top5]["top1_diff_from_internal"][0];
            assert!(gain.as_f64().unwrap() > 0.0, "{top5}: {result}");
        }
    }

    /// Issue #1998: the pairs a word break corrects, from both sets: a split
    /// or a join that changes only the spaces; a correction into three or
    /// more words is counted and left out, and one that changes a letter
    /// is not a pair.
    #[test]
    fn word_break_pairs_change_only_the_spaces() {
        let wikipedia = wikipedia_breaks(
            "alot->a lot\naboutit->about it, about\nalotof->a lot of\nshouldnt->should not\n",
        );
        assert_eq!(
            wikipedia.pairs,
            [
                BreakPair::Split("alot".into(), ["a".into(), "lot".into()]),
                BreakPair::Split("aboutit".into(), ["about".into(), "it".into()]),
            ]
        );
        assert_eq!(wikipedia.longer, 1);
        let webis = webis_breaks(
            "1;cheap highschool books;cheap high school books\n\
             2;pick up truck;pickup truck;pick up truck\n\
             3;nyc hotels;new york city hotels\n\
             4;e cards;e-cards\n",
        );
        assert_eq!(
            webis.pairs,
            [
                BreakPair::Split("highschool".into(), ["high".into(), "school".into()]),
                BreakPair::Join(["pick".into(), "up".into()], "pickup".into()),
            ]
        );
        assert_eq!(webis.longer, 0);
    }

    /// Issue #1998: through the analyzer, each word one token and the parts
    /// joining into the word; duplicates merged.
    #[test]
    fn word_break_pairs_are_analyzed() {
        let analyzer = StandardAnalyzer::new().unwrap();
        let raw = [
            BreakPair::Split("HighSchool".into(), ["High".into(), "School".into()]),
            BreakPair::Split("highschool".into(), ["high".into(), "school".into()]),
            BreakPair::Join(["Ice".into(), "Cream".into()], "icecream".into()),
            // A stop word, which the analyzer drops, as it does in a query.
            BreakPair::Join(["pick".into(), "up".into()], "pickup".into()),
            // Two tokens.
            BreakPair::Split("high-school".into(), ["high".into(), "school".into()]),
            // A stop word.
            BreakPair::Split("alot".into(), ["a".into(), "lot".into()]),
        ];
        assert_eq!(
            analyzed_breaks(&analyzer, &raw),
            [
                BreakPair::Split("highschool".into(), ["high".into(), "school".into()]),
                BreakPair::Join(["ice".into(), "cream".into()], "icecream".into()),
            ]
        );
    }

    /// Issue #1998: the word-break measurement end to end, on a few passages.
    #[test]
    fn word_breaks_are_evaluated_end_to_end() {
        use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};

        let storage: Arc<dyn Storage> =
            Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage, config(10)).unwrap();
        {
            let mut writer = index.writer().unwrap();
            for text in ["high school", "pickup truck", "ice cream"] {
                writer
                    .add_document(Document::builder().add_text(FIELD, text).build())
                    .unwrap();
            }
            writer.commit().unwrap();
        }
        let reader = index.reader().unwrap();
        let pairs = [
            BreakPair::Split("highschool".into(), ["high".into(), "school".into()]),
            BreakPair::Split("icecreams".into(), ["ice".into(), "creams".into()]),
            BreakPair::Join(["pick".into(), "up".into()], "pickup".into()),
        ];
        let result = evaluate_breaks(
            "synthetic",
            SuggestMode::WhenNotInIndex,
            &pairs,
            2,
            reader.as_ref(),
        );
        assert_eq!(result["longer"], 2);
        let split = &result["kinds"]["split"];
        assert_eq!(split["pairs"], 2);
        // "creams" is not held, so only "highschool" can be corrected.
        assert_eq!(split["correctable"], 1);
        assert_eq!(split["top1"][0], 1.0);
        let join = &result["kinds"]["join"];
        assert_eq!(join["pairs"], 1);
        assert_eq!(join["correctable"], 1);
        assert_eq!(join["misspelling_held"], 0);
        assert_eq!(join["top1"][0], 1.0);
    }
}
