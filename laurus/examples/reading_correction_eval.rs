//! Issue #2019: how well the language model corrects a Japanese word typed
//! with the wrong kanji for its reading, from the terms that read as it
//! does, against edit distance alone.
//!
//! Builds an inverted index over Japanese Wikipedia, one article per
//! document in one field, `body`, analyzed by an NFKC char filter, a
//! Lindera tokenizer that gives readings (`--dict`, `--reading`), a
//! lowercase filter and a shingle filter (bigrams with unigrams), with
//! `readings` on, and caches it under `--work`, committing every 100,000
//! articles with a writer buffer of 8 GiB. The data come from
//! `./scripts/fetch-japanese-reading-eval.sh`: the articles as
//! `jawiki.jsonl`, and the test files of the Japanese Wikipedia Typo
//! Dataset (JWTD) v1 and v2. Neither is committed.
//!
//! The pairs are JWTD's sentence pairs whose difference, once the tokens
//! they share at both ends are taken off, is one token on each side: v1's
//! `kanji-conversion` pairs, v2's pairs with one difference of category
//! `kanji-conversion_a` (the same reading) and, as a control,
//! `kanji-conversion_b` (a near reading). A pair repeated after NFKC is
//! counted once. A pair is evaluated when the field holds its intended
//! word.
//!
//! Each pair is the phrase of the typed word w and the tokens before and
//! after it, and the phrase with the intended word g in its place.
//! [`PhraseCorrector`] corrects both, with the default checker
//! (`WhenNotInIndex`, 5 candidates), a bigram language model of `body`,
//! `real_word_error_likelihood` 0.95 and one change at most, two ways:
//! `edit`, the checker's candidates alone, and `readings`, with the terms
//! that read as each word does as well. For each `confidence`, top-1 is the
//! share of pairs whose best correction that changes w puts g there, and
//! false corrections the share of pairs where some correction changes g in
//! the correct phrase. The main set is v1 and v2's `kanji-conversion_a`.
//!
//! Usage:
//!
//! ```text
//! cargo run --release -p laurus --example reading_correction_eval -- \
//!     [--dict embedded://ipadic] [--reading reading] [--limit N] \
//!     [--data .cache/japanese-reading-eval] [--work <dir>]
//! ```
//!
//! UniDic reads with `--dict <a UniDic dictionary directory> --reading
//! phonological_surface_form`. The results go to `<work>/results.json`.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use laurus::Document;
use laurus::analysis::analyzer::analyzer::Analyzer;
use laurus::analysis::analyzer::pipeline::PipelineAnalyzer;
use laurus::analysis::char_filter::unicode_normalize::{
    NormalizationForm, UnicodeNormalizationCharFilter,
};
use laurus::analysis::token_filter::lowercase::LowercaseFilter;
use laurus::analysis::token_filter::shingle::ShingleFilter;
use laurus::analysis::tokenizer::lindera::LinderaTokenizer;
use laurus::lexical::core::field::{FieldOption, TextOption};
use laurus::lexical::index::LexicalIndex;
use laurus::lexical::index::inverted::InvertedIndex;
use laurus::lexical::{InvertedIndexConfig, LexicalIndexReader};
use laurus::spelling::{DirectSpellChecker, NoisyChannel, PhraseCorrector, Smoothing, SuggestMode};
use laurus::storage::Storage;
use laurus::storage::file::{FileStorage, FileStorageConfig};
use unicode_normalization::UnicodeNormalization;

const FIELD: &str = "body";
/// The confidences counted.
const CONFIDENCES: [f64; 4] = [1.0, 2.0, 5.0, 10.0];
/// Documents buffered between commits while the index is built.
const BATCH: usize = 100_000;
/// The writer's buffer: large enough that a batch is flushed as one
/// segment, not as thousands of small ones that each query has to visit.
const BUFFER_MEMORY: usize = 8 << 30;

struct Args {
    dict: String,
    reading: String,
    limit: usize,
    data: PathBuf,
    work: PathBuf,
}

fn parse_args() -> Args {
    let mut args = Args {
        dict: "embedded://ipadic".to_string(),
        reading: "reading".to_string(),
        limit: usize::MAX,
        data: PathBuf::from(".cache/japanese-reading-eval"),
        work: PathBuf::new(),
    };
    let mut work = None;
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().unwrap_or_else(|| panic!("{flag} needs a value"));
        match flag.as_str() {
            "--dict" => args.dict = value(),
            "--reading" => args.reading = value(),
            "--limit" => args.limit = value().parse().expect("--limit is a number"),
            "--data" => args.data = PathBuf::from(value()),
            "--work" => work = Some(PathBuf::from(value())),
            other => panic!("unknown argument {other}"),
        }
    }
    args.work = work.unwrap_or_else(|| {
        let name: String = format!("{}-{}", args.dict, args.reading)
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let limit = if args.limit == usize::MAX {
            "all".to_string()
        } else {
            args.limit.to_string()
        };
        args.data.join(format!("index-{name}-{limit}"))
    });
    args
}

/// The analysis of the field's words: NFKC, Lindera with readings,
/// lowercase.
fn word_analyzer(args: &Args) -> PipelineAnalyzer {
    let tokenizer = LinderaTokenizer::new("normal", &args.dict, None)
        .expect("the Lindera tokenizer")
        .with_reading(&args.reading)
        .expect("the reading field");
    PipelineAnalyzer::new(Arc::new(tokenizer))
        .add_char_filter(Arc::new(UnicodeNormalizationCharFilter::new(
            NormalizationForm::NFKC,
        )))
        .add_filter(Arc::new(LowercaseFilter::new()))
}

fn index_config(args: &Args) -> InvertedIndexConfig {
    let analyzer = word_analyzer(args).add_filter(Arc::new(
        ShingleFilter::new(2, 2).expect("the shingle filter"),
    ));
    let mut fields = HashMap::new();
    fields.insert(
        FIELD.to_string(),
        FieldOption::Text(TextOption::default().stored(false).readings(true)),
    );
    InvertedIndexConfig {
        analyzer: Arc::new(analyzer),
        fields,
        max_buffered_docs: BATCH,
        max_buffer_memory: BUFFER_MEMORY,
        ..Default::default()
    }
}

fn storage(dir: &Path) -> Arc<dyn Storage> {
    std::fs::create_dir_all(dir).expect("create the index directory");
    Arc::new(FileStorage::new(dir, FileStorageConfig::new(dir)).expect("open the FileStorage"))
}

/// The index of `--work`, built first when it is not there.
fn index(args: &Args) -> InvertedIndex {
    let dir = args.work.join("index");
    let built = args.work.join("BUILT");
    if built.exists() {
        return InvertedIndex::open(storage(&dir), index_config(args)).expect("open the index");
    }
    assert!(
        !dir.exists(),
        "{} exists without BUILT; remove it first",
        dir.display()
    );
    let index = InvertedIndex::create(storage(&dir), index_config(args)).expect("create the index");
    let mut writer = index.writer().expect("open the writer");
    let started = Instant::now();
    let corpus = args.data.join("jawiki.jsonl");
    let file = File::open(&corpus).unwrap_or_else(|e| panic!("{}: {e}", corpus.display()));
    let mut articles = 0usize;
    for line in BufReader::new(file).lines().take(args.limit) {
        let line = line.expect("read an article");
        let row: serde_json::Value = serde_json::from_str(&line).expect("an article");
        let text = row["text"].as_str().expect("the article's text");
        writer
            .add_document(Document::builder().add_text(FIELD, text).build())
            .expect("add an article");
        articles += 1;
        if articles.is_multiple_of(BATCH) {
            writer.commit().expect("commit");
            writer = index.writer().expect("open the writer");
            eprintln!("{articles} articles in {:.0?}", started.elapsed());
        }
    }
    writer.commit().expect("commit");
    let seconds = started.elapsed().as_secs_f64();
    eprintln!("indexed {articles} articles in {seconds:.0} s");
    std::fs::write(&built, format!("{articles} articles in {seconds:.0} s\n"))
        .expect("write BUILT");
    index
}

/// Each pair's set, whether the best change of w is g, and whether g is
/// changed in the correct phrase, per method and confidence.
type Outcomes<'a> = HashMap<(&'a str, usize), Vec<(&'a str, bool, bool)>>;

/// One word of a sentence: its text as the field indexes it, and its
/// reading.
#[derive(Clone, Debug, PartialEq)]
struct Word {
    text: String,
    reading: Option<String>,
}

fn words(analyzer: &PipelineAnalyzer, text: &str) -> Vec<Word> {
    analyzer
        .analyze(text)
        .expect("analyze a sentence")
        .map(|token| Word {
            reading: token.reading().map(str::to_string),
            text: token.text,
        })
        .collect()
}

/// A typo pair: the typed and the intended word, and the words before and
/// after them.
struct Pair {
    set: &'static str,
    wrong: Word,
    right: Word,
    before: Option<Word>,
    after: Option<Word>,
}

/// Where two sentences differ by one word on each side, once the words
/// they share at both ends are taken off: its index in each.
fn one_word_difference(a: &[Word], b: &[Word]) -> Option<usize> {
    let head = a
        .iter()
        .zip(b)
        .take_while(|(x, y)| x.text == y.text)
        .count();
    let tail = a[head..]
        .iter()
        .rev()
        .zip(b[head..].iter().rev())
        .take_while(|(x, y)| x.text == y.text)
        .count();
    (a.len() - head - tail == 1 && b.len() - head - tail == 1).then_some(head)
}

fn read_jsonl(path: &Path) -> Vec<serde_json::Value> {
    let file = File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    BufReader::new(file)
        .lines()
        .map(|line| serde_json::from_str(&line.expect("read a line")).expect("a JSON line"))
        .collect()
}

/// JWTD's pairs, with each set's count of rows read, pairs kept, pairs
/// not one word apart, and repeats.
fn pairs(args: &Args, analyzer: &PipelineAnalyzer) -> (Vec<Pair>, Vec<(&'static str, [usize; 4])>) {
    let mut raw: Vec<(&'static str, String, String)> = Vec::new();
    for row in read_jsonl(&args.data.join("jwtd-v1-test.jsonl")) {
        if row["category"] == "kanji-conversion" {
            raw.push(("v1", text_of(&row, "pre_text"), text_of(&row, "post_text")));
        }
    }
    for row in read_jsonl(&args.data.join("jwtd-v2-test.jsonl")) {
        let diffs = row["diffs"].as_array().expect("the diffs");
        if diffs.len() != 1 {
            continue;
        }
        let set = match diffs[0]["category"].as_str() {
            Some("kanji-conversion_a") => "v2a",
            Some("kanji-conversion_b") => "v2b",
            _ => continue,
        };
        raw.push((set, text_of(&row, "pre_text"), text_of(&row, "post_text")));
    }
    let mut counts: Vec<(&'static str, [usize; 4])> =
        vec![("v1", [0; 4]), ("v2a", [0; 4]), ("v2b", [0; 4])];
    let mut seen: HashSet<(String, String)> = HashSet::new();
    let mut out = Vec::new();
    for (set, pre, post) in raw {
        let count = &mut counts.iter_mut().find(|(s, _)| *s == set).expect("a set").1;
        count[0] += 1;
        if !seen.insert((pre.nfkc().collect(), post.nfkc().collect())) {
            count[3] += 1;
            continue;
        }
        let (a, b) = (words(analyzer, &pre), words(analyzer, &post));
        let Some(at) = one_word_difference(&a, &b) else {
            count[2] += 1;
            continue;
        };
        count[1] += 1;
        out.push(Pair {
            set,
            wrong: a[at].clone(),
            right: b[at].clone(),
            before: at.checked_sub(1).map(|i| a[i].clone()),
            after: a.get(at + 1).cloned(),
        });
    }
    (out, counts)
}

fn text_of(row: &serde_json::Value, key: &str) -> String {
    row[key].as_str().expect("a sentence").to_string()
}

/// The phrase of `word` between the pair's neighbors, its words and their
/// readings, and the position of `word`.
fn phrase(pair: &Pair, word: &Word) -> (Vec<String>, Vec<Option<String>>, usize) {
    let mut words: Vec<&Word> = Vec::new();
    words.extend(&pair.before);
    let at = words.len();
    words.push(word);
    words.extend(&pair.after);
    (
        words.iter().map(|w| w.text.clone()).collect(),
        words.iter().map(|w| w.reading.clone()).collect(),
        at,
    )
}

/// The word the best correction that changes position `at` puts there.
fn best_change(
    corrector: &PhraseCorrector<'_>,
    reader: &dyn LexicalIndexReader,
    words: &[String],
    readings: &[Option<String>],
    at: usize,
) -> Option<String> {
    corrector
        .corrections(reader, FIELD, words, readings, || Ok(()))
        .expect("correct a phrase")
        .into_iter()
        .find(|correction| correction.changed[at])
        .map(|correction| correction.words[at].clone())
}

fn share(hits: usize, n: usize) -> f64 {
    if n == 0 { 0.0 } else { hits as f64 / n as f64 }
}

fn main() {
    let args = parse_args();
    let index = index(&args);
    let reader = index.reader().expect("open a reader");
    let analyzer = word_analyzer(&args);
    let (pairs, counts) = pairs(&args, &analyzer);
    for (set, [rows, kept, not_one, repeats]) in &counts {
        eprintln!(
            "{set}: {rows} rows, {kept} pairs, {not_one} not one word apart, {repeats} repeats"
        );
    }
    let checker = DirectSpellChecker::default();
    // (method, confidence) -> per pair (set, top-1 hit, false correction).
    let mut outcomes: Outcomes<'_> = HashMap::new();
    let started = Instant::now();
    let mut evaluated = 0usize;
    for pair in &pairs {
        if reader
            .term_doc_freq(FIELD, &pair.right.text)
            .expect("a frequency")
            == 0
        {
            continue;
        }
        evaluated += 1;
        let (wrong_words, wrong_readings, at) = phrase(pair, &pair.wrong);
        let (right_words, right_readings, _) = phrase(pair, &pair.right);
        for (c, &confidence) in CONFIDENCES.iter().enumerate() {
            let corrector = PhraseCorrector {
                checker: &checker,
                num_sug: 5,
                suggest_mode: SuggestMode::WhenNotInIndex,
                separator: ShingleFilter::DEFAULT_TOKEN_SEPARATOR,
                gram_size: 2,
                smoothing: Smoothing::default(),
                channel: NoisyChannel {
                    real_word_error_likelihood: 0.95,
                    max_errors: 1.0,
                    confidence,
                    size: 5,
                },
            };
            for (method, with_readings) in [("edit", false), ("readings", true)] {
                let (wrong_r, right_r): (&[Option<String>], &[Option<String>]) = if with_readings {
                    (&wrong_readings, &right_readings)
                } else {
                    (&[], &[])
                };
                let hit = best_change(&corrector, reader.as_ref(), &wrong_words, wrong_r, at)
                    .is_some_and(|word| word == pair.right.text);
                let changed =
                    best_change(&corrector, reader.as_ref(), &right_words, right_r, at).is_some();
                outcomes
                    .entry((method, c))
                    .or_default()
                    .push((pair.set, hit, changed));
            }
        }
        if evaluated.is_multiple_of(500) {
            eprintln!("{evaluated} pairs in {:.0?}", started.elapsed());
        }
    }
    let seconds = started.elapsed().as_secs_f64();

    let mut results = serde_json::Map::new();
    for set in ["main", "v1", "v2a", "v2b"] {
        let in_set = |s: &str| match set {
            "main" => s != "v2b",
            other => s == other,
        };
        let mut by_method = serde_json::Map::new();
        for method in ["edit", "readings"] {
            let mut by_confidence = Vec::new();
            let mut n = 0;
            for (c, &confidence) in CONFIDENCES.iter().enumerate() {
                let rows: Vec<&(&str, bool, bool)> = outcomes[&(method, c)]
                    .iter()
                    .filter(|(s, _, _)| in_set(s))
                    .collect();
                n = rows.len();
                let top1 = share(rows.iter().filter(|r| r.1).count(), n);
                let false_corrections = share(rows.iter().filter(|r| r.2).count(), n);
                if set == "main" || set == "v2b" {
                    println!(
                        "{set:4} {method:8} n={n:5} confidence {confidence:>4}: top-1 {:5.1}%, false corrections {:5.1}%",
                        100.0 * top1,
                        100.0 * false_corrections
                    );
                }
                by_confidence.push(serde_json::json!({
                    "confidence": confidence,
                    "top1": top1,
                    "false_corrections": false_corrections,
                }));
            }
            by_method.insert(
                method.to_string(),
                serde_json::json!({ "n": n, "by_confidence": by_confidence }),
            );
        }
        results.insert(set.to_string(), serde_json::Value::Object(by_method));
    }
    let out = serde_json::json!({
        "dict": args.dict,
        "reading": args.reading,
        "documents": reader.doc_count(),
        "pairs": counts.iter().map(|(s, c)| serde_json::json!({
            "set": s, "rows": c[0], "kept": c[1], "not_one_word": c[2], "repeats": c[3],
        })).collect::<Vec<_>>(),
        "evaluated": evaluated,
        "seconds": seconds,
        "results": results,
    });
    let path = args.work.join("results.json");
    std::fs::write(&path, serde_json::to_string_pretty(&out).expect("JSON")).expect("write");
    eprintln!(
        "{evaluated} pairs evaluated in {seconds:.0} s; wrote {}",
        path.display()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(texts: &[&str]) -> Vec<Word> {
        texts
            .iter()
            .map(|t| Word {
                text: t.to_string(),
                reading: None,
            })
            .collect()
    }

    /// A pair is kept when one word differs between the shared ends.
    #[test]
    fn one_word_difference_finds_the_differing_word() {
        assert_eq!(
            one_word_difference(&w(&["a", "x", "c"]), &w(&["a", "y", "c"])),
            Some(1)
        );
        assert_eq!(
            one_word_difference(&w(&["x", "b"]), &w(&["y", "b"])),
            Some(0)
        );
        assert_eq!(
            one_word_difference(&w(&["a", "x", "z", "c"]), &w(&["a", "y", "c"])),
            None
        );
        assert_eq!(one_word_difference(&w(&["a", "b"]), &w(&["a", "b"])), None);
    }
}
