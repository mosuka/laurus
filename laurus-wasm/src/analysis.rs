//! WASM wrappers for the Laurus analysis pipeline.

use std::sync::Arc;

use crate::convert::unsigned_param;
use crate::errors::laurus_err;
use laurus::Analyzer;
use laurus::analysis::analyzer::language::japanese::JapaneseAnalyzer;
use laurus::analysis::synonym::dictionary::SynonymDictionary;
use laurus::analysis::token::{Token, TokenType};
use laurus::analysis::token_filter::Filter;
use laurus::analysis::token_filter::synonym_graph::SynonymGraphFilter;
use laurus::analysis::tokenizer::Tokenizer;
use laurus::analysis::tokenizer::lindera::LinderaTokenizer;
use laurus::analysis::tokenizer::whitespace::WhitespaceTokenizer;
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

// ---------------------------------------------------------------------------
// Token
// ---------------------------------------------------------------------------

/// A single token produced by the analysis pipeline.
///
/// The positions and offsets are numbers, checked when a token is passed
/// to `SynonymGraphFilter.apply`, so that an error names the token and the
/// field (Issue #1612).
#[derive(Serialize, Deserialize)]
pub struct WasmToken {
    /// The token text.
    pub text: String,
    /// Position in the token stream.
    pub position: f64,
    /// UTF-8 byte start offset in the original text.
    #[serde(rename = "startOffset")]
    pub start_offset: f64,
    /// UTF-8 byte end offset in the original text.
    #[serde(rename = "endOffset")]
    pub end_offset: f64,
    /// Score boost factor (1.0 = no adjustment).
    pub boost: f64,
    /// Whether this token has been removed by a stop filter.
    pub stopped: bool,
    /// Difference from the previous token's position.
    #[serde(rename = "positionIncrement")]
    pub position_increment: f64,
    /// Number of positions spanned by this token.
    #[serde(rename = "positionLength")]
    pub position_length: f64,
    /// Token type, such as `"alphanum"` or `"synonym"`. A token built by
    /// hand may leave it out.
    #[serde(rename = "tokenType", default, skip_serializing_if = "Option::is_none")]
    pub token_type: Option<String>,
}

impl From<Token> for WasmToken {
    fn from(t: Token) -> Self {
        Self {
            text: t.text,
            position: t.position as f64,
            start_offset: t.start_offset as f64,
            end_offset: t.end_offset as f64,
            boost: t.boost as f64,
            stopped: t.stopped,
            position_increment: t.position_increment as f64,
            position_length: t.position_length as f64,
            token_type: t
                .metadata
                .and_then(|m| m.token_type)
                .map(|token_type| token_type.as_str().to_string()),
        }
    }
}

/// Rebuild the core token from everything a `WasmToken` carries.
///
/// Token metadata other than the type (original text, language,
/// attributes) is not carried.
///
/// # Arguments
///
/// * `t` - The token.
/// * `index` - Its index in the array passed to `apply`, which an error
///   message names.
///
/// # Errors
///
/// Returns an error string if a position or offset is not an integer from
/// 0 to 4294967295 (Issue #1612), or for an unknown `tokenType`.
fn wasm_token_to_core(t: WasmToken, index: usize) -> Result<Token, JsValue> {
    let integer = |name: &str, value: f64| {
        unsigned_param(
            "SynonymGraphFilter.apply",
            &format!("tokens[{index}].{name}"),
            value,
        )
        .map(|v| v as usize)
    };
    let position = integer("position", t.position)?;
    let start_offset = integer("startOffset", t.start_offset)?;
    let end_offset = integer("endOffset", t.end_offset)?;
    let position_increment = integer("positionIncrement", t.position_increment)?;
    let position_length = integer("positionLength", t.position_length)?;
    let mut token = Token::with_offsets(t.text, position, start_offset, end_offset)
        .with_boost(t.boost as f32)
        .with_position_increment(position_increment)
        .with_position_length(position_length);
    token.stopped = t.stopped;
    if let Some(name) = t.token_type {
        token = token.with_token_type(name.parse::<TokenType>().map_err(laurus_err)?);
    }
    Ok(token)
}

// ---------------------------------------------------------------------------
// SynonymDictionary
// ---------------------------------------------------------------------------

/// A dictionary of synonym groups used by `SynonymGraphFilter`.
#[wasm_bindgen(js_name = "SynonymDictionary")]
pub struct WasmSynonymDictionary {
    pub(crate) inner: SynonymDictionary,
}

#[wasm_bindgen(js_class = "SynonymDictionary")]
impl WasmSynonymDictionary {
    /// Create an empty synonym dictionary.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Result<WasmSynonymDictionary, JsValue> {
        SynonymDictionary::new(None)
            .map(|inner| Self { inner })
            .map_err(laurus_err)
    }

    /// Add a bidirectional synonym group.
    ///
    /// All terms in the group are treated as synonyms of each other.
    #[wasm_bindgen(js_name = "addSynonymGroup")]
    pub fn add_synonym_group(&mut self, terms: Vec<String>) {
        self.inner.add_synonym_group(terms);
    }
}

// ---------------------------------------------------------------------------
// WhitespaceTokenizer
// ---------------------------------------------------------------------------

/// Splits text on whitespace boundaries.
#[wasm_bindgen(js_name = "WhitespaceTokenizer")]
pub struct WasmWhitespaceTokenizer {
    inner: WhitespaceTokenizer,
}

#[wasm_bindgen(js_class = "WhitespaceTokenizer")]
impl WasmWhitespaceTokenizer {
    /// Create a new whitespace tokenizer.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: WhitespaceTokenizer,
        }
    }

    /// Tokenize a text string and return a list of Token objects.
    #[wasm_bindgen]
    pub fn tokenize(&self, text: String) -> Result<JsValue, JsValue> {
        let tokens: Vec<WasmToken> = self
            .inner
            .tokenize(&text)
            .map(|stream| stream.map(WasmToken::from).collect())
            .map_err(laurus_err)?;
        serde_wasm_bindgen::to_value(&tokens)
            .map_err(|e| JsValue::from_str(&format!("Serialization error: {e}")))
    }
}

// ---------------------------------------------------------------------------
// SynonymGraphFilter
// ---------------------------------------------------------------------------

/// Token filter that expands tokens with their synonyms.
#[wasm_bindgen(js_name = "SynonymGraphFilter")]
pub struct WasmSynonymGraphFilter {
    inner: SynonymGraphFilter,
}

#[wasm_bindgen(js_class = "SynonymGraphFilter")]
impl WasmSynonymGraphFilter {
    /// Create a new synonym graph filter.
    ///
    /// # Arguments
    ///
    /// * `dictionary` - The `SynonymDictionary` to use for expansion.
    /// * `keep_original` - Whether to retain the original token alongside synonyms (default `true`).
    /// * `boost` - The weight of each synonym, on its first word's token; the other words of a multi-word synonym keep 1
    ///   (finite and 0 or more, default 1.0 = no weighting).
    #[wasm_bindgen(constructor)]
    pub fn new(
        dictionary: &WasmSynonymDictionary,
        keep_original: Option<bool>,
        boost: Option<f64>,
    ) -> Self {
        Self {
            inner: SynonymGraphFilter::new(dictionary.inner.clone(), keep_original.unwrap_or(true))
                .with_boost(boost.unwrap_or(1.0) as f32),
        }
    }

    /// Apply the synonym filter to a list of tokens.
    ///
    /// Accepts and returns a JS array of Token objects (serialized via serde).
    ///
    /// # Errors
    ///
    /// Throws if `tokens` is not an array of Token objects, if a token's
    /// position or offset is not an integer from 0 to 4294967295 (Issue
    /// #1612), or for an unknown `tokenType`.
    #[wasm_bindgen]
    pub fn apply(&self, tokens: JsValue) -> Result<JsValue, JsValue> {
        let wasm_tokens: Vec<WasmToken> = serde_wasm_bindgen::from_value(tokens)
            .map_err(|e| JsValue::from_str(&format!("Invalid token array: {e}")))?;

        let rust_tokens = wasm_tokens
            .into_iter()
            .enumerate()
            .map(|(index, t)| wasm_token_to_core(t, index))
            .collect::<Result<Vec<_>, _>>()?;

        let stream: Box<dyn Iterator<Item = Token> + Send> = Box::new(rust_tokens.into_iter());

        let result: Vec<WasmToken> = self
            .inner
            .filter(stream)
            .map(|out| out.map(WasmToken::from).collect())
            .map_err(laurus_err)?;

        serde_wasm_bindgen::to_value(&result)
            .map_err(|e| JsValue::from_str(&format!("Serialization error: {e}")))
    }
}

// ---------------------------------------------------------------------------
// JapaneseAnalyzer
// ---------------------------------------------------------------------------

/// Japanese morphological analyzer constructed from raw Lindera dictionary
/// bytes.
///
/// Browser WASM has no real filesystem, so the standard
/// `{ "language": "japanese", "dict": "/path/to/ipadic" }` analyzer
/// spec cannot be used. Instead, fetch the eight Lindera dictionary
/// files (typically extracted from a `lindera-ipadic-X.Y.Z.zip` and
/// stored in OPFS), pass them to `JapaneseAnalyzer.fromBytes()`, and
/// register the result on a `Schema` via `Schema.addAnalyzer(name, ...)`.
///
/// ```javascript
/// import { JapaneseAnalyzer, Schema, Index } from "laurus-wasm";
/// import { downloadDictionary, loadDictionaryFiles } from "laurus-wasm/opfs";
///
/// await downloadDictionary("./dict/lindera-ipadic.zip", "ipadic");
/// const f = await loadDictionaryFiles("ipadic");
/// const ja = JapaneseAnalyzer.fromBytes(
///   f.metadata, f.dictTrie, f.dictValsIdx, f.dictVals,
///   f.dictWordsIdx, f.dictWords, f.matrixMtx, f.charDef, f.unk,
///   "normal"
/// );
/// const schema = new Schema();
/// schema.addAnalyzer("ja-ipadic", ja);
/// schema.addTextField("body", undefined, undefined, undefined, undefined, "ja-ipadic");
/// const index = await Index.create(schema);
/// ```
#[wasm_bindgen(js_name = "JapaneseAnalyzer")]
pub struct WasmJapaneseAnalyzer {
    pub(crate) inner: Arc<dyn Analyzer>,
}

#[wasm_bindgen(js_class = "JapaneseAnalyzer")]
impl WasmJapaneseAnalyzer {
    /// Build a Japanese analyzer from raw dictionary byte arrays.
    ///
    /// The nine byte arrays must come from a built Lindera dictionary
    /// directory (e.g. `lindera-ipadic-X.Y.Z.zip` extracted to OPFS).
    /// A trailing `mode` argument (default `"normal"`) selects the
    /// Lindera segmentation mode, and a `reading` argument after it names
    /// the dictionary field each token's reading comes from, for a field
    /// that records readings (Issue #2019).
    ///
    /// # Arguments
    ///
    /// * `metadata` - `metadata.json`
    /// * `dict_trie` - `dict.trie` (prefix trie)
    /// * `dict_vals_idx` - `dict.valsidx`
    /// * `dict_vals` - `dict.vals`
    /// * `dict_words_idx` - `dict.wordsidx`
    /// * `dict_words` - `dict.words`
    /// * `matrix_mtx` - `matrix.mtx`
    /// * `char_def` - `char_def.bin`
    /// * `unk` - `unk.bin`
    /// * `mode` - `"normal"` (default) or `"decompose"`
    /// * `reading` - The dictionary field of the tokens' readings:
    ///   `"reading"` for IPADIC, `"phonological_surface_form"` for UniDic.
    ///   Omitted, the tokens get no readings.
    ///
    /// # Errors
    ///
    /// Returns a JS error if the dictionary is of another format version
    /// than the Lindera laurus is built with reads (the archive has to
    /// match that Lindera version), any component fails to deserialize,
    /// the mode string is not recognized, or the dictionary has no field
    /// named `reading`.
    #[wasm_bindgen(js_name = "fromBytes")]
    #[allow(clippy::too_many_arguments)]
    pub fn from_bytes(
        metadata: &[u8],
        dict_trie: &[u8],
        dict_vals_idx: &[u8],
        dict_vals: &[u8],
        dict_words_idx: &[u8],
        dict_words: &[u8],
        matrix_mtx: &[u8],
        char_def: &[u8],
        unk: &[u8],
        mode: Option<String>,
        reading: Option<String>,
    ) -> Result<WasmJapaneseAnalyzer, JsValue> {
        let mode_str = mode.as_deref().unwrap_or("normal");
        let mut tokenizer = LinderaTokenizer::from_bytes(
            mode_str,
            metadata,
            dict_trie,
            dict_vals_idx,
            dict_vals,
            dict_words_idx,
            dict_words,
            matrix_mtx,
            char_def,
            unk,
        )
        .map_err(laurus_err)?;
        if let Some(reading) = reading {
            tokenizer = tokenizer.with_reading(&reading).map_err(laurus_err)?;
        }
        Ok(Self {
            inner: Arc::new(JapaneseAnalyzer::with_tokenizer(tokenizer)),
        })
    }
}

impl WasmJapaneseAnalyzer {
    /// Internal accessor used by `WasmSchema.addAnalyzer` to clone the
    /// underlying `Arc<dyn Analyzer>` into the schema's runtime registry.
    pub(crate) fn analyzer(&self) -> Arc<dyn Analyzer> {
        self.inner.clone()
    }
}

#[cfg(test)]
mod tests {
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test;

    /// Bad metadata bytes must surface a JS error mentioning metadata.
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen_test]
    fn from_bytes_invalid_metadata_returns_js_error() {
        use super::WasmJapaneseAnalyzer;

        let empty: &[u8] = &[];
        let result = WasmJapaneseAnalyzer::from_bytes(
            b"not valid json",
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            None,
            None,
        );
        assert!(result.is_err());
        let msg = result
            .err()
            .unwrap()
            .as_string()
            .unwrap_or_default()
            .to_lowercase();
        assert!(
            msg.contains("metadata"),
            "expected metadata error, got: {msg}"
        );
    }

    /// An invalid mode string must short-circuit before any
    /// dictionary-component deserialization is attempted.
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen_test]
    fn from_bytes_invalid_mode_returns_js_error() {
        use super::WasmJapaneseAnalyzer;

        let empty: &[u8] = &[];
        let result = WasmJapaneseAnalyzer::from_bytes(
            b"{}",
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            Some("not-a-mode".into()),
            None,
        );
        assert!(result.is_err());
    }

    #[cfg(target_arch = "wasm32")]
    mod synonym_graph_filter {
        use wasm_bindgen::JsValue;
        use wasm_bindgen_test::wasm_bindgen_test;

        use super::super::{
            WasmSynonymDictionary, WasmSynonymGraphFilter, WasmWhitespaceTokenizer,
        };

        fn filter(group: &[&str]) -> WasmSynonymGraphFilter {
            let mut dict = WasmSynonymDictionary::new().unwrap();
            dict.add_synonym_group(group.iter().map(|s| s.to_string()).collect());
            WasmSynonymGraphFilter::new(&dict, None, None)
        }

        fn tokenize(text: &str) -> JsValue {
            WasmWhitespaceTokenizer::new()
                .tokenize(text.to_string())
                .unwrap()
        }

        fn to_vec(tokens: JsValue) -> Vec<JsValue> {
            js_sys::Array::from(&tokens).iter().collect()
        }

        fn get(token: &JsValue, key: &str) -> JsValue {
            js_sys::Reflect::get(token, &JsValue::from_str(key)).unwrap()
        }

        fn text(token: &JsValue) -> String {
            get(token, "text").as_string().unwrap()
        }

        fn offsets(token: &JsValue) -> (f64, f64) {
            (
                get(token, "startOffset").as_f64().unwrap(),
                get(token, "endOffset").as_f64().unwrap(),
            )
        }

        fn find(tokens: &[JsValue], wanted: &str) -> JsValue {
            tokens.iter().find(|t| text(t) == wanted).unwrap().clone()
        }

        /// A token of `ml` built by hand, with `extra` spliced into the object.
        fn hand_built_ml(extra: &str) -> JsValue {
            js_sys::JSON::parse(&format!(
                r#"[{{"text":"ml","position":0,"startOffset":0,"endOffset":2,"boost":1.0,"stopped":false,"positionIncrement":1,"positionLength":1{extra}}}]"#
            ))
            .unwrap()
        }

        #[wasm_bindgen_test]
        fn tokenizer_sets_offsets_and_token_type() {
            let tokens = to_vec(tokenize("hello"));
            assert_eq!(offsets(&tokens[0]), (0.0, 5.0));
            assert_eq!(
                get(&tokens[0], "tokenType").as_string().as_deref(),
                Some("alphanum")
            );
        }

        #[wasm_bindgen_test]
        fn apply_keeps_offsets_and_token_types() {
            let filter = filter(&["ml", "machine learning"]);
            let tokens = to_vec(filter.apply(tokenize("ml tutorial")).unwrap());

            // Each synonym token carries the offsets of the word it replaces.
            for wanted in ["ml", "machine", "learning"] {
                assert_eq!(offsets(&find(&tokens, wanted)), (0.0, 2.0), "{wanted}");
            }
            assert_eq!(offsets(&find(&tokens, "tutorial")), (3.0, 11.0));
            for (wanted, token_type) in [
                ("ml", "alphanum"),
                ("tutorial", "alphanum"),
                ("machine", "synonym"),
                ("learning", "synonym"),
            ] {
                let actual = get(&find(&tokens, wanted), "tokenType").as_string();
                assert_eq!(actual.as_deref(), Some(token_type), "{wanted}");
            }
        }

        /// Issue #1780: a synonym carries `boost` on its first word only, and
        /// the default of 1.0 weighs nothing, as `with_boost` does in Rust.
        #[wasm_bindgen_test]
        fn apply_weighs_each_synonym_on_its_first_word() {
            let mut dict = WasmSynonymDictionary::new().unwrap();
            dict.add_synonym_group(vec!["ml".to_string(), "machine learning".to_string()]);
            let boosts = |boost: Option<f64>| -> Vec<(String, f64)> {
                let filter = WasmSynonymGraphFilter::new(&dict, None, boost);
                to_vec(filter.apply(tokenize("ml tutorial")).unwrap())
                    .iter()
                    .map(|t| {
                        let boost = get(t, "boost").as_f64().unwrap();
                        (text(t), (boost * 1e6).round() / 1e6)
                    })
                    .collect()
            };
            let expected = |machine: f64| {
                [
                    ("ml", 1.0),
                    ("machine", machine),
                    ("learning", 1.0),
                    ("tutorial", 1.0),
                ]
                .map(|(text, boost)| (text.to_string(), boost))
                .to_vec()
            };

            assert_eq!(boosts(Some(0.8)), expected(0.8));
            assert_eq!(boosts(None), expected(1.0));
        }

        #[wasm_bindgen_test]
        fn apply_does_not_match_across_a_gap() {
            let filter = filter(&["東京大学", "東大"]);
            // CJK words must touch to form one word, and a space separates these.
            let tokens = to_vec(filter.apply(tokenize("東京 大学")).unwrap());
            let texts: Vec<String> = tokens.iter().map(text).collect();
            assert_eq!(texts, ["東京", "大学"]);
        }

        #[wasm_bindgen_test]
        fn apply_matches_alphanumeric_words_across_a_space() {
            let filter = filter(&["ml", "machine learning"]);
            let tokens = to_vec(filter.apply(tokenize("machine learning")).unwrap());
            assert!(tokens.iter().any(|t| text(t) == "ml"));
        }

        #[wasm_bindgen_test]
        fn apply_accepts_a_token_built_by_hand_without_a_type() {
            let filter = filter(&["ml", "machine learning"]);
            let tokens = to_vec(filter.apply(hand_built_ml("")).unwrap());
            assert!(tokens.iter().any(|t| text(t) == "machine"));
            assert!(get(&find(&tokens, "ml"), "tokenType").is_undefined());
        }

        #[wasm_bindgen_test]
        fn apply_rejects_an_unknown_token_type() {
            let filter = filter(&["ml", "machine learning"]);
            let err = filter
                .apply(hand_built_ml(r#","tokenType":"bogus""#))
                .err()
                .unwrap()
                .as_string()
                .unwrap_or_default();
            assert!(err.contains("unknown token type 'bogus'"), "{err}");
        }

        /// Issue #1612: a token's position or offset must be an integer
        /// from 0 to 4294967295, and the message names the token and the
        /// field (serde named neither).
        #[wasm_bindgen_test]
        fn apply_rejects_a_position_or_offset_that_is_not_an_integer() {
            use crate::convert::unsigned_param_testing::{BAD, check};

            let filter = filter(&["rust", "rustlang"]);
            let mut mismatches = Vec::new();
            for field in [
                "position",
                "startOffset",
                "endOffset",
                "positionIncrement",
                "positionLength",
            ] {
                for case in BAD {
                    let tokens = tokenize("rust is");
                    let token = js_sys::Array::from(&tokens).get(1);
                    js_sys::Reflect::set(
                        &token,
                        &JsValue::from_str(field),
                        &JsValue::from_f64(case.0),
                    )
                    .unwrap();
                    let name = format!("tokens[1].{field}");
                    let result = filter.apply(tokens);
                    check(
                        &mut mismatches,
                        "SynonymGraphFilter.apply",
                        &name,
                        case,
                        result,
                    );
                }
            }
            assert!(mismatches.is_empty(), "{mismatches:#?}");
        }
    }
}
