//! Conversion of a search's spell correction (Issue #1960) between the
//! `laurus` crate's [`SpellCorrection`] and [`SpellCorrectionResult`] and
//! protobuf, and their JSON form.
//!
//! [`from_proto`] and [`result_to_proto`] serve the gRPC search calls.
//! [`params_from_json`] and [`result_to_json`] are the one JSON form that
//! the HTTP gateway's search bodies, the MCP search tools and the CLI share,
//! so that their keys and checks cannot drift apart. The checker's settings
//! are read as a suggest request's are ([`super::suggest`]).

use laurus::{
    Collation, Correction, SpellCorrection, SpellCorrectionResult, StringDistance, SuggestMode,
    SuggestWordComparator,
};
use serde_json::{Value, json};

use crate::convert::json::{
    json_optional_bool, json_optional_str, json_optional_u32, json_optional_u64,
    reject_unknown_keys,
};
use crate::convert::phrase_suggest::{language_model_from_json, language_model_from_proto};
use crate::convert::search::{total_hits_to_json, total_hits_to_proto};
use crate::convert::suggest::{
    comparator_from_proto, comparator_to_proto, json_optional_f32, parse_name,
    string_distance_from_proto, string_distance_to_proto, suggest_mode_from_proto,
    suggest_mode_to_proto, token_to_json, token_to_proto,
};
use crate::proto::laurus::v1;

/// The keys of the JSON form of a spell correction, which
/// [`params_from_json`] takes: the fields of [`v1::SpellCorrectionParams`],
/// with `suggest_mode`, `comparator` and `string_distance` as the names
/// [`SuggestMode::as_str`], [`SuggestWordComparator::as_str`] and
/// [`StringDistance::as_str`] give, and `language_model` as
/// [`language_model_from_json`] reads it.
pub const SPELL_CORRECTION_KEYS: &[&str] = &[
    "field",
    "suggest_below",
    "replace_below",
    "num_sug",
    "suggest_mode",
    "max_edits",
    "min_prefix",
    "max_inspections",
    "accuracy",
    "threshold_frequency",
    "min_query_length",
    "max_query_length",
    "max_query_frequency",
    "comparator",
    "max_collations",
    "max_collation_tries",
    "string_distance",
    "break_words",
    "combine_words",
    "language_model",
    "readings",
];

/// Build a [`SpellCorrection`] from the proto params. An unset setting, and
/// an unspecified mode, comparator or string distance, keep the `laurus`
/// default; the engine checks the values.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for a `suggest_mode`, `comparator` or
/// `string_distance` number this server does not know, instead of reading
/// it as the default.
#[allow(clippy::result_large_err)]
pub fn from_proto(proto: &v1::SpellCorrectionParams) -> Result<SpellCorrection, tonic::Status> {
    let mut correction = SpellCorrection::new();
    if let Some(field) = &proto.field {
        correction.field = Some(field.clone());
    }
    if let Some(suggest_below) = proto.suggest_below {
        correction.suggest_below = suggest_below;
    }
    if let Some(replace_below) = proto.replace_below {
        correction.replace_below = replace_below;
    }
    if let Some(num_sug) = proto.num_sug {
        correction.num_sug = num_sug as usize;
    }
    if let Some(suggest_mode) = suggest_mode_from_proto(proto.suggest_mode)? {
        correction.suggest_mode = suggest_mode;
    }
    if let Some(max_edits) = proto.max_edits {
        correction.max_edits = max_edits;
    }
    if let Some(min_prefix) = proto.min_prefix {
        correction.min_prefix = min_prefix as usize;
    }
    if let Some(max_inspections) = proto.max_inspections {
        correction.max_inspections = max_inspections as usize;
    }
    if let Some(accuracy) = proto.accuracy {
        correction.accuracy = accuracy;
    }
    if let Some(threshold_frequency) = proto.threshold_frequency {
        correction.threshold_frequency = threshold_frequency;
    }
    if let Some(min_query_length) = proto.min_query_length {
        correction.min_query_length = min_query_length as usize;
    }
    if let Some(max_query_length) = proto.max_query_length {
        correction.max_query_length = Some(max_query_length as usize);
    }
    if let Some(max_query_frequency) = proto.max_query_frequency {
        correction.max_query_frequency = max_query_frequency;
    }
    if let Some(comparator) = comparator_from_proto(proto.comparator)? {
        correction.comparator = comparator;
    }
    if let Some(max_collations) = proto.max_collations {
        correction.max_collations = max_collations as usize;
    }
    if let Some(max_collation_tries) = proto.max_collation_tries {
        correction.max_collation_tries = max_collation_tries as usize;
    }
    if let Some(string_distance) = string_distance_from_proto(proto.string_distance)? {
        correction.string_distance = string_distance;
    }
    // Issue #1998.
    correction.break_words = proto.break_words;
    correction.combine_words = proto.combine_words;
    // Issue #2004.
    correction.language_model = proto.language_model.as_ref().map(language_model_from_proto);
    // Issue #2019.
    correction.readings = proto.readings;
    Ok(correction)
}

/// Convert what the engine's spell correction found to proto: the
/// suggestions, and the collations that found documents, best first
/// (Issue #1991).
pub fn result_to_proto(result: &SpellCorrectionResult) -> v1::SpellCorrectionResult {
    v1::SpellCorrectionResult {
        suggestions: result.suggestions.iter().map(token_to_proto).collect(),
        replaced: result.replaced,
        collations: result.collations.iter().map(collation_to_proto).collect(),
    }
}

/// Convert a collation to proto.
fn collation_to_proto(collation: &Collation) -> v1::Collation {
    v1::Collation {
        query: collation.query.clone(),
        total_hits: collation.total_hits.as_ref().map(total_hits_to_proto),
        corrections: collation
            .corrections
            .iter()
            .map(correction_to_proto)
            .collect(),
    }
}

/// Convert a word a collation replaced to proto.
fn correction_to_proto(correction: &Correction) -> v1::Correction {
    v1::Correction {
        token: correction.token.clone(),
        start_offset: correction.start_offset as u64,
        end_offset: correction.end_offset as u64,
        word: correction.word.clone(),
    }
}

/// Parse the JSON form of a spell correction, the `spell_correction` of the
/// HTTP gateway's search bodies, of the MCP search tools and of the CLI's
/// `--spell-correction`:
///
/// ```json
/// {"suggest_below": 5, "replace_below": 1, "suggest_mode": "more_popular",
///  "num_sug": 2, "max_collation_tries": 4, "max_collations": 2}
/// ```
///
/// Every key of [`SPELL_CORRECTION_KEYS`] is optional, and a missing key
/// or `null` keeps the default: `{}` corrects with the defaults.
/// `suggest_mode`, `comparator` and `string_distance` take the names
/// [`SuggestMode::as_str`], [`SuggestWordComparator::as_str`] and
/// [`StringDistance::as_str`] give, in any ASCII case. `language_model`
/// (Issue #2004) is an object that [`language_model_from_json`] reads,
/// `{"field": "title_shingles"}` for its defaults. The values themselves
/// are checked by the engine.
///
/// # Errors
///
/// Returns a message naming the offending key when `json` is not an
/// object, has a key it does not take, or has a value of the wrong type, an
/// integer that does not fit its type, a mode, comparator or string
/// distance name it does not know, or a malformed `language_model`.
pub fn params_from_json(json: &Value) -> Result<v1::SpellCorrectionParams, String> {
    let obj = json
        .as_object()
        .ok_or_else(|| "spell_correction must be an object".to_string())?;
    reject_unknown_keys(obj, "spell_correction", SPELL_CORRECTION_KEYS)?;
    let suggest_mode = named(json_optional_str(obj, "suggest_mode"))?
        .map(|name| named(parse_name::<SuggestMode>("suggest_mode", name)))
        .transpose()?
        .map_or(v1::SuggestMode::Unspecified, suggest_mode_to_proto);
    let comparator = named(json_optional_str(obj, "comparator"))?
        .map(|name| named(parse_name::<SuggestWordComparator>("comparator", name)))
        .transpose()?
        .map_or(v1::SuggestWordComparator::Unspecified, comparator_to_proto);
    let string_distance = named(json_optional_str(obj, "string_distance"))?
        .map(|name| named(parse_name::<StringDistance>("string_distance", name)))
        .transpose()?
        .map_or(v1::StringDistance::Unspecified, string_distance_to_proto);
    let u32_key = |key: &str| named(json_optional_u32(obj, key));
    let f32_key = |key: &str| named(json_optional_f32(obj, key));
    Ok(v1::SpellCorrectionParams {
        field: named(json_optional_str(obj, "field"))?.map(str::to_string),
        suggest_below: named(json_optional_u64(obj, "suggest_below"))?,
        replace_below: named(json_optional_u64(obj, "replace_below"))?,
        num_sug: u32_key("num_sug")?,
        suggest_mode: suggest_mode.into(),
        max_edits: u32_key("max_edits")?,
        min_prefix: u32_key("min_prefix")?,
        max_inspections: u32_key("max_inspections")?,
        accuracy: f32_key("accuracy")?,
        threshold_frequency: f32_key("threshold_frequency")?,
        min_query_length: u32_key("min_query_length")?,
        max_query_length: u32_key("max_query_length")?,
        max_query_frequency: f32_key("max_query_frequency")?,
        comparator: comparator.into(),
        max_collations: u32_key("max_collations")?,
        max_collation_tries: u32_key("max_collation_tries")?,
        string_distance: string_distance.into(),
        break_words: named(json_optional_bool(obj, "break_words"))?.unwrap_or_default(),
        combine_words: named(json_optional_bool(obj, "combine_words"))?.unwrap_or_default(),
        readings: named(json_optional_bool(obj, "readings"))?.unwrap_or_default(),
        language_model: match obj.get("language_model") {
            None | Some(Value::Null) => None,
            Some(model) => Some(language_model_from_json(
                model,
                "spell_correction.language_model",
            )?),
        },
    })
}

/// `result`, its error naming the object it was read in: the readers'
/// messages start with the key (`num_sug must be ...`).
fn named<T>(result: Result<T, String>) -> Result<T, String> {
    result.map_err(|error| format!("spell_correction.{error}"))
}

/// Convert a proto result to its JSON form, the `spell_correction` of the
/// HTTP gateway's search bodies, of the MCP search tools' results and of
/// the CLI's JSON output:
///
/// ```json
/// {"suggestions": [{"field": "title", "token": "serch", "start_offset": 0, "end_offset": 5,
///                   "suggestions": [{"word": "search", "score": 0.8, "freq": 2}]}],
///  "collations": [{"query": "search",
///                  "corrections": [{"token": "serch", "start_offset": 0, "end_offset": 5,
///                                   "word": "search"}]}],
///  "replaced": false}
/// ```
///
/// `"collations"` is present always, `[]` when none found documents (Issue
/// #1991); a collation's `"total_hits"` only when set.
pub fn result_to_json(result: &v1::SpellCorrectionResult) -> Value {
    json!({
        "suggestions": result.suggestions.iter().map(token_to_json).collect::<Vec<_>>(),
        "collations": result.collations.iter().map(collation_to_json).collect::<Vec<_>>(),
        "replaced": result.replaced,
    })
}

/// The JSON form of a proto collation, its `"total_hits"` only when set.
fn collation_to_json(collation: &v1::Collation) -> Value {
    let mut body = json!({
        "query": collation.query,
        "corrections": collation
            .corrections
            .iter()
            .map(|correction| json!({
                "token": correction.token,
                "start_offset": correction.start_offset,
                "end_offset": correction.end_offset,
                "word": correction.word,
            }))
            .collect::<Vec<_>>(),
    });
    if let Some(total) = &collation.total_hits {
        body["total_hits"] = total_hits_to_json(total);
    }
    body
}

#[cfg(test)]
mod tests {
    use super::*;
    use laurus::spelling::Smoothing;
    use laurus::{CollationLanguageModel, SuggestWord, TermSuggestions, TotalHits};

    fn proto(json: Value) -> v1::SpellCorrectionParams {
        params_from_json(&json).unwrap()
    }

    /// `{}` and the empty proto keep every default of `SpellCorrection`,
    /// one suggestion per word among them, not suggest's five.
    #[test]
    fn an_unset_setting_keeps_the_default() {
        assert_eq!(
            from_proto(&proto(json!({}))).unwrap(),
            SpellCorrection::new()
        );
        assert_eq!(
            from_proto(&v1::SpellCorrectionParams::default()).unwrap(),
            SpellCorrection::new()
        );
    }

    /// Each key of the JSON form reaches its own setting of the correction.
    #[test]
    fn each_key_reaches_the_correction() {
        let correction = from_proto(&proto(json!({
            "field": "title",
            "suggest_below": 5,
            "replace_below": 2,
            "num_sug": 3,
            "suggest_mode": "more_popular",
            "max_edits": 1,
            "min_prefix": 2,
            "max_inspections": 7,
            "accuracy": 0.25,
            "threshold_frequency": 2.0,
            "min_query_length": 3,
            "max_query_length": 9,
            "max_query_frequency": 0.5,
            "comparator": "frequency",
            "max_collations": 2,
            "max_collation_tries": 4,
            "string_distance": "jaro_winkler",
            "break_words": true,
            "combine_words": true,
            "language_model": {"field": "title_shingles"},
            "readings": true,
        })))
        .unwrap();
        let expected = SpellCorrection::new()
            .field("title")
            .suggest_below(5)
            .replace_below(2)
            .num_sug(3)
            .suggest_mode(SuggestMode::MorePopular)
            .max_edits(1)
            .min_prefix(2)
            .max_inspections(7)
            .accuracy(0.25)
            .threshold_frequency(2.0)
            .min_query_length(3)
            .max_query_length(9)
            .max_query_frequency(0.5)
            .comparator(SuggestWordComparator::Frequency)
            .max_collations(2)
            .max_collation_tries(4)
            .string_distance(StringDistance::JaroWinkler)
            .break_words(true)
            .combine_words(true)
            .language_model(CollationLanguageModel::new("title_shingles"))
            .readings(true);
        assert_eq!(correction, expected);
        assert_eq!(SPELL_CORRECTION_KEYS.len(), 21);
    }

    /// A key the form does not take is refused, naming it; `null` keeps
    /// the default, as a missing key does.
    #[test]
    fn an_unknown_key_is_refused_and_null_is_omitted() {
        let error = params_from_json(&json!({"text": "serch"})).unwrap_err();
        assert!(error.contains("unknown key \"text\""), "{error}");
        assert!(error.contains("spell_correction"), "{error}");
        assert_eq!(
            proto(json!({
                "num_sug": null,
                "field": null,
                "max_collations": null,
                "max_collation_tries": null,
                "break_words": null,
                "combine_words": null,
                "language_model": null,
                "readings": null,
            })),
            v1::SpellCorrectionParams::default()
        );
    }

    /// A value of the wrong type or out of range is refused, naming its key
    /// in the object.
    #[test]
    fn a_malformed_value_is_refused_naming_its_key() {
        let cases = [
            (json!("{}"), "spell_correction must be an object"),
            (json!({"field": 1}), "spell_correction.field"),
            (
                json!({"suggest_below": -1}),
                "spell_correction.suggest_below",
            ),
            (
                json!({"replace_below": 1.5}),
                "spell_correction.replace_below",
            ),
            (json!({"num_sug": "3"}), "spell_correction.num_sug"),
            (
                json!({"max_edits": 4_294_967_296_u64}),
                "spell_correction.max_edits",
            ),
            (json!({"accuracy": "high"}), "spell_correction.accuracy"),
            (
                json!({"suggest_mode": "sometimes"}),
                "spell_correction.suggest_mode",
            ),
            (json!({"suggest_mode": 2}), "spell_correction.suggest_mode"),
            (
                json!({"comparator": "length"}),
                "spell_correction.comparator",
            ),
            (
                json!({"max_collations": -1}),
                "spell_correction.max_collations",
            ),
            (
                json!({"max_collation_tries": "4"}),
                "spell_correction.max_collation_tries",
            ),
            (json!({"break_words": 1}), "spell_correction.break_words"),
            (
                json!({"combine_words": "true"}),
                "spell_correction.combine_words",
            ),
            (json!({"readings": 1}), "spell_correction.readings"),
            (
                json!({"language_model": {"field": "f", "confidence": "1"}}),
                "spell_correction.language_model.confidence",
            ),
            (
                json!({"language_model": "title_shingles"}),
                "spell_correction.language_model must be an object",
            ),
            (
                json!({"language_model": {}}),
                "spell_correction.language_model.field is required",
            ),
            (
                json!({"language_model": {"field": "f", "gram_size": -1}}),
                "spell_correction.language_model.gram_size",
            ),
            (
                json!({"language_model": {"field": "f", "max_errors": "1"}}),
                "spell_correction.language_model.max_errors",
            ),
            (
                json!({"language_model": {"field": "f", "fields": "g"}}),
                "unknown key \"fields\" in spell_correction.language_model",
            ),
            (
                json!({"language_model": {"field": "f", "smoothing": {"laplace": {"alpha": "1"}}}}),
                "spell_correction.language_model.smoothing.laplace.alpha must be a number",
            ),
        ];
        let mut accepted = Vec::new();
        for (json, key) in cases {
            match params_from_json(&json) {
                Err(error) if error.contains(key) => {}
                other => accepted.push(format!("{json}: {other:?}")),
            }
        }
        assert!(accepted.is_empty(), "{accepted:?}");
    }

    /// Issue #1998: each switch reaches its own setting, from the JSON form
    /// and from the proto.
    #[test]
    fn each_word_break_switch_is_read() {
        let read = |json: Value| {
            let correction = from_proto(&proto(json)).unwrap();
            (correction.break_words, correction.combine_words)
        };
        assert_eq!(read(json!({})), (false, false));
        assert_eq!(read(json!({"break_words": true})), (true, false));
        assert_eq!(read(json!({"combine_words": true})), (false, true));
        assert_eq!(read(json!({"break_words": false})), (false, false));
        let correction = from_proto(&v1::SpellCorrectionParams {
            combine_words: true,
            ..Default::default()
        })
        .unwrap();
        assert!(!correction.break_words && correction.combine_words);
    }

    /// Issue #2004: each key of `language_model` reaches the correction's
    /// language model, from the JSON form and from the proto; an unset one
    /// keeps the default, and an unset model keeps Solr's order.
    #[test]
    fn the_language_model_is_read() {
        let model = |json: Value| from_proto(&proto(json)).unwrap().language_model;
        assert_eq!(model(json!({})), None);
        assert_eq!(
            model(json!({"language_model": {"field": "t"}})),
            Some(CollationLanguageModel::new("t"))
        );
        assert_eq!(
            model(json!({"language_model": {
                "field": "t",
                "smoothing": {"laplace": {"alpha": 0.7}},
                "real_word_error_likelihood": 0.5,
                "max_errors": 2.0,
                "gram_size": 2,
                "separator": "_",
                "confidence": 2.0,
            }})),
            Some(
                CollationLanguageModel::new("t")
                    .smoothing(Smoothing::Laplace { alpha: 0.7 })
                    .real_word_error_likelihood(0.5)
                    .max_errors(2.0)
                    .gram_size(2)
                    .separator("_")
                    .confidence(2.0)
            )
        );
        let correction = from_proto(&v1::SpellCorrectionParams {
            language_model: Some(v1::CollationLanguageModel {
                field: "t".into(),
                max_errors: Some(1.0),
                confidence: Some(5.0),
                ..Default::default()
            }),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            correction.language_model,
            Some(
                CollationLanguageModel::new("t")
                    .max_errors(1.0)
                    .confidence(5.0)
            )
        );
    }

    /// Issue #2019: `readings` reaches the correction, from the JSON form
    /// and from the proto, and is off by default.
    #[test]
    fn readings_is_read() {
        let read = |json: Value| from_proto(&proto(json)).unwrap().readings;
        assert!(!read(json!({})));
        assert!(read(json!({"readings": true})));
        assert!(!read(json!({"readings": false})));
        let correction = from_proto(&v1::SpellCorrectionParams {
            readings: true,
            ..Default::default()
        })
        .unwrap();
        assert!(correction.readings);
    }

    /// Issue #1994: the string distance is read from its name and number,
    /// and an unknown one is refused, naming the key.
    #[test]
    fn the_string_distance_is_read() {
        assert_eq!(
            from_proto(&proto(json!({}))).unwrap().string_distance,
            StringDistance::Internal
        );
        for distance in StringDistance::ALL {
            let params = proto(json!({"string_distance": distance.as_str().to_ascii_uppercase()}));
            assert_eq!(from_proto(&params).unwrap().string_distance, distance);
        }
        let error = params_from_json(&json!({"string_distance": "hamming"})).unwrap_err();
        assert!(
            error.starts_with("spell_correction.string_distance: unknown string distance"),
            "{error}"
        );
        let status = from_proto(&v1::SpellCorrectionParams {
            string_distance: 6,
            ..Default::default()
        })
        .unwrap_err();
        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert_eq!(status.message(), "unknown string_distance 6");
    }

    /// A mode or comparator number this server does not know is refused,
    /// not read as the default.
    #[test]
    fn an_unknown_enum_number_is_refused() {
        for (params, message) in [
            (
                v1::SpellCorrectionParams {
                    suggest_mode: 4,
                    ..Default::default()
                },
                "unknown suggest_mode 4",
            ),
            (
                v1::SpellCorrectionParams {
                    comparator: 4,
                    ..Default::default()
                },
                "unknown comparator 4",
            ),
        ] {
            let status = from_proto(&params).unwrap_err();
            assert_eq!(status.code(), tonic::Code::InvalidArgument);
            assert_eq!(status.message(), message);
        }
    }

    /// The result keeps each word with its field, offsets and suggestions,
    /// and each collation, best first, with the words it replaced, its total
    /// only when set; `collations` is `[]` when none was found.
    #[test]
    fn the_result_keeps_each_word_and_writes_what_is_set() {
        let result = SpellCorrectionResult {
            suggestions: vec![TermSuggestions {
                field: "title".to_string(),
                token: "greting".to_string(),
                start_offset: 6,
                end_offset: 13,
                words: vec![SuggestWord {
                    string: "greeting".to_string(),
                    score: 0.875,
                    freq: 2,
                }],
            }],
            collations: vec![
                Collation {
                    query: "title:greeting".to_string(),
                    total_hits: Some(TotalHits::exact(2)),
                    corrections: vec![Correction {
                        token: "greting".to_string(),
                        start_offset: 6,
                        end_offset: 13,
                        word: "greeting".to_string(),
                    }],
                },
                Collation {
                    query: "title:greetings".to_string(),
                    total_hits: None,
                    corrections: vec![Correction {
                        token: "greting".to_string(),
                        start_offset: 6,
                        end_offset: 13,
                        word: "greetings".to_string(),
                    }],
                },
            ],
            replaced: true,
        };
        assert_eq!(
            result_to_json(&result_to_proto(&result)),
            json!({
                "suggestions": [{
                    "field": "title", "token": "greting", "start_offset": 6, "end_offset": 13,
                    "suggestions": [{"word": "greeting", "score": 0.875, "freq": 2}],
                }],
                "collations": [
                    {
                        "query": "title:greeting",
                        "total_hits": {"value": 2, "relation": "eq"},
                        "corrections": [{
                            "token": "greting", "start_offset": 6, "end_offset": 13,
                            "word": "greeting",
                        }],
                    },
                    {
                        "query": "title:greetings",
                        "corrections": [{
                            "token": "greting", "start_offset": 6, "end_offset": 13,
                            "word": "greetings",
                        }],
                    },
                ],
                "replaced": true,
            })
        );
        assert_eq!(
            result_to_json(&result_to_proto(&SpellCorrectionResult::default())),
            json!({"suggestions": [], "collations": [], "replaced": false})
        );
    }
}
