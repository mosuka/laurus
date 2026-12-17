//! Conversion of phrase suggestions (Issue #2004) between the `laurus`
//! crate's [`PhraseSuggestRequest`] and [`PhraseSuggestResponse`] and
//! protobuf, and their JSON form, with the [`Smoothing`] and the
//! [`CollationLanguageModel`] that a search's spell correction shares
//! ([`super::spell_correction`]).
//!
//! [`from_proto`] and [`response_to_proto`] serve the gRPC `SuggestPhrase`
//! call. [`request_from_json`] and [`response_to_json`] are the one JSON
//! form that the HTTP gateway's `POST /v1/suggest_phrase`, the MCP
//! `suggest_phrase` tool and the CLI's JSON output share, so that their
//! keys and checks cannot drift apart. The checker's settings are read as a
//! suggest request's are ([`super::suggest`]).

use laurus::spelling::Smoothing;
use laurus::{
    CollationLanguageModel, PhraseSuggestRequest, PhraseSuggestResponse, StringDistance,
    SuggestMode, SuggestWordComparator,
};
use serde_json::{Map, Value, json};

use crate::convert::json::{
    json_optional_bool, json_optional_f64, json_optional_str, json_optional_u32,
    reject_unknown_keys,
};
use crate::convert::suggest::{
    comparator_from_proto, comparator_to_proto, json_optional_f32, parse_name,
    string_distance_from_proto, string_distance_to_proto, suggest_mode_from_proto,
    suggest_mode_to_proto,
};
use crate::proto::laurus::v1;

/// The keys of the JSON form of a phrase suggest request, which
/// [`request_from_json`] takes: the fields of [`v1::SuggestPhraseRequest`],
/// with `smoothing` as [`smoothing_from_json`] reads it and
/// `suggest_mode`, `comparator` and `string_distance` as the names
/// [`SuggestMode::as_str`], [`SuggestWordComparator::as_str`] and
/// [`StringDistance::as_str`] give. The MCP `suggest_phrase` tool's
/// parameters are these keys.
pub const PHRASE_SUGGEST_REQUEST_KEYS: &[&str] = &[
    "field",
    "text",
    "size",
    "gram_size",
    "real_word_error_likelihood",
    "confidence",
    "max_errors",
    "separator",
    "token_limit",
    "smoothing",
    "pre_tag",
    "post_tag",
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
    "string_distance",
    "readings",
];

/// The keys of the JSON form of a spell correction's `language_model`,
/// which [`language_model_from_json`] takes: the fields of
/// [`v1::CollationLanguageModel`].
pub const LANGUAGE_MODEL_KEYS: &[&str] = &[
    "field",
    "smoothing",
    "real_word_error_likelihood",
    "max_errors",
    "gram_size",
    "separator",
    "confidence",
];

/// The keys of the JSON form of a smoothing, one of which is set.
pub const SMOOTHING_KEYS: &[&str] = &["stupid_backoff", "laplace", "linear_interpolation"];

/// Build a [`PhraseSuggestRequest`] from the proto request. An unset
/// setting, and an unspecified mode, comparator or string distance, keep
/// the `laurus` default; the engine checks the values.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for a `suggest_mode`, `comparator` or
/// `string_distance` number this server does not know, instead of reading
/// it as the default, and for a `pre_tag` without a `post_tag` or the
/// reverse.
#[allow(clippy::result_large_err)]
pub fn from_proto(proto: &v1::SuggestPhraseRequest) -> Result<PhraseSuggestRequest, tonic::Status> {
    let mut request = PhraseSuggestRequest::new(proto.field.clone(), proto.text.clone());
    if let Some(size) = proto.size {
        request.size = size as usize;
    }
    if let Some(gram_size) = proto.gram_size {
        request.gram_size = Some(gram_size as usize);
    }
    if let Some(likelihood) = proto.real_word_error_likelihood {
        request.real_word_error_likelihood = likelihood;
    }
    if let Some(confidence) = proto.confidence {
        request.confidence = confidence;
    }
    if let Some(max_errors) = proto.max_errors {
        request.max_errors = max_errors;
    }
    if let Some(separator) = &proto.separator {
        request.separator = separator.clone();
    }
    if let Some(token_limit) = proto.token_limit {
        request.token_limit = token_limit as usize;
    }
    request.smoothing = smoothing_from_proto(proto.smoothing.as_ref());
    request.highlight = match (&proto.pre_tag, &proto.post_tag) {
        (Some(pre_tag), Some(post_tag)) => Some((pre_tag.clone(), post_tag.clone())),
        (None, None) => None,
        _ => {
            return Err(tonic::Status::invalid_argument(
                "pre_tag and post_tag must be set together",
            ));
        }
    };
    if let Some(num_sug) = proto.num_sug {
        request.num_sug = num_sug as usize;
    }
    if let Some(suggest_mode) = suggest_mode_from_proto(proto.suggest_mode)? {
        request.suggest_mode = suggest_mode;
    }
    if let Some(max_edits) = proto.max_edits {
        request.max_edits = max_edits;
    }
    if let Some(min_prefix) = proto.min_prefix {
        request.min_prefix = min_prefix as usize;
    }
    if let Some(max_inspections) = proto.max_inspections {
        request.max_inspections = max_inspections as usize;
    }
    if let Some(accuracy) = proto.accuracy {
        request.accuracy = accuracy;
    }
    if let Some(threshold_frequency) = proto.threshold_frequency {
        request.threshold_frequency = threshold_frequency;
    }
    if let Some(min_query_length) = proto.min_query_length {
        request.min_query_length = min_query_length as usize;
    }
    if let Some(max_query_length) = proto.max_query_length {
        request.max_query_length = Some(max_query_length as usize);
    }
    if let Some(max_query_frequency) = proto.max_query_frequency {
        request.max_query_frequency = max_query_frequency;
    }
    if let Some(comparator) = comparator_from_proto(proto.comparator)? {
        request.comparator = comparator;
    }
    if let Some(string_distance) = string_distance_from_proto(proto.string_distance)? {
        request.string_distance = string_distance;
    }
    // Issue #2019.
    request.readings = proto.readings;
    Ok(request)
}

/// The smoothing a proto smoothing names. Unset, or with no model set, is
/// the default, stupid backoff with a discount of 0.4; an unset discount
/// or alpha keeps its default. The engine checks the values.
pub fn smoothing_from_proto(proto: Option<&v1::Smoothing>) -> Smoothing {
    use v1::smoothing::Model;
    match proto.and_then(|smoothing| smoothing.model.as_ref()) {
        None => Smoothing::default(),
        Some(Model::StupidBackoff(model)) => Smoothing::StupidBackoff {
            discount: model.discount.unwrap_or(Smoothing::DEFAULT_DISCOUNT),
        },
        Some(Model::Laplace(model)) => Smoothing::Laplace {
            alpha: model.alpha.unwrap_or(Smoothing::DEFAULT_ALPHA),
        },
        Some(Model::LinearInterpolation(model)) => Smoothing::LinearInterpolation {
            trigram_lambda: model.trigram_lambda,
            bigram_lambda: model.bigram_lambda,
            unigram_lambda: model.unigram_lambda,
        },
    }
}

/// Build a search's [`CollationLanguageModel`] from its proto form. An
/// unset setting keeps the `laurus` default; the engine checks the values.
pub(crate) fn language_model_from_proto(
    proto: &v1::CollationLanguageModel,
) -> CollationLanguageModel {
    let mut model = CollationLanguageModel::new(proto.field.clone());
    model.smoothing = smoothing_from_proto(proto.smoothing.as_ref());
    if let Some(likelihood) = proto.real_word_error_likelihood {
        model.real_word_error_likelihood = likelihood;
    }
    model.max_errors = proto.max_errors;
    model.gram_size = proto.gram_size.map(|gram_size| gram_size as usize);
    if let Some(separator) = &proto.separator {
        model.separator = separator.clone();
    }
    // Issue #2019.
    model.confidence = proto.confidence;
    model
}

/// Convert the engine's response to proto: the suggestions, best first.
pub fn response_to_proto(response: &PhraseSuggestResponse) -> v1::SuggestPhraseResponse {
    v1::SuggestPhraseResponse {
        suggestions: response
            .suggestions
            .iter()
            .map(|suggestion| v1::PhraseSuggestion {
                text: suggestion.text.clone(),
                score: suggestion.score,
                highlighted: suggestion.highlighted.clone(),
            })
            .collect(),
    }
}

/// Parse the JSON form of a phrase suggest request, the body of the HTTP
/// gateway's `POST /v1/suggest_phrase` and the MCP `suggest_phrase` tool's
/// arguments:
///
/// ```json
/// {"field": "title_shingles", "text": "noble prize", "size": 3,
///  "smoothing": {"laplace": {"alpha": 0.7}}, "pre_tag": "<em>", "post_tag": "</em>"}
/// ```
///
/// `field` and `text` are required; the other
/// [`PHRASE_SUGGEST_REQUEST_KEYS`] are optional, and a missing key or
/// `null` keeps the default. `smoothing` is read by
/// [`smoothing_from_json`]. `suggest_mode`, `comparator` and
/// `string_distance` take the names [`SuggestMode::as_str`],
/// [`SuggestWordComparator::as_str`] and [`StringDistance::as_str`] give,
/// in any ASCII case. The values themselves are checked by the engine.
///
/// # Errors
///
/// Returns a message naming the offending key when `json` is not an
/// object, has a key it does not take, lacks `field` or `text`, or has a
/// value of the wrong type, an integer that does not fit `u32`, a mode,
/// comparator or string distance name it does not know, or a malformed
/// smoothing.
pub fn request_from_json(json: &Value) -> Result<v1::SuggestPhraseRequest, String> {
    let obj = json
        .as_object()
        .ok_or_else(|| "phrase suggest request must be an object".to_string())?;
    reject_unknown_keys(
        obj,
        "the phrase suggest request",
        PHRASE_SUGGEST_REQUEST_KEYS,
    )?;
    let required = |key: &str| -> Result<String, String> {
        json_optional_str(obj, key)?
            .map(str::to_string)
            .ok_or_else(|| format!("{key} is required"))
    };
    let string = |key: &str| -> Result<Option<String>, String> {
        Ok(json_optional_str(obj, key)?.map(str::to_string))
    };
    let suggest_mode = json_optional_str(obj, "suggest_mode")?
        .map(|name| parse_name::<SuggestMode>("suggest_mode", name))
        .transpose()?
        .map_or(v1::SuggestMode::Unspecified, suggest_mode_to_proto);
    let comparator = json_optional_str(obj, "comparator")?
        .map(|name| parse_name::<SuggestWordComparator>("comparator", name))
        .transpose()?
        .map_or(v1::SuggestWordComparator::Unspecified, comparator_to_proto);
    let string_distance = json_optional_str(obj, "string_distance")?
        .map(|name| parse_name::<StringDistance>("string_distance", name))
        .transpose()?
        .map_or(v1::StringDistance::Unspecified, string_distance_to_proto);
    Ok(v1::SuggestPhraseRequest {
        field: required("field")?,
        text: required("text")?,
        size: json_optional_u32(obj, "size")?,
        gram_size: json_optional_u32(obj, "gram_size")?,
        real_word_error_likelihood: json_optional_f32(obj, "real_word_error_likelihood")?,
        confidence: json_optional_f32(obj, "confidence")?,
        max_errors: json_optional_f32(obj, "max_errors")?,
        separator: string("separator")?,
        token_limit: json_optional_u32(obj, "token_limit")?,
        smoothing: optional_smoothing(obj, "smoothing")?,
        pre_tag: string("pre_tag")?,
        post_tag: string("post_tag")?,
        num_sug: json_optional_u32(obj, "num_sug")?,
        suggest_mode: suggest_mode.into(),
        max_edits: json_optional_u32(obj, "max_edits")?,
        min_prefix: json_optional_u32(obj, "min_prefix")?,
        max_inspections: json_optional_u32(obj, "max_inspections")?,
        accuracy: json_optional_f32(obj, "accuracy")?,
        threshold_frequency: json_optional_f32(obj, "threshold_frequency")?,
        min_query_length: json_optional_u32(obj, "min_query_length")?,
        max_query_length: json_optional_u32(obj, "max_query_length")?,
        max_query_frequency: json_optional_f32(obj, "max_query_frequency")?,
        comparator: comparator.into(),
        string_distance: string_distance.into(),
        readings: json_optional_bool(obj, "readings")?.unwrap_or_default(),
    })
}

/// Read the optional smoothing `key` of `obj`; `null` is the same as a
/// missing key. An error names the key.
fn optional_smoothing(
    obj: &Map<String, Value>,
    key: &str,
) -> Result<Option<v1::Smoothing>, String> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => smoothing_from_json(value, key).map(Some),
    }
}

/// Parse the JSON form of a smoothing, `path` naming it in the errors
/// (`smoothing`, `spell_correction.language_model.smoothing`): exactly one
/// of
///
/// ```json
/// {"stupid_backoff": {"discount": 0.4}}
/// {"laplace": {"alpha": 0.5}}
/// {"linear_interpolation": {"trigram_lambda": 0.6, "bigram_lambda": 0.3, "unigram_lambda": 0.1}}
/// ```
///
/// A missing or `null` `discount` or `alpha` keeps its default, so
/// `{"laplace": {}}` is Laplace smoothing with 0.5; the three lambdas are
/// required, as Elasticsearch requires them. The values themselves are
/// checked by the engine.
///
/// # Errors
///
/// Returns a message naming the offending key when `json` or the model's
/// value is not an object, when neither or more than one model is set,
/// when a key is not one the model takes, when a number is not a number,
/// or when a lambda is missing.
pub fn smoothing_from_json(json: &Value, path: &str) -> Result<v1::Smoothing, String> {
    use v1::smoothing::Model;
    let obj = json
        .as_object()
        .ok_or_else(|| format!("{path} must be an object"))?;
    reject_unknown_keys(obj, path, SMOOTHING_KEYS)?;
    let set: Vec<(&String, &Value)> = obj.iter().filter(|(_, value)| !value.is_null()).collect();
    let [(name, value)] = set.as_slice() else {
        return Err(format!(
            "{path} must have exactly one of \"stupid_backoff\", \"laplace\" and \
             \"linear_interpolation\""
        ));
    };
    let model_path = format!("{path}.{name}");
    let model = value
        .as_object()
        .ok_or_else(|| format!("{model_path} must be an object"))?;
    let number =
        |key: &str| json_optional_f64(model, key).map_err(|error| format!("{model_path}.{error}"));
    let model = match name.as_str() {
        "stupid_backoff" => {
            reject_unknown_keys(model, &model_path, &["discount"])?;
            Model::StupidBackoff(v1::StupidBackoff {
                discount: number("discount")?,
            })
        }
        "laplace" => {
            reject_unknown_keys(model, &model_path, &["alpha"])?;
            Model::Laplace(v1::Laplace {
                alpha: number("alpha")?,
            })
        }
        _ => {
            let lambdas = ["trigram_lambda", "bigram_lambda", "unigram_lambda"];
            reject_unknown_keys(model, &model_path, &lambdas)?;
            let lambda =
                |key: &str| number(key)?.ok_or_else(|| format!("{model_path}.{key} is required"));
            Model::LinearInterpolation(v1::LinearInterpolation {
                trigram_lambda: lambda("trigram_lambda")?,
                bigram_lambda: lambda("bigram_lambda")?,
                unigram_lambda: lambda("unigram_lambda")?,
            })
        }
    };
    Ok(v1::Smoothing { model: Some(model) })
}

/// Parse the JSON form of a spell correction's `language_model`, `path`
/// naming it in the errors (`spell_correction.language_model`):
///
/// ```json
/// {"field": "title_shingles", "max_errors": 2, "smoothing": {"laplace": {"alpha": 0.5}}}
/// ```
///
/// `field` is required; the other [`LANGUAGE_MODEL_KEYS`] are optional, and
/// a missing key or `null` keeps the default. The values themselves are
/// checked by the engine.
///
/// # Errors
///
/// Returns a message naming the offending key when `json` is not an
/// object, has a key it does not take, lacks `field`, has a value of the
/// wrong type or an integer that does not fit `u32`, or has a malformed
/// smoothing.
pub fn language_model_from_json(
    json: &Value,
    path: &str,
) -> Result<v1::CollationLanguageModel, String> {
    let obj = json
        .as_object()
        .ok_or_else(|| format!("{path} must be an object"))?;
    reject_unknown_keys(obj, path, LANGUAGE_MODEL_KEYS)?;
    let named = |error: String| format!("{path}.{error}");
    let smoothing = match obj.get("smoothing") {
        None | Some(Value::Null) => None,
        Some(value) => Some(smoothing_from_json(value, &format!("{path}.smoothing"))?),
    };
    Ok(v1::CollationLanguageModel {
        field: json_optional_str(obj, "field")
            .map_err(named)?
            .map(str::to_string)
            .ok_or_else(|| format!("{path}.field is required"))?,
        smoothing,
        real_word_error_likelihood: json_optional_f32(obj, "real_word_error_likelihood")
            .map_err(named)?,
        max_errors: json_optional_f32(obj, "max_errors").map_err(named)?,
        gram_size: json_optional_u32(obj, "gram_size").map_err(named)?,
        separator: json_optional_str(obj, "separator")
            .map_err(named)?
            .map(str::to_string),
        confidence: json_optional_f32(obj, "confidence").map_err(named)?,
    })
}

/// Convert a proto response to its JSON form, the body of
/// `POST /v1/suggest_phrase`, the MCP `suggest_phrase` tool's result and
/// the CLI's JSON output:
///
/// ```json
/// {"suggestions": [{"text": "nobel prize", "score": 0.48614594,
///                   "highlighted": "<em>nobel</em> prize"}]}
/// ```
///
/// A suggestion's `"highlighted"` is present only when the request asked
/// for it.
pub fn response_to_json(response: &v1::SuggestPhraseResponse) -> Value {
    json!({
        "suggestions": response
            .suggestions
            .iter()
            .map(|suggestion| {
                let mut body = json!({"text": suggestion.text, "score": suggestion.score});
                if let Some(highlighted) = &suggestion.highlighted {
                    body["highlighted"] = json!(highlighted);
                }
                body
            })
            .collect::<Vec<_>>(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use laurus::PhraseSuggestion;

    fn proto(json: Value) -> v1::SuggestPhraseRequest {
        request_from_json(&json).unwrap()
    }

    /// Unset settings keep the `laurus` defaults, the comparator `Score`
    /// and stupid backoff among them.
    #[test]
    fn an_unset_setting_keeps_the_default() {
        let request = from_proto(&proto(json!({"field": "f", "text": "t"}))).unwrap();
        assert_eq!(request, PhraseSuggestRequest::new("f", "t"));
        assert_eq!(
            from_proto(&v1::SuggestPhraseRequest {
                field: "f".into(),
                text: "t".into(),
                ..Default::default()
            })
            .unwrap(),
            PhraseSuggestRequest::new("f", "t")
        );
    }

    /// Each key reaches its proto field and then the engine's request.
    #[test]
    fn each_key_reaches_the_request() {
        let request = from_proto(&proto(json!({
            "field": "f",
            "text": "t",
            "size": 3,
            "gram_size": 2,
            "real_word_error_likelihood": 0.5,
            "confidence": 0.0,
            "max_errors": 2.0,
            "separator": "_",
            "token_limit": 20,
            "smoothing": {"laplace": {"alpha": 0.7}},
            "pre_tag": "<b>",
            "post_tag": "</b>",
            "num_sug": 4,
            "suggest_mode": "always",
            "max_edits": 1,
            "min_prefix": 2,
            "max_inspections": 7,
            "accuracy": 0.25,
            "threshold_frequency": 2.0,
            "min_query_length": 3,
            "max_query_length": 9,
            "max_query_frequency": 0.5,
            "comparator": "frequency",
            "string_distance": "levenshtein",
            "readings": true,
        })))
        .unwrap();
        let expected = PhraseSuggestRequest::new("f", "t")
            .size(3)
            .gram_size(2)
            .real_word_error_likelihood(0.5)
            .confidence(0.0)
            .max_errors(2.0)
            .separator("_")
            .token_limit(20)
            .smoothing(Smoothing::Laplace { alpha: 0.7 })
            .highlight("<b>", "</b>")
            .num_sug(4)
            .suggest_mode(SuggestMode::Always)
            .max_edits(1)
            .min_prefix(2)
            .max_inspections(7)
            .accuracy(0.25)
            .threshold_frequency(2.0)
            .min_query_length(3)
            .max_query_length(9)
            .max_query_frequency(0.5)
            .comparator(SuggestWordComparator::Frequency)
            .string_distance(StringDistance::Levenshtein)
            .readings(true);
        assert_eq!(request, expected);
        assert_eq!(PHRASE_SUGGEST_REQUEST_KEYS.len(), 25);
    }

    /// Each smoothing is read, an unset discount or alpha keeping its
    /// default, from the JSON form and from the proto.
    #[test]
    fn each_smoothing_is_read() {
        let read = |smoothing: Value| {
            from_proto(&proto(
                json!({"field": "f", "text": "t", "smoothing": smoothing}),
            ))
            .unwrap()
            .smoothing
        };
        let cases = [
            (
                json!({"stupid_backoff": {"discount": 0.3}}),
                Smoothing::StupidBackoff { discount: 0.3 },
            ),
            (
                json!({"stupid_backoff": {}}),
                Smoothing::StupidBackoff {
                    discount: Smoothing::DEFAULT_DISCOUNT,
                },
            ),
            (
                json!({"laplace": {"alpha": 0.7}}),
                Smoothing::Laplace { alpha: 0.7 },
            ),
            (
                json!({"laplace": {"alpha": null}}),
                Smoothing::Laplace {
                    alpha: Smoothing::DEFAULT_ALPHA,
                },
            ),
            (
                json!({"linear_interpolation": {
                    "trigram_lambda": 0.6, "bigram_lambda": 0.3, "unigram_lambda": 0.1,
                }}),
                Smoothing::LinearInterpolation {
                    trigram_lambda: 0.6,
                    bigram_lambda: 0.3,
                    unigram_lambda: 0.1,
                },
            ),
            (
                json!({"laplace": {"alpha": 0.7}, "stupid_backoff": null}),
                Smoothing::Laplace { alpha: 0.7 },
            ),
        ];
        let mut wrong = Vec::new();
        for (json, expected) in cases {
            let read = read(json.clone());
            if read != expected {
                wrong.push(format!("{json}: {read:?}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:?}");
        assert_eq!(smoothing_from_proto(None), Smoothing::default());
        assert_eq!(
            smoothing_from_proto(Some(&v1::Smoothing::default())),
            Smoothing::default()
        );
    }

    /// A key the request does not take is named, and `null` is the same as
    /// a missing key.
    #[test]
    fn an_unknown_key_is_refused_and_null_is_omitted() {
        let err = request_from_json(&json!({"field": "f", "text": "t", "sise": 3})).unwrap_err();
        assert!(
            err.starts_with(
                "unknown key \"sise\" in the phrase suggest request (expected \"field\""
            ),
            "{err}"
        );
        let mut every_key_null = Map::new();
        for key in PHRASE_SUGGEST_REQUEST_KEYS {
            every_key_null.insert(key.to_string(), Value::Null);
        }
        every_key_null.insert("field".into(), json!("f"));
        every_key_null.insert("text".into(), json!("t"));
        assert_eq!(
            request_from_json(&Value::Object(every_key_null)).unwrap(),
            proto(json!({"field": "f", "text": "t"}))
        );
    }

    /// A malformed request or smoothing is refused with a message naming
    /// the key.
    #[test]
    fn a_malformed_request_is_refused() {
        let with = |key: &str, value: Value| {
            let mut body = json!({"field": "f", "text": "t"});
            body[key] = value;
            body
        };
        let cases = [
            (json!([]), "phrase suggest request must be an object"),
            (json!({"text": "t"}), "field is required"),
            (json!({"field": "f"}), "text is required"),
            (
                with("size", json!(-1)),
                "size must be an integer between 0 and 4294967295",
            ),
            (
                with("gram_size", json!(1.5)),
                "gram_size must be an integer between 0 and 4294967295",
            ),
            (
                with("confidence", json!("1")),
                "confidence must be a number",
            ),
            (with("separator", json!(1)), "separator must be a string"),
            (with("readings", json!(1)), "readings must be true or false"),
            (with("pre_tag", json!(["<b>"])), "pre_tag must be a string"),
            (
                with("comparator", json!("sort")),
                "comparator: unknown comparator \"sort\", expected one of: noisy_channel, score, \
                 frequency",
            ),
            (
                with("smoothing", json!("laplace")),
                "smoothing must be an object",
            ),
            (
                with("smoothing", json!({})),
                "smoothing must have exactly one of \"stupid_backoff\", \"laplace\" and \
                 \"linear_interpolation\"",
            ),
            (
                with("smoothing", json!({"laplace": {}, "stupid_backoff": {}})),
                "smoothing must have exactly one of \"stupid_backoff\", \"laplace\" and \
                 \"linear_interpolation\"",
            ),
            (
                with("smoothing", json!({"laplace": 0.5})),
                "smoothing.laplace must be an object",
            ),
            (
                with("smoothing", json!({"laplace": {"alpha": "0.5"}})),
                "smoothing.laplace.alpha must be a number",
            ),
            (
                with("smoothing", json!({"stupid_backoff": {"discount": true}})),
                "smoothing.stupid_backoff.discount must be a number",
            ),
            (
                with(
                    "smoothing",
                    json!({"linear_interpolation": {"trigram_lambda": 0.5, "bigram_lambda": 0.5}}),
                ),
                "smoothing.linear_interpolation.unigram_lambda is required",
            ),
        ];
        let mut wrong = Vec::new();
        for (json, expected) in cases {
            match request_from_json(&json) {
                Err(error) if error == expected => {}
                other => wrong.push(format!("{json}: {other:?}")),
            }
        }
        assert!(wrong.is_empty(), "{wrong:?}");
        let unknown = [
            (
                json!({"laplaces": {}}),
                "unknown key \"laplaces\" in smoothing",
            ),
            (
                json!({"laplace": {"alpha": 0.5, "beta": 1}}),
                "unknown key \"beta\" in smoothing.laplace",
            ),
            (
                json!({"stupid_backoff": {"alpha": 0.5}}),
                "unknown key \"alpha\" in smoothing.stupid_backoff",
            ),
            (
                json!({"linear_interpolation": {"lambda": 1}}),
                "unknown key \"lambda\" in smoothing.linear_interpolation",
            ),
        ];
        for (smoothing, expected) in unknown {
            let error = request_from_json(&with("smoothing", smoothing.clone())).unwrap_err();
            assert!(error.starts_with(expected), "{smoothing}: {error}");
        }
    }

    /// A highlight takes both tags: one without the other is refused.
    #[test]
    fn the_highlight_takes_both_tags() {
        let request = from_proto(&proto(
            json!({"field": "f", "text": "t", "pre_tag": "<b>", "post_tag": "</b>"}),
        ))
        .unwrap();
        assert_eq!(
            request.highlight,
            Some(("<b>".to_string(), "</b>".to_string()))
        );
        for one in [json!({"pre_tag": "<b>"}), json!({"post_tag": "</b>"})] {
            let mut body = json!({"field": "f", "text": "t"});
            for (key, value) in one.as_object().unwrap() {
                body[key] = value.clone();
            }
            let status = from_proto(&proto(body)).unwrap_err();
            assert_eq!(status.code(), tonic::Code::InvalidArgument);
            assert_eq!(
                status.message(),
                "pre_tag and post_tag must be set together"
            );
        }
    }

    /// An enum number this server does not know is refused, not read as the
    /// default.
    #[test]
    fn an_unknown_enum_number_is_refused() {
        let base = v1::SuggestPhraseRequest {
            field: "f".into(),
            text: "t".into(),
            ..Default::default()
        };
        let cases = [
            v1::SuggestPhraseRequest {
                suggest_mode: 9,
                ..base.clone()
            },
            v1::SuggestPhraseRequest {
                comparator: 9,
                ..base.clone()
            },
            v1::SuggestPhraseRequest {
                string_distance: 9,
                ..base.clone()
            },
        ];
        for request in cases {
            let status = from_proto(&request).unwrap_err();
            assert_eq!(status.code(), tonic::Code::InvalidArgument);
        }
    }

    /// The response keeps each suggestion in order, and writes
    /// `highlighted` only when it is set.
    #[test]
    fn the_response_keeps_each_suggestion() {
        let response = PhraseSuggestResponse {
            suggestions: vec![
                PhraseSuggestion {
                    text: "nobel prize".into(),
                    highlighted: Some("<em>nobel</em> prize".into()),
                    score: 0.5,
                },
                PhraseSuggestion {
                    text: "noble prize".into(),
                    highlighted: None,
                    score: 0.25,
                },
            ],
        };
        let proto = response_to_proto(&response);
        assert_eq!(proto.suggestions.len(), 2);
        assert_eq!(
            response_to_json(&proto),
            json!({"suggestions": [
                {"text": "nobel prize", "score": 0.5, "highlighted": "<em>nobel</em> prize"},
                {"text": "noble prize", "score": 0.25},
            ]})
        );
        assert_eq!(
            response_to_json(&response_to_proto(&PhraseSuggestResponse::default())),
            json!({"suggestions": []})
        );
    }
}
