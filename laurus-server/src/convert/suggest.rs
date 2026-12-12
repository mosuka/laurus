//! Conversion of spelling suggestions (Issue #1945) between the `laurus`
//! crate's [`SuggestRequest`] and [`SuggestResponse`] and protobuf, and
//! their JSON form.
//!
//! [`from_proto`] and [`response_to_proto`] serve the gRPC `Suggest` call.
//! The enum readers and the token's proto and JSON are shared with the
//! search's spell correction (Issue #1960,
//! [`spell_correction`](super::spell_correction)).
//! [`request_from_json`] and [`response_to_json`] are the one JSON form
//! that the HTTP gateway's `POST /v1/suggest`, the MCP `suggest` tool and
//! the CLI's JSON output share, so that their keys and checks cannot drift
//! apart.

use std::str::FromStr;

use laurus::{
    LaurusError, StringDistance, SuggestMode, SuggestRequest, SuggestResponse,
    SuggestWordComparator, TermSuggestions,
};
use serde_json::{Value, json};

use crate::convert::json::{
    json_optional_f64, json_optional_str, json_optional_u32, reject_unknown_keys,
};
use crate::proto::laurus::v1;

/// The keys of the JSON form of a suggest request, which
/// [`request_from_json`] takes: the fields of [`v1::SuggestRequest`], with
/// `suggest_mode`, `comparator` and `string_distance` as the names
/// [`SuggestMode::as_str`], [`SuggestWordComparator::as_str`] and
/// [`StringDistance::as_str`] give. The MCP `suggest` tool's parameters
/// are these keys.
pub const SUGGEST_REQUEST_KEYS: &[&str] = &[
    "field",
    "text",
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
];

/// Build a [`SuggestRequest`] from the proto request. An unset setting, and
/// an unspecified mode, comparator or string distance, keep the `laurus`
/// default; the engine checks the values.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for a `suggest_mode`, `comparator` or
/// `string_distance` number this server does not know, such as one a newer client sends, instead of
/// reading it as the default.
#[allow(clippy::result_large_err)]
pub fn from_proto(proto: &v1::SuggestRequest) -> Result<SuggestRequest, tonic::Status> {
    let mut request = SuggestRequest::new(proto.field.clone(), proto.text.clone());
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
    Ok(request)
}

/// The mode a proto `suggest_mode` names; `None` for unspecified.
#[allow(clippy::result_large_err)]
pub(crate) fn suggest_mode_from_proto(value: i32) -> Result<Option<SuggestMode>, tonic::Status> {
    match v1::SuggestMode::try_from(value) {
        Ok(v1::SuggestMode::Unspecified) => Ok(None),
        Ok(v1::SuggestMode::WhenNotInIndex) => Ok(Some(SuggestMode::WhenNotInIndex)),
        Ok(v1::SuggestMode::MorePopular) => Ok(Some(SuggestMode::MorePopular)),
        Ok(v1::SuggestMode::Always) => Ok(Some(SuggestMode::Always)),
        Err(_) => Err(tonic::Status::invalid_argument(format!(
            "unknown suggest_mode {value}"
        ))),
    }
}

/// The comparator a proto `comparator` names; `None` for unspecified.
#[allow(clippy::result_large_err)]
pub(crate) fn comparator_from_proto(
    value: i32,
) -> Result<Option<SuggestWordComparator>, tonic::Status> {
    match v1::SuggestWordComparator::try_from(value) {
        Ok(v1::SuggestWordComparator::Unspecified) => Ok(None),
        Ok(v1::SuggestWordComparator::NoisyChannel) => {
            Ok(Some(SuggestWordComparator::NoisyChannel))
        }
        Ok(v1::SuggestWordComparator::Score) => Ok(Some(SuggestWordComparator::Score)),
        Ok(v1::SuggestWordComparator::Frequency) => Ok(Some(SuggestWordComparator::Frequency)),
        Err(_) => Err(tonic::Status::invalid_argument(format!(
            "unknown comparator {value}"
        ))),
    }
}

/// The string distance a proto `string_distance` names; `None` for
/// unspecified (Issue #1994).
#[allow(clippy::result_large_err)]
pub(crate) fn string_distance_from_proto(
    value: i32,
) -> Result<Option<StringDistance>, tonic::Status> {
    match v1::StringDistance::try_from(value) {
        Ok(v1::StringDistance::Unspecified) => Ok(None),
        Ok(v1::StringDistance::Internal) => Ok(Some(StringDistance::Internal)),
        Ok(v1::StringDistance::DamerauLevenshtein) => Ok(Some(StringDistance::DamerauLevenshtein)),
        Ok(v1::StringDistance::Levenshtein) => Ok(Some(StringDistance::Levenshtein)),
        Ok(v1::StringDistance::JaroWinkler) => Ok(Some(StringDistance::JaroWinkler)),
        Ok(v1::StringDistance::Ngram) => Ok(Some(StringDistance::NGram)),
        Err(_) => Err(tonic::Status::invalid_argument(format!(
            "unknown string_distance {value}"
        ))),
    }
}

/// The proto number of a mode.
pub(crate) fn suggest_mode_to_proto(mode: SuggestMode) -> v1::SuggestMode {
    match mode {
        SuggestMode::WhenNotInIndex => v1::SuggestMode::WhenNotInIndex,
        SuggestMode::MorePopular => v1::SuggestMode::MorePopular,
        SuggestMode::Always => v1::SuggestMode::Always,
    }
}

/// The proto number of a comparator.
pub(crate) fn comparator_to_proto(comparator: SuggestWordComparator) -> v1::SuggestWordComparator {
    match comparator {
        SuggestWordComparator::NoisyChannel => v1::SuggestWordComparator::NoisyChannel,
        SuggestWordComparator::Score => v1::SuggestWordComparator::Score,
        SuggestWordComparator::Frequency => v1::SuggestWordComparator::Frequency,
    }
}

/// The proto number of a string distance (Issue #1994).
pub(crate) fn string_distance_to_proto(distance: StringDistance) -> v1::StringDistance {
    match distance {
        StringDistance::Internal => v1::StringDistance::Internal,
        StringDistance::DamerauLevenshtein => v1::StringDistance::DamerauLevenshtein,
        StringDistance::Levenshtein => v1::StringDistance::Levenshtein,
        StringDistance::JaroWinkler => v1::StringDistance::JaroWinkler,
        StringDistance::NGram => v1::StringDistance::Ngram,
    }
}

/// Convert the engine's response to proto: one entry per token, each with
/// its suggestions, empty if it has none.
pub fn response_to_proto(response: &SuggestResponse) -> v1::SuggestResponse {
    v1::SuggestResponse {
        tokens: response.tokens.iter().map(token_to_proto).collect(),
    }
}

/// Convert one token and its suggestions to proto, with the field it was
/// checked in: a suggest response's token, or a word of a search's spell
/// correction (Issue #1960).
pub(crate) fn token_to_proto(token: &TermSuggestions) -> v1::TokenSuggestions {
    v1::TokenSuggestions {
        token: token.token.clone(),
        start_offset: token.start_offset as u64,
        end_offset: token.end_offset as u64,
        suggestions: token
            .words
            .iter()
            .map(|word| v1::Suggestion {
                word: word.string.clone(),
                score: word.score,
                freq: word.freq,
            })
            .collect(),
        field: token.field.clone(),
    }
}

/// Parse the JSON form of a suggest request, the body of the HTTP gateway's
/// `POST /v1/suggest` and the MCP `suggest` tool's arguments:
///
/// ```json
/// {"field": "title", "text": "serch engne", "num_sug": 3, "suggest_mode": "more_popular"}
/// ```
///
/// `field` and `text` are required; the other [`SUGGEST_REQUEST_KEYS`] are
/// optional, and a missing key or `null` keeps the default.
/// `suggest_mode`, `comparator` and `string_distance` take the names
/// [`SuggestMode::as_str`], [`SuggestWordComparator::as_str`] and
/// [`StringDistance::as_str`] give, in any ASCII case. The values
/// themselves are checked by the engine.
///
/// # Errors
///
/// Returns a message naming the offending key when `json` is not an
/// object, has a key it does not take, lacks `field` or `text`, or has a
/// value of the wrong type, an integer that does not fit `u32`, or a
/// mode, comparator or string distance name it does not know.
pub fn request_from_json(json: &Value) -> Result<v1::SuggestRequest, String> {
    let obj = json
        .as_object()
        .ok_or_else(|| "suggest request must be an object".to_string())?;
    reject_unknown_keys(obj, "the suggest request", SUGGEST_REQUEST_KEYS)?;
    let required = |key: &str| -> Result<String, String> {
        json_optional_str(obj, key)?
            .map(str::to_string)
            .ok_or_else(|| format!("{key} is required"))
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
    Ok(v1::SuggestRequest {
        field: required("field")?,
        text: required("text")?,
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
    })
}

/// Read a mode, comparator or string distance name with its `FromStr`,
/// naming `key` in the error.
pub(crate) fn parse_name<T>(key: &str, name: &str) -> Result<T, String>
where
    T: FromStr<Err = LaurusError>,
{
    T::from_str(name).map_err(|error| match error {
        LaurusError::InvalidArgument(reason) => format!("{key}: {reason}"),
        other => format!("{key}: {other}"),
    })
}

/// Read the optional number `key` of `obj` as an `f32`. A number too large
/// for `f32` becomes infinite, which the engine refuses as not finite.
pub(crate) fn json_optional_f32(
    obj: &serde_json::Map<String, Value>,
    key: &str,
) -> Result<Option<f32>, String> {
    Ok(json_optional_f64(obj, key)?.map(|value| value as f32))
}

/// Convert a proto response to its JSON form, the body of
/// `POST /v1/suggest`, the MCP `suggest` tool's result and the CLI's JSON
/// output:
///
/// ```json
/// {"tokens": [{"field": "title", "token": "serch", "start_offset": 0, "end_offset": 5,
///              "suggestions": [{"word": "search", "score": 0.8, "freq": 2}]}]}
/// ```
///
/// A token without suggestions has `"suggestions": []`.
pub fn response_to_json(response: &v1::SuggestResponse) -> Value {
    json!({
        "tokens": response.tokens.iter().map(token_to_json).collect::<Vec<_>>(),
    })
}

/// The JSON form of one token and its suggestions, in a suggest response
/// and in a search's spell correction (Issue #1960).
pub(crate) fn token_to_json(token: &v1::TokenSuggestions) -> Value {
    json!({
        "field": token.field,
        "token": token.token,
        "start_offset": token.start_offset,
        "end_offset": token.end_offset,
        "suggestions": token
            .suggestions
            .iter()
            .map(|suggestion| json!({
                "word": suggestion.word,
                "score": suggestion.score,
                "freq": suggestion.freq,
            }))
            .collect::<Vec<_>>(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use laurus::{SuggestWord, TermSuggestions};

    fn proto(json: Value) -> v1::SuggestRequest {
        request_from_json(&json).unwrap()
    }

    /// Unset settings keep the `laurus` defaults, and so do an unspecified
    /// mode and comparator.
    #[test]
    fn an_unset_setting_keeps_the_default() {
        let request = from_proto(&proto(json!({"field": "title", "text": "serch"}))).unwrap();
        assert_eq!(request, SuggestRequest::new("title", "serch"));
    }

    /// Each key reaches its proto field and then the engine's request.
    #[test]
    fn each_key_reaches_the_request() {
        let request = from_proto(&proto(json!({
            "field": "title",
            "text": "serch",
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
            "string_distance": "jaro_winkler",
        })))
        .unwrap();
        assert_eq!(request.field, "title");
        assert_eq!(request.text, "serch");
        assert_eq!(request.num_sug, 3);
        assert_eq!(request.suggest_mode, SuggestMode::MorePopular);
        assert_eq!(request.max_edits, 1);
        assert_eq!(request.min_prefix, 2);
        assert_eq!(request.max_inspections, 7);
        assert_eq!(request.accuracy, 0.25);
        assert_eq!(request.threshold_frequency, 2.0);
        assert_eq!(request.min_query_length, 3);
        assert_eq!(request.max_query_length, Some(9));
        assert_eq!(request.max_query_frequency, 0.5);
        assert_eq!(request.comparator, SuggestWordComparator::Frequency);
        assert_eq!(request.string_distance, StringDistance::JaroWinkler);
        assert_eq!(SUGGEST_REQUEST_KEYS.len(), 14);
    }

    /// Every mode and comparator is read from its name, in any ASCII case,
    /// and reaches the engine's request.
    #[test]
    fn modes_and_comparators_are_read_by_name() {
        for mode in SuggestMode::ALL {
            for name in [mode.as_str().to_string(), mode.as_str().to_uppercase()] {
                let request = proto(json!({"field": "f", "text": "t", "suggest_mode": name}));
                assert_eq!(from_proto(&request).unwrap().suggest_mode, mode, "{name}");
            }
        }
        for comparator in SuggestWordComparator::ALL {
            let request =
                proto(json!({"field": "f", "text": "t", "comparator": comparator.as_str()}));
            assert_eq!(from_proto(&request).unwrap().comparator, comparator);
        }
    }

    /// A key the request does not take is named, and `null` is the same as
    /// a missing key.
    #[test]
    fn an_unknown_key_is_refused_and_null_is_omitted() {
        let err = request_from_json(&json!({"field": "f", "text": "t", "numsug": 3})).unwrap_err();
        assert!(
            err.starts_with("unknown key \"numsug\" in the suggest request (expected \"field\""),
            "{err}"
        );
        let mut every_key_null = serde_json::Map::new();
        for key in SUGGEST_REQUEST_KEYS {
            every_key_null.insert(key.to_string(), Value::Null);
        }
        every_key_null.insert("field".into(), json!("f"));
        every_key_null.insert("text".into(), json!("t"));
        assert_eq!(
            request_from_json(&Value::Object(every_key_null)).unwrap(),
            proto(json!({"field": "f", "text": "t"}))
        );
    }

    /// A malformed request is refused with a message naming the key.
    #[test]
    fn a_malformed_request_is_refused() {
        let cases = [
            (json!([]), "suggest request must be an object"),
            (json!({"text": "t"}), "field is required"),
            (json!({"field": null, "text": "t"}), "field is required"),
            (json!({"field": "f"}), "text is required"),
            (json!({"field": 1, "text": "t"}), "field must be a string"),
            (
                json!({"field": "f", "text": ["t"]}),
                "text must be a string",
            ),
            (
                json!({"field": "f", "text": "t", "num_sug": -1}),
                "num_sug must be an integer between 0 and 4294967295",
            ),
            (
                json!({"field": "f", "text": "t", "max_query_length": 4294967296u64}),
                "max_query_length must be an integer between 0 and 4294967295",
            ),
            (
                json!({"field": "f", "text": "t", "min_prefix": 1.5}),
                "min_prefix must be an integer between 0 and 4294967295",
            ),
            (
                json!({"field": "f", "text": "t", "accuracy": "0.5"}),
                "accuracy must be a number",
            ),
            (
                json!({"field": "f", "text": "t", "suggest_mode": 1}),
                "suggest_mode must be a string",
            ),
            (
                json!({"field": "f", "text": "t", "suggest_mode": "missing"}),
                "suggest_mode: unknown suggest mode \"missing\", expected one of: \
                 when_not_in_index, more_popular, always",
            ),
            (
                json!({"field": "f", "text": "t", "comparator": "sort"}),
                "comparator: unknown comparator \"sort\", expected one of: noisy_channel, score, \
                 frequency",
            ),
        ];
        for (json, expected) in cases {
            assert_eq!(request_from_json(&json).unwrap_err(), expected, "{json}");
        }
    }

    /// A number too large for `f32` is read as infinite, which the engine
    /// refuses, rather than as a default.
    #[test]
    fn a_number_too_large_for_f32_is_infinite() {
        let request = proto(json!({"field": "f", "text": "t", "accuracy": 1e300}));
        assert_eq!(request.accuracy, Some(f32::INFINITY));
    }

    /// Issue #1994: every string distance is read from its name, in any
    /// ASCII case, and reaches the engine's request; an unknown name is
    /// refused, naming the key.
    #[test]
    fn string_distances_are_read_by_name() {
        let request = from_proto(&proto(json!({"field": "f", "text": "t"}))).unwrap();
        assert_eq!(request.string_distance, StringDistance::Internal);
        for distance in StringDistance::ALL {
            let name = distance.as_str();
            for written in [name.to_string(), name.to_ascii_uppercase()] {
                let request = proto(json!({"field": "f", "text": "t", "string_distance": written}));
                assert_eq!(from_proto(&request).unwrap().string_distance, distance);
            }
        }
        let error =
            request_from_json(&json!({"field": "f", "text": "t", "string_distance": "hamming"}))
                .unwrap_err();
        assert!(
            error.starts_with("string_distance: unknown string distance \"hamming\""),
            "{error}"
        );
    }

    /// Issue #1994: each proto string distance number reaches the engine's
    /// request as the value of its name, checked against a table; a number
    /// this server does not know is refused.
    #[test]
    fn each_string_distance_number_reaches_the_request() {
        let distances = [
            (1, StringDistance::Internal),
            (2, StringDistance::DamerauLevenshtein),
            (3, StringDistance::Levenshtein),
            (4, StringDistance::JaroWinkler),
            (5, StringDistance::NGram),
        ];
        for (number, distance) in distances {
            let request = v1::SuggestRequest {
                string_distance: number,
                ..Default::default()
            };
            assert_eq!(
                from_proto(&request).unwrap().string_distance,
                distance,
                "{number}"
            );
            assert_eq!(
                i32::from(string_distance_to_proto(distance)),
                number,
                "{distance:?}"
            );
        }
        let unknown = v1::SuggestRequest {
            string_distance: 6,
            ..Default::default()
        };
        let status = from_proto(&unknown).unwrap_err();
        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert_eq!(status.message(), "unknown string_distance 6");
    }

    /// A mode or comparator number this server does not know is refused,
    /// not read as the default.
    #[test]
    fn an_unknown_enum_number_is_refused() {
        let mode = v1::SuggestRequest {
            suggest_mode: 4,
            ..Default::default()
        };
        let status = from_proto(&mode).unwrap_err();
        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert_eq!(status.message(), "unknown suggest_mode 4");

        let comparator = v1::SuggestRequest {
            comparator: 4,
            ..Default::default()
        };
        let status = from_proto(&comparator).unwrap_err();
        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert_eq!(status.message(), "unknown comparator 4");
    }

    /// Each proto mode and comparator number reaches the engine's request
    /// as the value of its name, checked against a table rather than a
    /// round trip, which would pass with two values swapped both ways.
    #[test]
    fn each_enum_number_reaches_the_request() {
        let modes = [
            (1, SuggestMode::WhenNotInIndex),
            (2, SuggestMode::MorePopular),
            (3, SuggestMode::Always),
        ];
        for (number, mode) in modes {
            let request = v1::SuggestRequest {
                suggest_mode: number,
                ..Default::default()
            };
            assert_eq!(from_proto(&request).unwrap().suggest_mode, mode, "{number}");
            assert_eq!(i32::from(suggest_mode_to_proto(mode)), number, "{mode:?}");
        }
        let comparators = [
            (1, SuggestWordComparator::Score),
            (2, SuggestWordComparator::Frequency),
            (3, SuggestWordComparator::NoisyChannel),
        ];
        for (number, comparator) in comparators {
            let request = v1::SuggestRequest {
                comparator: number,
                ..Default::default()
            };
            assert_eq!(
                from_proto(&request).unwrap().comparator,
                comparator,
                "{number}"
            );
            assert_eq!(
                i32::from(comparator_to_proto(comparator)),
                number,
                "{comparator:?}"
            );
        }
    }

    /// The response keeps each token, its offsets and its suggestions in
    /// order, and a token without suggestions has an empty list.
    #[test]
    fn the_response_keeps_every_token() {
        let word = |string: &str, score: f32, freq: u64| SuggestWord {
            string: string.to_string(),
            score,
            freq,
        };
        let response = SuggestResponse {
            tokens: vec![
                TermSuggestions {
                    field: "title".to_string(),
                    token: "serch".to_string(),
                    start_offset: 0,
                    end_offset: 5,
                    words: vec![word("search", 0.75, 2), word("perch", 0.5, 1)],
                },
                TermSuggestions {
                    field: "title".to_string(),
                    token: "engine".to_string(),
                    start_offset: 6,
                    end_offset: 12,
                    words: Vec::new(),
                },
            ],
        };
        assert_eq!(
            response_to_json(&response_to_proto(&response)),
            json!({"tokens": [
                {"field": "title", "token": "serch", "start_offset": 0, "end_offset": 5, "suggestions": [
                    {"word": "search", "score": 0.75, "freq": 2},
                    {"word": "perch", "score": 0.5, "freq": 1},
                ]},
                {"field": "title", "token": "engine", "start_offset": 6, "end_offset": 12, "suggestions": []},
            ]})
        );
        assert_eq!(
            response_to_json(&v1::SuggestResponse::default()),
            json!({"tokens": []})
        );
    }
}
