//! Spelling suggestions for `Index#suggest` (Issue #1945): the engine's
//! request from the method's keyword arguments, and its response as a Hash
//! of the shape the HTTP gateway's `POST /v1/suggest` returns.

use laurus::{SuggestMode, SuggestRequest, SuggestResponse, SuggestWordComparator};
use magnus::prelude::*;
use magnus::r_hash::ForEach;
use magnus::{Error, Integer, RHash, Ruby, TryConvert, Value};

use crate::errors::laurus_err;

/// The keywords `Index#suggest` takes besides its two positional
/// arguments: the settings of laurus's `SuggestRequest`. There are more of
/// them than magnus's `get_kwargs` takes as optional keywords, so they are
/// read from the keyword Hash here.
const KEYWORDS: [&str; 11] = [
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
];

/// The engine's request for `field`, `text` and the keyword Hash `keywords`.
/// A keyword left out, or `nil`, keeps [`SuggestRequest`]'s default
/// (Issue #1616); the values are checked by the engine.
///
/// # Errors
///
/// Raises `ArgumentError` for a keyword the method does not take, worded as
/// Ruby words it (`unknown keyword: :size`), for a count that is not from 0
/// to `u32::MAX` (as the server reads the counts), and for a
/// `suggest_mode` or `comparator` that is not one of the names laurus
/// reads; `TypeError` for a value of the wrong type, a count that is not an
/// Integer included.
pub fn suggest_request(
    field: String,
    text: String,
    keywords: RHash,
) -> Result<SuggestRequest, Error> {
    let ruby = Ruby::get().expect("called from Ruby thread");
    reject_unknown_keywords(&ruby, keywords)?;
    let get = |name: &str| {
        keywords
            .get(ruby.to_symbol(name))
            .filter(|value| !value.is_nil())
    };
    // An Integer only, as `track_total_hits:` is read: `u32::try_convert`
    // would truncate a Float (`num_sug: 2.9` read as 2).
    let count = |name: &str| -> Result<Option<usize>, Error> {
        get(name)
            .map(|value| {
                let message = || {
                    format!(
                        "{name} must be an Integer from 0 to {}, got {}",
                        u32::MAX,
                        value.inspect()
                    )
                };
                match Integer::from_value(value) {
                    Some(integer) => integer
                        .to_u32()
                        .map(|n| n as usize)
                        .map_err(|_| Error::new(ruby.exception_arg_error(), message())),
                    None => Err(Error::new(ruby.exception_type_error(), message())),
                }
            })
            .transpose()
    };
    let number = |name: &str| -> Result<Option<f32>, Error> {
        get(name)
            .map(|value| f64::try_convert(value).map(|n| n as f32))
            .transpose()
    };
    let text_of = |name: &str| -> Result<Option<String>, Error> {
        get(name).map(String::try_convert).transpose()
    };

    let mut request = SuggestRequest::new(field, text);
    if let Some(num_sug) = count("num_sug")? {
        request.num_sug = num_sug;
    }
    if let Some(name) = text_of("suggest_mode")? {
        request.suggest_mode = name.parse::<SuggestMode>().map_err(laurus_err)?;
    }
    if let Some(max_edits) = count("max_edits")? {
        request.max_edits = max_edits as u32;
    }
    if let Some(min_prefix) = count("min_prefix")? {
        request.min_prefix = min_prefix;
    }
    if let Some(max_inspections) = count("max_inspections")? {
        request.max_inspections = max_inspections;
    }
    if let Some(accuracy) = number("accuracy")? {
        request.accuracy = accuracy;
    }
    if let Some(threshold_frequency) = number("threshold_frequency")? {
        request.threshold_frequency = threshold_frequency;
    }
    if let Some(min_query_length) = count("min_query_length")? {
        request.min_query_length = min_query_length;
    }
    if let Some(max_query_length) = count("max_query_length")? {
        request.max_query_length = Some(max_query_length);
    }
    if let Some(max_query_frequency) = number("max_query_frequency")? {
        request.max_query_frequency = max_query_frequency;
    }
    if let Some(name) = text_of("comparator")? {
        request.comparator = name.parse::<SuggestWordComparator>().map_err(laurus_err)?;
    }
    Ok(request)
}

/// Raise `ArgumentError` naming each keyword of `keywords` that is not one
/// of [`KEYWORDS`], as Ruby does for a method that declares its keywords.
fn reject_unknown_keywords(ruby: &Ruby, keywords: RHash) -> Result<(), Error> {
    let known: Vec<Value> = KEYWORDS
        .iter()
        .map(|name| ruby.to_symbol(name).as_value())
        .collect();
    let mut unknown = Vec::new();
    keywords.foreach(|key: Value, _value: Value| {
        let mut is_known = false;
        for name in &known {
            if key.eql(*name)? {
                is_known = true;
                break;
            }
        }
        if !is_known {
            unknown.push(key.inspect());
        }
        Ok(ForEach::Continue)
    })?;
    if unknown.is_empty() {
        return Ok(());
    }
    let noun = if unknown.len() == 1 {
        "keyword"
    } else {
        "keywords"
    };
    Err(Error::new(
        ruby.exception_arg_error(),
        format!("unknown {noun}: {}", unknown.join(", ")),
    ))
}

/// The engine's response as `{"tokens" => [{"token", "start_offset",
/// "end_offset", "suggestions" => [{"word", "score", "freq"}]}]}`, with
/// String keys as `Index#stats` has, the shape of the HTTP gateway's
/// response. A token without suggestions has an empty Array.
pub fn suggest_response_to_hash(response: &SuggestResponse) -> Result<RHash, Error> {
    let ruby = Ruby::get().expect("called from Ruby thread");
    let tokens = ruby.ary_new();
    for token in &response.tokens {
        let suggestions = ruby.ary_new();
        for word in &token.words {
            let suggestion = ruby.hash_new();
            suggestion.aset(ruby.str_new("word"), word.string.as_str())?;
            suggestion.aset(ruby.str_new("score"), word.score)?;
            suggestion.aset(ruby.str_new("freq"), word.freq)?;
            suggestions.push(suggestion)?;
        }
        let entry = ruby.hash_new();
        entry.aset(ruby.str_new("token"), token.token.as_str())?;
        entry.aset(ruby.str_new("start_offset"), token.start_offset)?;
        entry.aset(ruby.str_new("end_offset"), token.end_offset)?;
        entry.aset(ruby.str_new("suggestions"), suggestions)?;
        tokens.push(entry)?;
    }
    let hash = ruby.hash_new();
    hash.aset(ruby.str_new("tokens"), tokens)?;
    Ok(hash)
}
