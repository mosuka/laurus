//! Spelling suggestions for `Index#suggest` (Issue #1945): the engine's
//! request from the method's keyword arguments, and its response as a Hash
//! of the shape the HTTP gateway's `POST /v1/suggest` returns.
//!
//! A search's `spell_correction:` (Issue #1960) takes the same settings and
//! writes its words as this response writes its tokens, through
//! [`checker_options`], `set_checker_settings!` and [`token_to_hash`];
//! `Index#suggest_phrase` (Issue #2004) takes them too.

use laurus::{
    StringDistance, SuggestMode, SuggestRequest, SuggestResponse, SuggestWordComparator,
    TermSuggestions,
};
use magnus::prelude::*;
use magnus::r_hash::ForEach;
use magnus::{Error, Integer, RHash, Ruby, TryConvert, Value};

use crate::errors::laurus_err;

/// The settings of laurus's spell checker, the keywords `Index#suggest`
/// takes besides its two positional arguments and keys of a search's
/// `spell_correction:` Hash. There are more of them than magnus's
/// `get_kwargs` takes as optional keywords, so they are read from the
/// keyword Hash here.
pub const SETTINGS: [&str; 12] = [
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

/// The spell checker's settings of a request, read and named: those of
/// `Index#suggest` and of a search's `spell_correction:`, which take them
/// under the same names (Issue #1960). Each is `None` when left out, which
/// keeps the default of the request it is set on.
#[derive(Default)]
pub struct CheckerOptions {
    pub num_sug: Option<usize>,
    pub suggest_mode: Option<SuggestMode>,
    pub max_edits: Option<u32>,
    pub min_prefix: Option<usize>,
    pub max_inspections: Option<usize>,
    pub accuracy: Option<f32>,
    pub threshold_frequency: Option<f32>,
    pub min_query_length: Option<usize>,
    pub max_query_length: Option<usize>,
    pub max_query_frequency: Option<f32>,
    pub comparator: Option<SuggestWordComparator>,
    pub string_distance: Option<StringDistance>,
}

/// Set each setting a [`CheckerOptions`] holds on a [`SuggestRequest`], a
/// [`laurus::PhraseSuggestRequest`] (Issue #2004) or a
/// [`laurus::SpellCorrection`], which have the spell checker's settings
/// under the same names and types, so that one list serves them all.
macro_rules! set_checker_settings {
    ($options:expr, $target:expr) => {{
        let options: $crate::suggest::CheckerOptions = $options;
        let target = $target;
        if let Some(num_sug) = options.num_sug {
            target.num_sug = num_sug;
        }
        if let Some(suggest_mode) = options.suggest_mode {
            target.suggest_mode = suggest_mode;
        }
        if let Some(max_edits) = options.max_edits {
            target.max_edits = max_edits;
        }
        if let Some(min_prefix) = options.min_prefix {
            target.min_prefix = min_prefix;
        }
        if let Some(max_inspections) = options.max_inspections {
            target.max_inspections = max_inspections;
        }
        if let Some(accuracy) = options.accuracy {
            target.accuracy = accuracy;
        }
        if let Some(threshold_frequency) = options.threshold_frequency {
            target.threshold_frequency = threshold_frequency;
        }
        if let Some(min_query_length) = options.min_query_length {
            target.min_query_length = min_query_length;
        }
        if let Some(max_query_length) = options.max_query_length {
            target.max_query_length = Some(max_query_length);
        }
        if let Some(max_query_frequency) = options.max_query_frequency {
            target.max_query_frequency = max_query_frequency;
        }
        if let Some(comparator) = options.comparator {
            target.comparator = comparator;
        }
        if let Some(string_distance) = options.string_distance {
            target.string_distance = string_distance;
        }
    }};
}
pub(crate) use set_checker_settings;

/// How a setting is named in an error: by its name for `Index#suggest`'s
/// keywords, and as `<context>[:<name>]` for the keys of a Hash such as a
/// search's `spell_correction:`.
fn label(context: Option<&str>, name: &str) -> String {
    match context {
        Some(context) => format!("{context}[:{name}]"),
        None => name.to_string(),
    }
}

/// Read the spell checker's settings, each from the value `get` gives for
/// its name (`None` when it is left out; `nil` is the same, Issue #1616).
///
/// # Arguments
///
/// * `get` - The value of a setting, by its name.
/// * `context` - `None` for `Index#suggest`'s keywords, whose errors are
///   worded as before; the Hash's name, such as `spell_correction`, for
///   one whose errors name each key as `spell_correction[:num_sug]`.
///
/// # Errors
///
/// Raises `ArgumentError` for a count that is not from 0 to `u32::MAX` (as
/// the server reads the counts) and for a `suggest_mode`, `comparator` or
/// `string_distance` that is not one of the names laurus reads; `TypeError` for a value of
/// the wrong type, a count that is not an Integer included.
pub fn checker_options(
    get: impl Fn(&str) -> Option<Value>,
    context: Option<&str>,
) -> Result<CheckerOptions, Error> {
    let ruby = Ruby::get().expect("called from Ruby thread");
    let get = |name: &str| get(name).filter(|value| !value.is_nil());
    // An Integer only, as `track_total_hits:` is read: `u32::try_convert`
    // would truncate a Float (`num_sug: 2.9` read as 2).
    let count = |name: &str| -> Result<Option<usize>, Error> {
        get(name)
            .map(|value| {
                let message = || {
                    format!(
                        "{} must be an Integer from 0 to {}, got {}",
                        label(context, name),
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
            .map(|value| {
                f64::try_convert(value).map(|n| n as f32).map_err(|error| {
                    if context.is_none() {
                        return error;
                    }
                    Error::new(
                        ruby.exception_type_error(),
                        format!(
                            "{} must be a Numeric, got {}",
                            label(context, name),
                            value.inspect()
                        ),
                    )
                })
            })
            .transpose()
    };
    // A name, read by `parse`, the name of the setting starting the error
    // of a Hash's key.
    fn named<T>(
        ruby: &Ruby,
        value: Option<Value>,
        context: Option<&str>,
        name: &str,
        parse: fn(&str) -> laurus::Result<T>,
    ) -> Result<Option<T>, Error> {
        let Some(value) = value else {
            return Ok(None);
        };
        let text = String::try_convert(value).map_err(|error| {
            if context.is_none() {
                return error;
            }
            Error::new(
                ruby.exception_type_error(),
                format!(
                    "{} must be a String, got {}",
                    label(context, name),
                    value.inspect()
                ),
            )
        })?;
        parse(&text).map(Some).map_err(|error| match context {
            None => laurus_err(error),
            Some(_) => Error::new(
                ruby.exception_arg_error(),
                format!("{}: {error}", label(context, name)),
            ),
        })
    }
    Ok(CheckerOptions {
        num_sug: count("num_sug")?,
        suggest_mode: named(
            &ruby,
            get("suggest_mode"),
            context,
            "suggest_mode",
            |name| name.parse::<SuggestMode>(),
        )?,
        max_edits: count("max_edits")?.map(|n| n as u32),
        min_prefix: count("min_prefix")?,
        max_inspections: count("max_inspections")?,
        accuracy: number("accuracy")?,
        threshold_frequency: number("threshold_frequency")?,
        min_query_length: count("min_query_length")?,
        max_query_length: count("max_query_length")?,
        max_query_frequency: number("max_query_frequency")?,
        comparator: named(&ruby, get("comparator"), context, "comparator", |name| {
            name.parse::<SuggestWordComparator>()
        })?,
        string_distance: named(
            &ruby,
            get("string_distance"),
            context,
            "string_distance",
            |name| name.parse::<StringDistance>(),
        )?,
    })
}

/// The engine's request for `field`, `text` and the keyword Hash `keywords`.
/// A keyword left out, or `nil`, keeps [`SuggestRequest`]'s default
/// (Issue #1616); the values are checked by the engine.
///
/// # Errors
///
/// Raises `ArgumentError` for a keyword the method does not take, worded as
/// Ruby words it (`unknown keyword: :size`), and what [`checker_options`]
/// raises for a value.
pub fn suggest_request(
    field: String,
    text: String,
    keywords: RHash,
) -> Result<SuggestRequest, Error> {
    let ruby = Ruby::get().expect("called from Ruby thread");
    reject_unknown_keywords(&ruby, keywords, &SETTINGS)?;
    let settings = checker_options(|name| keywords.get(ruby.to_symbol(name)), None)?;
    let mut request = SuggestRequest::new(field, text);
    set_checker_settings!(settings, &mut request);
    Ok(request)
}

/// Raise `ArgumentError` naming each keyword of `keywords` that is not one
/// of `names` (such as [`SETTINGS`]), as Ruby does for a method that
/// declares its keywords.
pub(crate) fn reject_unknown_keywords(
    ruby: &Ruby,
    keywords: RHash,
    names: &[&str],
) -> Result<(), Error> {
    let known: Vec<Value> = names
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

/// A token and its suggestions as `{"field", "token", "start_offset",
/// "end_offset", "suggestions" => [{"word", "score", "freq"}]}`, with
/// String keys as `Index#stats` has, the shape of a token of the HTTP
/// gateway's suggest response. A token without suggestions has an empty
/// Array.
pub fn token_to_hash(token: &TermSuggestions) -> Result<RHash, Error> {
    let ruby = Ruby::get().expect("called from Ruby thread");
    let suggestions = ruby.ary_new();
    for word in &token.words {
        let suggestion = ruby.hash_new();
        suggestion.aset(ruby.str_new("word"), word.string.as_str())?;
        suggestion.aset(ruby.str_new("score"), word.score)?;
        suggestion.aset(ruby.str_new("freq"), word.freq)?;
        suggestions.push(suggestion)?;
    }
    let entry = ruby.hash_new();
    entry.aset(ruby.str_new("field"), token.field.as_str())?;
    entry.aset(ruby.str_new("token"), token.token.as_str())?;
    entry.aset(ruby.str_new("start_offset"), token.start_offset)?;
    entry.aset(ruby.str_new("end_offset"), token.end_offset)?;
    entry.aset(ruby.str_new("suggestions"), suggestions)?;
    Ok(entry)
}

/// The engine's response as `{"tokens" => [...]}`, each token as
/// [`token_to_hash`] writes it: the shape of the HTTP gateway's response.
pub fn suggest_response_to_hash(response: &SuggestResponse) -> Result<RHash, Error> {
    let ruby = Ruby::get().expect("called from Ruby thread");
    let tokens = ruby.ary_new();
    for token in &response.tokens {
        tokens.push(token_to_hash(token)?)?;
    }
    let hash = ruby.hash_new();
    hash.aset(ruby.str_new("tokens"), tokens)?;
    Ok(hash)
}
