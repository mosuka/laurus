//! Phrase suggestions for `Index#suggest_phrase` (Issue #2004): the
//! engine's request from the method's keyword arguments, and its response
//! as a Hash of the shape the HTTP gateway's `POST /v1/suggest_phrase`
//! returns.
//!
//! The smoothing a request takes, and the `language_model` of a search's
//! `spell_correction:`, are read here too, as the gateway reads them: a
//! smoothing is a Hash with exactly one of the keys `stupid_backoff`,
//! `laplace` and `linear_interpolation`, as Symbols or Strings.

use laurus::spelling::Smoothing;
use laurus::{CollationLanguageModel, PhraseSuggestRequest, PhraseSuggestResponse};
use magnus::prelude::*;
use magnus::r_hash::ForEach;
use magnus::{Error, Integer, RHash, RString, Ruby, Symbol, TryConvert, Value};

use crate::suggest::{SETTINGS, checker_options, reject_unknown_keywords, set_checker_settings};

/// The keywords `Index#suggest_phrase` takes besides the spell checker's
/// [`SETTINGS`]: the settings of laurus's `PhraseSuggestRequest`, with the
/// highlight's two tags.
const PHRASE_SETTINGS: [&str; 11] = [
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
    "readings",
];

/// The keys of a smoothing Hash, exactly one of which is set: the HTTP
/// gateway's.
const SMOOTHING_KEYS: [&str; 3] = ["stupid_backoff", "laplace", "linear_interpolation"];

/// The lambdas of linear interpolation, all three required, as
/// Elasticsearch requires them.
const LAMBDAS: [&str; 3] = ["trigram_lambda", "bigram_lambda", "unigram_lambda"];

/// The keys of a `language_model` Hash: the HTTP gateway's, the names of
/// laurus's `CollationLanguageModel` fields.
const LANGUAGE_MODEL_KEYS: [&str; 7] = [
    "field",
    "smoothing",
    "real_word_error_likelihood",
    "max_errors",
    "gram_size",
    "separator",
    "confidence",
];

/// The value of `key` in `hash`, under the Symbol or else the String key,
/// as a search's `spell_correction:` is read; `None` when the key is left
/// out or `nil`.
fn get(ruby: &Ruby, hash: RHash, key: &str) -> Option<Value> {
    hash.get(ruby.to_symbol(key))
        .or_else(|| hash.get(ruby.str_new(key)))
        .filter(|value| !value.is_nil())
}

/// `value` as a Hash whose keys are among `keys`, as Symbols or Strings,
/// `path` naming it in the errors.
///
/// # Errors
///
/// Raises `TypeError` if `value` is not a Hash, and `ArgumentError` naming
/// each key that is not one of `keys`, as `spell_correction:` does.
fn hash_of(ruby: &Ruby, value: Value, path: &str, keys: &[&str]) -> Result<RHash, Error> {
    let hash = RHash::from_value(value).ok_or_else(|| {
        Error::new(
            ruby.exception_type_error(),
            format!("{path} must be a Hash, got {}", value.inspect()),
        )
    })?;
    let mut unknown = Vec::new();
    hash.foreach(|key: Value, _value: Value| {
        let name = if let Some(symbol) = Symbol::from_value(key) {
            Some(symbol.name()?.to_string())
        } else {
            RString::from_value(key)
                .map(|string| string.to_string())
                .transpose()?
        };
        if !name.is_some_and(|name| keys.contains(&name.as_str())) {
            unknown.push(key.inspect());
        }
        Ok(ForEach::Continue)
    })?;
    if unknown.is_empty() {
        return Ok(hash);
    }
    let noun = if unknown.len() == 1 { "key" } else { "keys" };
    Err(Error::new(
        ruby.exception_arg_error(),
        format!("{path}: unknown {noun}: {}", unknown.join(", ")),
    ))
}

/// Read a count named `label`, an Integer from 0 to `u32::MAX`, as the
/// spell checker's counts are read.
///
/// # Errors
///
/// Raises `ArgumentError` for an Integer out of range and `TypeError` for a
/// value of another class.
fn count(ruby: &Ruby, value: Value, label: &str) -> Result<usize, Error> {
    let message = || {
        format!(
            "{label} must be an Integer from 0 to {}, got {}",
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
}

/// Read a number named `label`, any Numeric.
///
/// # Errors
///
/// Raises `TypeError` for a value of another class.
fn number(ruby: &Ruby, value: Value, label: &str) -> Result<f64, Error> {
    f64::try_convert(value).map_err(|_| {
        Error::new(
            ruby.exception_type_error(),
            format!("{label} must be a Numeric, got {}", value.inspect()),
        )
    })
}

/// Read a switch named `label`, `true` or `false` (Issue #2019).
///
/// # Errors
///
/// Raises `TypeError` for a value of another class.
fn switch(ruby: &Ruby, value: Value, label: &str) -> Result<bool, Error> {
    if value.is_kind_of(ruby.class_true_class()) {
        Ok(true)
    } else if value.is_kind_of(ruby.class_false_class()) {
        Ok(false)
    } else {
        Err(Error::new(
            ruby.exception_type_error(),
            format!("{label} must be true or false, got {}", value.inspect()),
        ))
    }
}

/// Read a String named `label`.
///
/// # Errors
///
/// Raises `TypeError` for a value of another class.
fn string(ruby: &Ruby, value: Value, label: &str) -> Result<String, Error> {
    String::try_convert(value).map_err(|_| {
        Error::new(
            ruby.exception_type_error(),
            format!("{label} must be a String, got {}", value.inspect()),
        )
    })
}

/// The engine's request for `field`, `text` and the keyword Hash
/// `keywords`. A keyword left out, or `nil`, keeps [`PhraseSuggestRequest`]'s
/// default; the values are checked by the engine.
///
/// # Errors
///
/// Raises `ArgumentError` for a keyword the method does not take, worded as
/// Ruby words it (`unknown keyword: :sise`), for a count out of range, and
/// for a `pre_tag` without a `post_tag` or the reverse; `TypeError` for a
/// value of the wrong type; what [`checker_options`] raises for the spell
/// checker's settings; and what [`smoothing_from_rb`] raises for
/// `smoothing:`.
pub fn phrase_suggest_request(
    field: String,
    text: String,
    keywords: RHash,
) -> Result<PhraseSuggestRequest, Error> {
    let ruby = Ruby::get().expect("called from Ruby thread");
    let names: Vec<&str> = PHRASE_SETTINGS
        .iter()
        .chain(SETTINGS.iter())
        .copied()
        .collect();
    reject_unknown_keywords(&ruby, keywords, &names)?;
    let keyword = |name: &str| {
        keywords
            .get(ruby.to_symbol(name))
            .filter(|value| !value.is_nil())
    };
    let settings = checker_options(|name| keywords.get(ruby.to_symbol(name)), None)?;
    let mut request = PhraseSuggestRequest::new(field, text);
    if let Some(value) = keyword("size") {
        request.size = count(&ruby, value, "size")?;
    }
    if let Some(value) = keyword("gram_size") {
        request.gram_size = Some(count(&ruby, value, "gram_size")?);
    }
    if let Some(value) = keyword("real_word_error_likelihood") {
        request.real_word_error_likelihood =
            number(&ruby, value, "real_word_error_likelihood")? as f32;
    }
    if let Some(value) = keyword("confidence") {
        request.confidence = number(&ruby, value, "confidence")? as f32;
    }
    if let Some(value) = keyword("max_errors") {
        request.max_errors = number(&ruby, value, "max_errors")? as f32;
    }
    if let Some(value) = keyword("separator") {
        request.separator = string(&ruby, value, "separator")?;
    }
    if let Some(value) = keyword("token_limit") {
        request.token_limit = count(&ruby, value, "token_limit")?;
    }
    if let Some(value) = keyword("smoothing") {
        request.smoothing = smoothing_from_rb(value, "smoothing")?;
    }
    let pre_tag = keyword("pre_tag")
        .map(|value| string(&ruby, value, "pre_tag"))
        .transpose()?;
    let post_tag = keyword("post_tag")
        .map(|value| string(&ruby, value, "post_tag"))
        .transpose()?;
    request.highlight = match (pre_tag, post_tag) {
        (Some(pre_tag), Some(post_tag)) => Some((pre_tag, post_tag)),
        (None, None) => None,
        _ => {
            return Err(Error::new(
                ruby.exception_arg_error(),
                "pre_tag and post_tag must be set together",
            ));
        }
    };
    // Issue #2019.
    if let Some(value) = keyword("readings") {
        request.readings = switch(&ruby, value, "readings")?;
    }
    set_checker_settings!(settings, &mut request);
    Ok(request)
}

/// Read a smoothing as the HTTP gateway reads one: a Hash with exactly one
/// of the keys
///
/// ```ruby
/// { stupid_backoff: { discount: 0.4 } }
/// { laplace: { alpha: 0.5 } }
/// { linear_interpolation: { trigram_lambda: 0.6, bigram_lambda: 0.3, unigram_lambda: 0.1 } }
/// ```
///
/// as Symbols or Strings. A key set to `nil` is the same as one left out.
/// A `discount` or `alpha` left out or `nil` keeps its default (0.4, 0.5);
/// the three lambdas are required. The values are checked by the engine.
///
/// # Arguments
///
/// * `value` - The smoothing passed.
/// * `path` - How the errors name it: `smoothing`, or
///   `spell_correction[:language_model][:smoothing]`.
///
/// # Errors
///
/// Raises, naming the key, `TypeError` if `value` or the model's value is
/// not a Hash or a number is not a Numeric, and `ArgumentError` for a key
/// that is not one of the model's, for neither or more than one model set,
/// and for a lambda left out.
pub fn smoothing_from_rb(value: Value, path: &str) -> Result<Smoothing, Error> {
    let ruby = Ruby::get().expect("called from Ruby thread");
    let hash = hash_of(&ruby, value, path, &SMOOTHING_KEYS)?;
    let set: Vec<(&str, Value)> = SMOOTHING_KEYS
        .iter()
        .filter_map(|name| get(&ruby, hash, name).map(|model| (*name, model)))
        .collect();
    let [(name, model)] = set.as_slice() else {
        return Err(Error::new(
            ruby.exception_arg_error(),
            format!(
                "{path} must have exactly one of :stupid_backoff, :laplace and \
                 :linear_interpolation"
            ),
        ));
    };
    let model_path = format!("{path}[:{name}]");
    let number_at = |model: RHash, key: &str| -> Result<Option<f64>, Error> {
        get(&ruby, model, key)
            .map(|value| number(&ruby, value, &format!("{model_path}[:{key}]")))
            .transpose()
    };
    Ok(match *name {
        "stupid_backoff" => {
            let model = hash_of(&ruby, *model, &model_path, &["discount"])?;
            Smoothing::StupidBackoff {
                discount: number_at(model, "discount")?.unwrap_or(Smoothing::DEFAULT_DISCOUNT),
            }
        }
        "laplace" => {
            let model = hash_of(&ruby, *model, &model_path, &["alpha"])?;
            Smoothing::Laplace {
                alpha: number_at(model, "alpha")?.unwrap_or(Smoothing::DEFAULT_ALPHA),
            }
        }
        _ => {
            let model = hash_of(&ruby, *model, &model_path, &LAMBDAS)?;
            let lambda = |key: &str| -> Result<f64, Error> {
                number_at(model, key)?.ok_or_else(|| {
                    Error::new(
                        ruby.exception_arg_error(),
                        format!("{model_path}[:{key}] is required"),
                    )
                })
            };
            Smoothing::LinearInterpolation {
                trigram_lambda: lambda("trigram_lambda")?,
                bigram_lambda: lambda("bigram_lambda")?,
                unigram_lambda: lambda("unigram_lambda")?,
            }
        }
    })
}

/// Read a search's `spell_correction[:language_model]` (Issue #2004) as the
/// HTTP gateway reads its `"language_model"`: a Hash with `field` and any
/// of the keys `smoothing` (read by [`smoothing_from_rb`]),
/// `real_word_error_likelihood`, `max_errors`, `gram_size` and
/// `separator`, as Symbols or Strings, each left out or `nil` keeping the
/// [`CollationLanguageModel`] default. The values are checked by the
/// engine.
///
/// # Arguments
///
/// * `value` - The `language_model` passed.
/// * `path` - How the errors name it: `spell_correction[:language_model]`.
///
/// # Errors
///
/// Raises, naming the key, `TypeError` if `value` is not a Hash or a value
/// is of the wrong class, and `ArgumentError` for a key it does not take,
/// a `field` left out or a `gram_size` out of range; and what
/// [`smoothing_from_rb`] raises.
pub fn language_model_from_rb(value: Value, path: &str) -> Result<CollationLanguageModel, Error> {
    let ruby = Ruby::get().expect("called from Ruby thread");
    let hash = hash_of(&ruby, value, path, &LANGUAGE_MODEL_KEYS)?;
    let label = |key: &str| format!("{path}[:{key}]");
    let field = get(&ruby, hash, "field").ok_or_else(|| {
        Error::new(
            ruby.exception_arg_error(),
            format!("{} is required", label("field")),
        )
    })?;
    let mut model = CollationLanguageModel::new(string(&ruby, field, &label("field"))?);
    if let Some(smoothing) = get(&ruby, hash, "smoothing") {
        model.smoothing = smoothing_from_rb(smoothing, &label("smoothing"))?;
    }
    if let Some(value) = get(&ruby, hash, "real_word_error_likelihood") {
        model.real_word_error_likelihood =
            number(&ruby, value, &label("real_word_error_likelihood"))? as f32;
    }
    if let Some(value) = get(&ruby, hash, "max_errors") {
        model.max_errors = Some(number(&ruby, value, &label("max_errors"))? as f32);
    }
    if let Some(value) = get(&ruby, hash, "gram_size") {
        model.gram_size = Some(count(&ruby, value, &label("gram_size"))?);
    }
    if let Some(value) = get(&ruby, hash, "separator") {
        model.separator = string(&ruby, value, &label("separator"))?;
    }
    // Issue #2019.
    if let Some(value) = get(&ruby, hash, "confidence") {
        model.confidence = Some(number(&ruby, value, &label("confidence"))? as f32);
    }
    Ok(model)
}

/// The engine's response as `{"suggestions" => [{"text", "score",
/// "highlighted"}]}`, best first, with String keys as `Index#suggest`'s
/// response has: the shape of the HTTP gateway's response, with
/// `"highlighted"` `nil` when the request asked for no highlight.
pub fn phrase_suggest_response_to_hash(response: &PhraseSuggestResponse) -> Result<RHash, Error> {
    let ruby = Ruby::get().expect("called from Ruby thread");
    let suggestions = ruby.ary_new_capa(response.suggestions.len());
    for suggestion in &response.suggestions {
        let entry = ruby.hash_new();
        entry.aset(ruby.str_new("text"), suggestion.text.as_str())?;
        entry.aset(ruby.str_new("score"), suggestion.score)?;
        entry.aset(
            ruby.str_new("highlighted"),
            suggestion.highlighted.as_deref(),
        )?;
        suggestions.push(entry)?;
    }
    let hash = ruby.hash_new();
    hash.aset(ruby.str_new("suggestions"), suggestions)?;
    Ok(hash)
}
