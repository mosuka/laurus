//! JS values read as JSON (Issue #2014): an object is read with its own
//! enumerable keys only, the keys `JSON.stringify` writes, the HTTP gateway
//! receives and the WASM binding reads (`Object.entries`). The values are
//! converted as napi-rs converts them: a `Date` is an object without keys,
//! `toJSON` is not called, and `NaN` and `undefined` in an array are
//! refused, where `JSON.stringify` would write a string or `null`.
//!
//! napi-rs converts a JS value to a `serde_json::Value` by listing an
//! object's keys with `napi_get_property_names`, which also gives the
//! enumerable keys of its prototype chain. An options object read so, then
//! checked with serde's `deny_unknown_fields`, refused a key it only
//! inherited, and every call refused `{}` once a library added an
//! enumerable key to `Object.prototype`; a document kept a key it only
//! inherited as a field. [`Json`] reads the value as napi-rs does, but for
//! the keys of an object, at every depth.

use napi::bindgen_prelude::*;
use serde_json::{Map, Value};

use crate::option_keys::{own_keys, type_of};

/// How deeply objects and arrays may nest, as for napi-rs's conversion,
/// so that a cyclic value fails with an error instead of overflowing the
/// stack.
const MAX_DEPTH: u32 = 128;

/// How many values one conversion may produce, as for napi-rs's
/// conversion, so that an object shared at many places (`{a: o, b: o}`
/// nested deep) cannot make it run for ever.
const MAX_VALUES: usize = 1_000_000;

/// A JS value read as JSON, its objects with their own enumerable string
/// keys only.
///
/// A key set to `undefined` is left out, and anything that is not an
/// object or an array (a number, `NaN`, a `BigInt`, a function, ...) is
/// read by napi-rs's conversion, with its errors, as before. A key's value
/// is read with the key itself, so that a key holding a lone UTF-16
/// surrogate (U+FFFD in its name) is kept, as napi-rs keeps it.
pub struct Json(pub Value);

impl Json {
    /// The JSON value.
    pub fn into_inner(self) -> Value {
        self.0
    }
}

/// Count one more value against `remaining`.
fn count_value(remaining: &mut usize) -> Result<()> {
    if *remaining == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            "Exceeded maximum JSON value count",
        ));
    }
    *remaining -= 1;
    Ok(())
}

/// Read `value` as JSON, `depth` more levels of nesting allowed.
///
/// # Safety
///
/// `env` and `value` must be valid for the current call, as in
/// [`FromNapiValue::from_napi_value`].
unsafe fn read(
    env: sys::napi_env,
    value: sys::napi_value,
    depth: u32,
    remaining: &mut usize,
) -> Result<Value> {
    count_value(remaining)?;
    let unknown = unsafe { Unknown::from_napi_value(env, value)? };
    if unknown.get_type()? != ValueType::Object {
        return unsafe { Value::from_napi_value(env, value) };
    }
    if depth == 0 {
        return Err(Error::new(
            Status::InvalidArg,
            "Exceeded maximum JSON nesting depth",
        ));
    }
    if unknown.is_array()? {
        let array = unsafe { Array::from_napi_value(env, value)? };
        let mut elements = Vec::with_capacity(array.len() as usize);
        for i in 0..array.len() {
            let mut element = std::ptr::null_mut();
            check_status!(
                unsafe { sys::napi_get_element(env, value, i, &mut element) },
                "Failed to get element with index `{}`",
                i,
            )?;
            elements.push(unsafe { read(env, element, depth - 1, remaining)? });
        }
        return Ok(Value::Array(elements));
    }
    let mut entries = Map::new();
    for key in unsafe { own_keys(env, value)? } {
        let entry = unsafe { key.value_in(env, value)? };
        if unsafe { type_of(env, entry)? } == ValueType::Undefined {
            continue;
        }
        let entry = unsafe { read(env, entry, depth - 1, remaining)? };
        entries.insert(key.name, entry);
    }
    Ok(Value::Object(entries))
}

impl FromNapiValue for Json {
    unsafe fn from_napi_value(env: sys::napi_env, napi_val: sys::napi_value) -> Result<Self> {
        let mut remaining = MAX_VALUES;
        Ok(Json(unsafe {
            read(env, napi_val, MAX_DEPTH, &mut remaining)?
        }))
    }
}

impl TypeName for Json {
    fn type_name() -> &'static str {
        "any"
    }

    fn value_type() -> ValueType {
        ValueType::Unknown
    }
}
