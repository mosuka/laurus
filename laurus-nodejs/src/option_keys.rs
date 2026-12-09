//! Options objects that refuse a key they do not take (Issue #1969).
//!
//! napi-rs reads a `#[napi(object)]` struct by asking the JS object for
//! each declared key, so any other key, such as a misspelled `tagg` for
//! `tag`, was dropped without an error. [`Checked`] reads the object as the
//! struct always has, so that its values are checked as before
//! (`unsigned_param`'s messages for `NaN` and `1.5` included), and also
//! notes the first key the struct does not declare. The method refuses that
//! key when it takes the object out with [`Checked::get`] or
//! [`Checked::into_checked`], the only ways to reach it, so that the error
//! starts with the method's name as its other errors do.
//!
//! `suggest`'s options are read through JSON instead. These are not, since
//! JSON cannot hold `NaN`: napi-rs refuses it on the way there, with a
//! message that names neither the method nor the option.

use napi::bindgen_prelude::*;

/// The keys an options object takes, so that [`Checked`] can refuse any
/// other.
pub trait OptionKeys {
    /// The name the error gives the object, as the JS caller writes it
    /// (`highlight`), or `None` for the options of the method itself.
    const NAME: Option<&'static str>;
    /// The keys the object takes, in camelCase as JS writes them: the
    /// struct's fields.
    const KEYS: &'static [&'static str];
}

/// An options object `T`, with the first key of the JS object that `T`
/// does not take.
///
/// A key `T` does not take is not refused when it is set to `undefined` or
/// `null`, as the HTTP gateway leaves such a key out (Issue #1706). A key
/// `T` takes is read by napi-rs as before.
pub struct Checked<T> {
    value: T,
    unknown: Option<String>,
}

impl<T: OptionKeys> Checked<T> {
    /// The options object, unless it has a key it does not take.
    ///
    /// # Arguments
    ///
    /// * `context` - The method the object was passed to, such as
    ///   `Index.search`, which starts the error.
    ///
    /// # Errors
    ///
    /// Returns an `InvalidArg` error such as ``Index.search: unknown field
    /// `tagg` in highlight, expected one of `fields`, ...`` for the first
    /// key the object does not take.
    pub fn get(&self, context: &str) -> Result<&T> {
        match &self.unknown {
            Some(key) => Err(unknown_key::<T>(context, key)),
            None => Ok(&self.value),
        }
    }

    /// [`Checked::get`], taking the options object.
    ///
    /// # Errors
    ///
    /// Returns the error of [`Checked::get`].
    pub fn into_checked(self, context: &str) -> Result<T> {
        match self.unknown {
            Some(key) => Err(unknown_key::<T>(context, &key)),
            None => Ok(self.value),
        }
    }
}

/// The error for `key`, which `T` does not take, in the words serde's
/// `deny_unknown_fields` uses, as `suggest`'s options word it: the keys
/// `T` takes follow ``expected `a` `` for one, ``expected `a` or `b` ``
/// for two, and ``expected one of `a`, `b`, ...`` for more.
fn unknown_key<T: OptionKeys>(context: &str, key: &str) -> Error {
    let place = T::NAME
        .map(|name| format!(" in {name}"))
        .unwrap_or_default();
    let expected = match T::KEYS {
        [] => "there are no fields".to_string(),
        [one] => format!("expected `{one}`"),
        [first, second] => format!("expected `{first}` or `{second}`"),
        keys => {
            let keys: Vec<String> = keys.iter().map(|k| format!("`{k}`")).collect();
            format!("expected one of {}", keys.join(", "))
        }
    };
    Error::new(
        Status::InvalidArg,
        format!("{context}: unknown field `{key}`{place}, {expected}"),
    )
}

/// The own enumerable string keys of the JS value `object`, those
/// `Object.keys` gives. A primitive is read as its wrapper object: a string
/// has a key per character, and a number or a boolean has none.
///
/// # Safety
///
/// `env` and `object` must be valid for the current call, as in
/// [`FromNapiValue::from_napi_value`].
unsafe fn own_keys(env: sys::napi_env, object: sys::napi_value) -> Result<Vec<String>> {
    let mut names = std::ptr::null_mut();
    check_status!(
        unsafe {
            sys::napi_get_all_property_names(
                env,
                object,
                sys::KeyCollectionMode::own_only,
                sys::KeyFilter::enumerable | sys::KeyFilter::skip_symbols,
                sys::KeyConversion::numbers_to_strings,
                &mut names,
            )
        },
        "Failed to get the keys of an options object"
    )?;
    let names = unsafe { Array::from_napi_value(env, names)? };
    (0..names.len())
        .map(|i| names.get_element::<String>(i))
        .collect()
}

/// The first key of the JS value `object` that `T` does not take, skipping
/// one set to `undefined` or `null`. Only the object's own keys are
/// checked, as JSON, the HTTP gateway and the WASM binding read them, so
/// that a key added to `Object.prototype` is not refused everywhere.
///
/// # Safety
///
/// As for [`own_keys`].
unsafe fn first_unknown_key<T: OptionKeys>(
    env: sys::napi_env,
    object: sys::napi_value,
) -> Result<Option<String>> {
    let keys = unsafe { own_keys(env, object)? };
    let object = unsafe { Object::from_napi_value(env, object)? };
    for key in keys {
        if T::KEYS.contains(&key.as_str()) {
            continue;
        }
        // `get` gives `None` for `undefined`.
        let Some(value) = object.get::<Unknown>(&key)? else {
            continue;
        };
        if value.get_type()? != ValueType::Null {
            return Ok(Some(key));
        }
    }
    Ok(None)
}

impl<T: OptionKeys + FromNapiValue> FromNapiValue for Checked<T> {
    unsafe fn from_napi_value(env: sys::napi_env, napi_val: sys::napi_value) -> Result<Self> {
        let value = unsafe { T::from_napi_value(env, napi_val)? };
        let unknown = unsafe { first_unknown_key::<T>(env, napi_val)? };
        Ok(Checked { value, unknown })
    }
}

impl<T: ToNapiValue> ToNapiValue for Checked<T> {
    unsafe fn to_napi_value(env: sys::napi_env, val: Self) -> Result<sys::napi_value> {
        unsafe { T::to_napi_value(env, val.value) }
    }
}

impl<T: TypeName> TypeName for Checked<T> {
    fn type_name() -> &'static str {
        T::type_name()
    }

    fn value_type() -> ValueType {
        T::value_type()
    }
}

impl<T: ValidateNapiValue> ValidateNapiValue for Checked<T> {
    unsafe fn validate(env: sys::napi_env, napi_val: sys::napi_value) -> Result<sys::napi_value> {
        unsafe { T::validate(env, napi_val) }
    }
}
