//! The search options objects, read as the HTTP gateway and the WASM
//! binding read them (Issues #1969, #1971).
//!
//! napi-rs reads a `#[napi(object)]` struct by asking the JS object for
//! each declared key. Any other key, such as a misspelled `tagg` for
//! `tag`, was dropped without an error; a declared key set to `null` was
//! refused as a value of the wrong type (all but `trackTotalHits`, which
//! takes any JSON value), where the gateway and WASM take it as omitted;
//! and a value that is not an object was read as one, so that
//! a number passed as `SearchRequest`'s options was taken as empty options.
//! [`Checked`] reads the object as the struct always has, so that its
//! values are checked as before (`unsigned_param`'s messages for `NaN` and
//! `1.5` included), from a copy without the keys set to `null`, and notes a
//! value that is not an object or the first key the struct does not
//! declare. Only the object's own enumerable keys are read, as JSON reads
//! them (Issue #2014): a key it only inherits is neither read nor
//! refused. The method refuses
//! those when it takes the object out with [`Checked::get`] or
//! [`Checked::into_checked`], the only ways to reach it, so that the error
//! starts with the method's name as its other errors do.
//!
//! `suggest`'s options are read through JSON instead ([`crate::json::Json`],
//! which reads the same keys). These are not, since JSON cannot hold `NaN`:
//! napi-rs refuses it on the way there, with a message that names neither
//! the method nor the option.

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

/// An options object `T`, as read from a JS value.
///
/// A key set to `undefined` or `null` is the same as one left out, as for
/// the HTTP gateway (Issue #1706): a key `T` takes is not passed to `T`,
/// and a key `T` does not take is not refused. So is a key the object only
/// inherits, which JSON does not hold (Issue #2014).
pub struct Checked<T> {
    read: Read<T>,
}

/// What [`Checked`] read.
enum Read<T> {
    /// The options object.
    Taken(T),
    /// The first key the object has that `T` does not take.
    UnknownKey(String),
    /// A value that is not an object, as the error names it (`a number`).
    NotAnObject(&'static str),
}

impl<T: OptionKeys> Checked<T> {
    /// The options object, unless the value was not an object or has a key
    /// it does not take.
    ///
    /// # Arguments
    ///
    /// * `context` - The method the object was passed to, such as
    ///   `Index.search`, which starts the error.
    ///
    /// # Errors
    ///
    /// Returns an `ObjectExpected` error such as ``Index.search: highlight
    /// must be an object, got a string`` for a value that is not an object
    /// (Issue #1971), and an `InvalidArg` error such as ``Index.search:
    /// unknown field `tagg` in highlight, expected one of `fields`, ...``
    /// for the first key the object does not take (Issue #1969).
    pub fn get(&self, context: &str) -> Result<&T> {
        match &self.read {
            Read::Taken(value) => Ok(value),
            Read::UnknownKey(key) => Err(unknown_key::<T>(context, key)),
            Read::NotAnObject(kind) => Err(not_an_object::<T>(context, kind)),
        }
    }

    /// [`Checked::get`], taking the options object.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Checked::get`].
    pub fn into_checked(self, context: &str) -> Result<T> {
        match self.read {
            Read::Taken(value) => Ok(value),
            Read::UnknownKey(key) => Err(unknown_key::<T>(context, &key)),
            Read::NotAnObject(kind) => Err(not_an_object::<T>(context, kind)),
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

/// The error for a value of `kind` (`a number`) passed where `T` is.
fn not_an_object<T: OptionKeys>(context: &str, kind: &str) -> Error {
    let name = T::NAME.unwrap_or("options");
    Error::new(
        Status::ObjectExpected,
        format!("{context}: {name} must be an object, got {kind}"),
    )
}

/// What `value` is, as the error for a value that is not an object names
/// it (`a number`), or `None` for an object. An array is not taken as an
/// object, nor is a function.
fn kind_unless_object(value: &Unknown) -> Result<Option<&'static str>> {
    Ok(match value.get_type()? {
        ValueType::Object if value.is_array()? => Some("an array"),
        ValueType::Object => None,
        ValueType::Undefined => Some("undefined"),
        ValueType::Null => Some("null"),
        ValueType::Boolean => Some("a boolean"),
        ValueType::Number => Some("a number"),
        ValueType::String => Some("a string"),
        ValueType::Symbol => Some("a symbol"),
        ValueType::Function => Some("a function"),
        ValueType::BigInt => Some("a bigint"),
        _ => Some("a value of another type"),
    })
}

/// A new object with an own data property for each key `T` declares: the
/// key's value in `object`, or `undefined` for a key `object` leaves out or
/// sets to `null`. Only the object's own enumerable keys, `own`, are read,
/// as JSON reads them (Issue #2014): a key the object only inherits, such
/// as a getter of its class, is left out. Each getter is read once. The
/// copy's keys are defined, not assigned, so that a setter or a read-only
/// key on `Object.prototype` does not get in the way, and `T` reads each
/// of them from the copy itself, never from its prototype.
///
/// # Safety
///
/// `env` and `object` must be valid for the current call, as in
/// [`FromNapiValue::from_napi_value`], and `own` the keys [`own_keys`]
/// listed of `object`.
unsafe fn declared_values<T: OptionKeys>(
    env: sys::napi_env,
    object: sys::napi_value,
    own: &[OwnKey],
) -> Result<sys::napi_value> {
    let mut undefined = std::ptr::null_mut();
    check_status!(
        unsafe { sys::napi_get_undefined(env, &mut undefined) },
        "Failed to get undefined"
    )?;
    let names = T::KEYS
        .iter()
        .map(|key| std::ffi::CString::new(*key))
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
    let mut descriptors = Vec::with_capacity(names.len());
    for (key, name) in T::KEYS.iter().zip(&names) {
        let value = match own.iter().find(|own_key| own_key.name == *key) {
            Some(own_key) => {
                let value = unsafe { own_key.value_in(env, object)? };
                match unsafe { type_of(env, value)? } {
                    ValueType::Undefined | ValueType::Null => undefined,
                    _ => value,
                }
            }
            None => undefined,
        };
        descriptors.push(sys::napi_property_descriptor {
            utf8name: name.as_ptr(),
            name: std::ptr::null_mut(),
            method: None,
            getter: None,
            setter: None,
            value,
            attributes: sys::PropertyAttributes::default,
            data: std::ptr::null_mut(),
        });
    }
    let mut copy = std::ptr::null_mut();
    check_status!(
        unsafe { sys::napi_create_object(env, &mut copy) },
        "Failed to create the copy of an options object"
    )?;
    check_status!(
        unsafe { sys::napi_define_properties(env, copy, descriptors.len(), descriptors.as_ptr()) },
        "Failed to copy the keys of an options object"
    )?;
    Ok(copy)
}

/// An own key of a JS object: its name, and the key itself, which its
/// value is read with.
pub(crate) struct OwnKey {
    /// The key as a Rust string. A lone UTF-16 surrogate in the key is
    /// U+FFFD here.
    pub(crate) name: String,
    /// The JS string of the key.
    key: sys::napi_value,
}

impl OwnKey {
    /// The key's value in the JS object `object`, read with the key
    /// itself, not with [`OwnKey::name`], so that a key holding a lone
    /// UTF-16 surrogate is found, as napi-rs finds it.
    ///
    /// # Safety
    ///
    /// `env` and `object` must be valid for the current call, and `object`
    /// the object [`own_keys`] listed the key of.
    pub(crate) unsafe fn value_in(
        &self,
        env: sys::napi_env,
        object: sys::napi_value,
    ) -> Result<sys::napi_value> {
        let mut value = std::ptr::null_mut();
        check_status!(
            unsafe { sys::napi_get_property(env, object, self.key, &mut value) },
            "Failed to get the value of the key `{}`",
            self.name,
        )?;
        Ok(value)
    }
}

/// The type of the JS value `value`.
///
/// # Safety
///
/// `env` and `value` must be valid for the current call.
pub(crate) unsafe fn type_of(env: sys::napi_env, value: sys::napi_value) -> Result<ValueType> {
    unsafe { Unknown::from_napi_value(env, value)? }.get_type()
}

/// The own enumerable string keys of the JS object `object`, those
/// `Object.keys` gives and `JSON.stringify` writes.
///
/// # Safety
///
/// `env` and `object` must be valid for the current call, as in
/// [`FromNapiValue::from_napi_value`].
pub(crate) unsafe fn own_keys(env: sys::napi_env, object: sys::napi_value) -> Result<Vec<OwnKey>> {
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
    let mut length = 0;
    check_status!(
        unsafe { sys::napi_get_array_length(env, names, &mut length) },
        "Failed to count the keys of an options object"
    )?;
    (0..length)
        .map(|i| {
            let mut key = std::ptr::null_mut();
            check_status!(
                unsafe { sys::napi_get_element(env, names, i, &mut key) },
                "Failed to get the key at index {}",
                i,
            )?;
            let name = unsafe { String::from_napi_value(env, key)? };
            Ok(OwnKey { name, key })
        })
        .collect()
}

/// The first of `own`, the own keys of the JS object `object`, that `T`
/// does not take, skipping one set to `undefined` or `null`. Only the
/// object's own keys are checked, as JSON, the HTTP gateway and the WASM
/// binding read them, so that a key added to `Object.prototype` is not
/// refused everywhere.
///
/// # Safety
///
/// As for [`OwnKey::value_in`].
unsafe fn first_unknown_key<T: OptionKeys>(
    env: sys::napi_env,
    object: sys::napi_value,
    own: Vec<OwnKey>,
) -> Result<Option<String>> {
    for key in own {
        if T::KEYS.contains(&key.name.as_str()) {
            continue;
        }
        let value = unsafe { key.value_in(env, object)? };
        match unsafe { type_of(env, value)? } {
            ValueType::Undefined | ValueType::Null => continue,
            _ => return Ok(Some(key.name)),
        }
    }
    Ok(None)
}

impl<T: OptionKeys + FromNapiValue> FromNapiValue for Checked<T> {
    unsafe fn from_napi_value(env: sys::napi_env, napi_val: sys::napi_value) -> Result<Self> {
        let value = unsafe { Unknown::from_napi_value(env, napi_val)? };
        if let Some(kind) = kind_unless_object(&value)? {
            return Ok(Checked {
                read: Read::NotAnObject(kind),
            });
        }
        let own = unsafe { own_keys(env, napi_val)? };
        let value = unsafe { T::from_napi_value(env, declared_values::<T>(env, napi_val, &own)?)? };
        let read = match unsafe { first_unknown_key::<T>(env, napi_val, own)? } {
            Some(key) => Read::UnknownKey(key),
            None => Read::Taken(value),
        };
        Ok(Checked { read })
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
