//! Type coercion for existing schema fields.
//!
//! When a document is ingested, each provided value is checked against the
//! declared [`FieldOption`] of its field. If the value does not already match
//! the field's type, this module decides whether it can be coerced (converted
//! without rejecting the document) and, if so, returns the coerced value.
//!
//! The coercion rules honour the user-facing **Dynamic Schema** semantics
//! documented in [`docs/src/concepts/schema_and_fields.md`]. In particular:
//!
//! - Integer fields **truncate** incoming float values (`3.14` → `3`). This
//!   is a **silent information loss**, preferred over rejecting the document.
//! - Numeric and boolean values are parsed from their canonical string
//!   representations when they are unambiguous (`"42"`, `"true"`).
//! - Text fields accept any scalar value by stringifying it.
//! - Geographic and (future) multi-valued numeric fields have strict typing.
//! - Bytes fields accept a plain string as base64-encoded data, in addition
//!   to a pass-through `Bytes` value.
//! - A `NaN` or infinite number is rejected, whatever it was coerced from
//!   (`"nan"`, `"inf"` and `"1e400"` parse to one), and an `Integer` field
//!   rejects a `NaN` or infinite float rather than truncating it
//!   (Issue #1604): the document store could not read it back.
//!
//! Values that cannot be coerced produce an error. The caller (see
//! [`Engine`](crate::Engine)) decides what to do with the error based on the
//! [`DynamicFieldPolicy`](super::schema::DynamicFieldPolicy):
//!
//! - `Strict` → propagates the error, aborting ingestion.
//! - `Dynamic` → propagates the error. The policy's "convert when possible"
//!   rule is already embedded in this module; truly incompatible values are
//!   reported back.
//! - `Ignore` → drops the field and continues.
//!
//! A lexical rebuild for `Engine::update_field` (a change classified
//! `Reindex`) converts each document's stored value of the changed field
//! with the same rules, through [`coerce_stored_value`] (Issue #1683). It
//! does not follow the policy: a value that cannot be coerced fails the
//! rebuild, and nothing changes.

use std::borrow::Cow;

use base64::Engine as _;

use crate::data::DataValue;
use crate::error::{LaurusError, Result};

use super::schema::FieldOption;

/// Attempt to coerce `value` into the type declared by `option`.
///
/// Returns the coerced (or unchanged) [`DataValue`] on success.
///
/// # Arguments
///
/// * `field_name` - The name of the field, used for error messages.
/// * `option` - The declared field option describing the target type.
/// * `value` - The incoming value from the user-supplied document.
///
/// # Errors
///
/// Returns [`LaurusError::invalid_argument`] if the value cannot be coerced
/// to the field's declared type, or if the coerced value holds a `NaN` or
/// infinite number (see [`check_finite`]).
pub fn coerce_value(field_name: &str, option: &FieldOption, value: DataValue) -> Result<DataValue> {
    let coerced = match option {
        FieldOption::Text(opt) => coerce_to_text(field_name, opt, value),
        FieldOption::Integer(opt) => coerce_to_integer(field_name, opt, value),
        FieldOption::Float(opt) => coerce_to_float(field_name, opt, value),
        FieldOption::Boolean(opt) => coerce_to_boolean(field_name, opt, value),
        FieldOption::DateTime(opt) => coerce_to_datetime(field_name, opt, value),
        FieldOption::Geo(opt) => coerce_to_geo(field_name, opt, value),
        FieldOption::Geo3d(opt) => coerce_to_geo3d(field_name, opt, value),
        FieldOption::Bytes(opt) => coerce_to_bytes(field_name, opt, value),
        FieldOption::Hnsw(_) | FieldOption::Flat(_) | FieldOption::Ivf(_) => {
            coerce_to_vector(field_name, value)
        }
        FieldOption::MultiVector(opt) => coerce_to_vector_array(field_name, opt, value),
    }?;
    // After coercion, so that a `Text` such as "nan", "inf" or "1e400",
    // which `parse::<f64>()` reads as a non-finite float, is caught too.
    check_finite(field_name, &coerced)?;
    Ok(coerced)
}

/// Coerce a document's stored value of `field_name`, written under another
/// option of the field, to `option`, as a lexical rebuild does when
/// `Engine::update_field` changes the field's type or `multi_valued`
/// (Issue #1683).
///
/// The same as [`coerce_value`], except for a single-valued `option`: a
/// one-element array is first unwrapped to its element, and an empty array
/// becomes no value. A put to a `multi_valued` field stores even one value
/// as an array, so without this, turning `multi_valued` off would fail for
/// every document of the field. An array of two or more values is still
/// rejected. A put keeps rejecting every array for a single-valued field.
///
/// # Arguments
///
/// * `field_name` - The name of the field, used for error messages.
/// * `option` - The field's new option.
/// * `value` - The document's stored value.
///
/// # Returns
///
/// The coerced value, or `None` when the value becomes no value.
///
/// # Errors
///
/// Returns what [`coerce_value`] returns for a value that cannot be
/// coerced.
pub(crate) fn coerce_stored_value(
    field_name: &str,
    option: &FieldOption,
    value: DataValue,
) -> Result<Option<DataValue>> {
    let value = if is_multi_valued(option) {
        value
    } else {
        match unwrap_single_element(value) {
            Some(value) => value,
            None => return Ok(None),
        }
    };
    coerce_value(field_name, option, value).map(Some)
}

/// [`coerce_value`] for the lexical writer and `DocumentParser`, which hold
/// a field's lexical option and a borrowed value (Issue #1874), so that a
/// `LexicalStore` with a schema indexes a document as [`Engine`](crate::Engine)
/// does.
///
/// A value already of `option`'s type is returned borrowed: the option's
/// single type, or its array type when it is multi-valued, with finite
/// floats and coordinates. Every value `Engine` converted is one, so a
/// document that went through `Engine` is not copied again. Any other value
/// is converted from a copy.
///
/// # Errors
///
/// Returns what [`coerce_value`] returns for a value that cannot be
/// coerced.
pub(crate) fn coerce_for_option<'a>(
    field_name: &str,
    option: &crate::lexical::core::field::FieldOption,
    value: &'a DataValue,
) -> Result<Cow<'a, DataValue>> {
    if fits_option(option, value) {
        return Ok(Cow::Borrowed(value));
    }
    let option = FieldOption::from_lexical(option.clone());
    coerce_value(field_name, &option, value.clone()).map(Cow::Owned)
}

/// Whether [`coerce_value`] returns `value` unchanged for the lexical
/// `option`: the option's own type, as an array when it is multi-valued,
/// with finite numbers. The test of [`coerce_for_option`] checks this
/// against [`coerce_value`] for every option.
fn fits_option(option: &crate::lexical::core::field::FieldOption, value: &DataValue) -> bool {
    use crate::lexical::core::field::FieldOption as Lexical;
    let typed = match (option, value) {
        (Lexical::Text(o), DataValue::Text(_)) => !o.multi_valued,
        (Lexical::Text(o), DataValue::TextArray(_)) => o.multi_valued,
        (Lexical::Integer(o), DataValue::Int64(_)) => !o.multi_valued,
        (Lexical::Integer(o), DataValue::Int64Array(_)) => o.multi_valued,
        (Lexical::Float(o), DataValue::Float64(_)) => !o.multi_valued,
        (Lexical::Float(o), DataValue::Float64Array(_)) => o.multi_valued,
        (Lexical::Boolean(o), DataValue::Bool(_)) => !o.multi_valued,
        (Lexical::Boolean(o), DataValue::BoolArray(_)) => o.multi_valued,
        (Lexical::DateTime(o), DataValue::DateTime(_)) => !o.multi_valued,
        (Lexical::DateTime(o), DataValue::DateTimeArray(_)) => o.multi_valued,
        (Lexical::Geo(o), DataValue::Geo(_)) => !o.multi_valued,
        (Lexical::Geo(o), DataValue::GeoArray(_)) => o.multi_valued,
        (Lexical::Geo3d(o), DataValue::GeoEcef(_)) => !o.multi_valued,
        (Lexical::Geo3d(o), DataValue::GeoEcefArray(_)) => o.multi_valued,
        (Lexical::Bytes(o), DataValue::Bytes(..)) => !o.multi_valued,
        (Lexical::Bytes(o), DataValue::BytesArray(_)) => o.multi_valued,
        _ => false,
    };
    typed && is_finite(value)
}

/// Whether every float and coordinate of `value` is finite, as
/// [`check_finite`] requires, without building its error.
fn is_finite(value: &DataValue) -> bool {
    match value {
        DataValue::Float64(f) => f.is_finite(),
        DataValue::Float64Array(arr) => arr.iter().all(|f| f.is_finite()),
        DataValue::Geo(p) => p.lat.is_finite() && p.lon.is_finite(),
        DataValue::GeoArray(arr) => arr.iter().all(|p| p.lat.is_finite() && p.lon.is_finite()),
        DataValue::GeoEcef(p) => p.x.is_finite() && p.y.is_finite() && p.z.is_finite(),
        DataValue::GeoEcefArray(arr) => arr
            .iter()
            .all(|p| p.x.is_finite() && p.y.is_finite() && p.z.is_finite()),
        _ => true,
    }
}

/// Whether a lexical `option` accepts an array of values per document. A
/// vector option counts as multi-valued, so nothing is unwrapped for it.
fn is_multi_valued(option: &FieldOption) -> bool {
    match option {
        FieldOption::Text(opt) => opt.multi_valued,
        FieldOption::Integer(opt) => opt.multi_valued,
        FieldOption::Float(opt) => opt.multi_valued,
        FieldOption::Boolean(opt) => opt.multi_valued,
        FieldOption::DateTime(opt) => opt.multi_valued,
        FieldOption::Geo(opt) => opt.multi_valued,
        FieldOption::Geo3d(opt) => opt.multi_valued,
        FieldOption::Bytes(opt) => opt.multi_valued,
        FieldOption::Hnsw(_)
        | FieldOption::Flat(_)
        | FieldOption::Ivf(_)
        | FieldOption::MultiVector(_) => true,
    }
}

/// `value` with a one-element array unwrapped to its element, for a field
/// becoming single-valued (see [`coerce_stored_value`]).
///
/// # Returns
///
/// `None` for an empty array, the element for a one-element array, and
/// `value` itself otherwise (a scalar, or an array of two or more values,
/// which the coercion then rejects).
fn unwrap_single_element(value: DataValue) -> Option<DataValue> {
    /// The element of a one-element `items`, `None` for no element, and
    /// the array again for more.
    fn single<T>(
        mut items: Vec<T>,
        scalar: impl FnOnce(T) -> DataValue,
        array: impl FnOnce(Vec<T>) -> DataValue,
    ) -> Option<DataValue> {
        match items.len() {
            0 => None,
            1 => items.pop().map(scalar),
            _ => Some(array(items)),
        }
    }
    match value {
        DataValue::Int64Array(items) => single(items, DataValue::Int64, DataValue::Int64Array),
        DataValue::Float64Array(items) => {
            single(items, DataValue::Float64, DataValue::Float64Array)
        }
        DataValue::BoolArray(items) => single(items, DataValue::Bool, DataValue::BoolArray),
        DataValue::TextArray(items) => single(items, DataValue::Text, DataValue::TextArray),
        DataValue::DateTimeArray(items) => {
            single(items, DataValue::DateTime, DataValue::DateTimeArray)
        }
        DataValue::GeoArray(items) => single(items, DataValue::Geo, DataValue::GeoArray),
        DataValue::GeoEcefArray(items) => {
            single(items, DataValue::GeoEcef, DataValue::GeoEcefArray)
        }
        DataValue::BytesArray(items) => single(
            items,
            |(bytes, mime)| DataValue::Bytes(bytes, mime),
            DataValue::BytesArray,
        ),
        other => Some(other),
    }
}

/// Reject a value holding a `NaN` or infinite number (Issue #1604): a
/// `Float64`, an element of a `Float64Array`, or a coordinate of a `Geo`,
/// `GeoEcef`, `GeoArray` or `GeoEcefArray` point. Other variants pass.
///
/// The document store writes a document as JSON, which has no literal for
/// a non-finite number: such a value is written as `null` and the document
/// can no longer be read back. A `NaN` in an indexed field also cannot be
/// a BKD point, so it failed every commit until the document was deleted.
/// The check runs before the document reaches the WAL, as the vector
/// store's check of a `NaN` or infinite vector does (Issue #1326). Vectors
/// are left to that check.
///
/// # Arguments
///
/// * `field_name` - The field the value belongs to, for the error message.
/// * `value` - The value to check.
///
/// # Errors
///
/// Returns [`LaurusError::invalid_argument`] naming the field and the first
/// non-finite number.
pub(crate) fn check_finite(field_name: &str, value: &DataValue) -> Result<()> {
    let numbers: Box<dyn Iterator<Item = f64> + '_> = match value {
        DataValue::Float64(f) => Box::new(std::iter::once(*f)),
        DataValue::Float64Array(arr) => Box::new(arr.iter().copied()),
        DataValue::Geo(p) => Box::new([p.lat, p.lon].into_iter()),
        DataValue::GeoArray(arr) => Box::new(arr.iter().flat_map(|p| [p.lat, p.lon])),
        DataValue::GeoEcef(p) => Box::new([p.x, p.y, p.z].into_iter()),
        DataValue::GeoEcefArray(arr) => Box::new(arr.iter().flat_map(|p| [p.x, p.y, p.z])),
        _ => return Ok(()),
    };
    for number in numbers {
        if !number.is_finite() {
            return Err(non_finite_error(field_name, number));
        }
    }
    Ok(())
}

/// The error for a `NaN` or infinite number in `field_name` (Issue #1604).
fn non_finite_error(field_name: &str, number: f64) -> LaurusError {
    LaurusError::invalid_argument(format!(
        "field '{field_name}': {number} is not a valid value; a number must be finite \
         (NaN and infinity cannot be stored)"
    ))
}

/// Truncate a float to an `i64` for an `Integer` field, rejecting a `NaN`
/// or infinite one (Issue #1604), which `as i64` would turn into 0,
/// `i64::MIN` or `i64::MAX` without an error. A finite value is truncated
/// toward zero, saturating at the `i64` range, as before.
fn float_to_integer(field_name: &str, f: f64) -> Result<i64> {
    if f.is_finite() {
        Ok(f as i64)
    } else {
        Err(non_finite_error(field_name, f))
    }
}

/// The scalar Text rule shared by both [`coerce_to_text`] branches
/// (#1175): anything with a meaningful string form. `None` for the
/// variants that have none (Bytes, Vector, Geo, arrays).
fn text_scalar(value: &DataValue) -> Option<String> {
    match value {
        DataValue::Text(s) => Some(s.clone()),
        DataValue::Int64(i) => Some(i.to_string()),
        DataValue::Float64(f) => Some(f.to_string()),
        DataValue::Bool(b) => Some(b.to_string()),
        DataValue::DateTime(dt) => Some(dt.to_rfc3339()),
        DataValue::Null => Some(String::new()),
        _ => None,
    }
}

fn coerce_to_text(
    field_name: &str,
    option: &crate::lexical::core::field::TextOption,
    value: DataValue,
) -> Result<DataValue> {
    if option.multi_valued {
        // Multi-valued text field (#1175). A single value is auto-wrapped
        // under the scalar rule; the other arrays are stringified
        // element-wise for the same reason the scalar arm stringifies
        // scalars. An empty *numeric* array is an empty list because every
        // binding turns `[]` into `Int64Array(vec![])` before the field
        // type is known (#1178).
        match value {
            DataValue::TextArray(arr) => Ok(DataValue::TextArray(arr)),
            // `Null` means "no value", so on a multi-valued field it is an
            // empty list rather than the one-element `[""]` the scalar rule
            // would produce -- an empty string would round-trip into the
            // stored document as a phantom element.
            DataValue::Null => Ok(DataValue::TextArray(Vec::new())),
            DataValue::Int64Array(arr) => Ok(DataValue::TextArray(
                arr.iter().map(i64::to_string).collect(),
            )),
            DataValue::Float64Array(arr) => Ok(DataValue::TextArray(
                arr.iter().map(f64::to_string).collect(),
            )),
            DataValue::BoolArray(arr) => Ok(DataValue::TextArray(
                arr.iter().map(bool::to_string).collect(),
            )),
            DataValue::DateTimeArray(arr) => Ok(DataValue::TextArray(
                arr.iter().map(chrono::DateTime::to_rfc3339).collect(),
            )),
            other => match text_scalar(&other) {
                Some(s) => Ok(DataValue::TextArray(vec![s])),
                None => Err(LaurusError::invalid_argument(format!(
                    "field '{field_name}': cannot coerce {} to a multi-valued text value",
                    describe(&other)
                ))),
            },
        }
    } else {
        match value {
            // Multi-valued input to a single-valued field is rejected
            // rather than silently joining or truncating.
            DataValue::TextArray(_) => Err(LaurusError::invalid_argument(format!(
                "field '{field_name}': received an array but the field is single-valued; \
                 declare the field with multi_valued = true to accept arrays"
            ))),
            other => match text_scalar(&other) {
                Some(s) => Ok(DataValue::Text(s)),
                None => Err(LaurusError::invalid_argument(format!(
                    "field '{field_name}': cannot coerce {} to a text value",
                    describe(&other)
                ))),
            },
        }
    }
}

fn coerce_to_integer(
    field_name: &str,
    option: &crate::lexical::core::field::IntegerOption,
    value: DataValue,
) -> Result<DataValue> {
    if option.multi_valued {
        // Multi-valued integer field. Single-value inputs are auto-wrapped
        // into a one-element array. Float inputs (single or array) are
        // truncated element-wise (Lucene-style information-losing).
        match value {
            DataValue::Int64Array(arr) => Ok(DataValue::Int64Array(arr)),
            DataValue::Float64Array(arr) => arr
                .iter()
                .map(|f| float_to_integer(field_name, *f))
                .collect::<Result<Vec<i64>>>()
                .map(DataValue::Int64Array),
            DataValue::Int64(i) => Ok(DataValue::Int64Array(vec![i])),
            DataValue::Float64(f) => Ok(DataValue::Int64Array(vec![float_to_integer(
                field_name, f,
            )?])),
            DataValue::Bool(b) => Ok(DataValue::Int64Array(vec![if b { 1 } else { 0 }])),
            // Element-wise extension of the scalar `Bool` -> 0 / 1 rule
            // above (#1180): bindings hand a list of bools over as a
            // `BoolArray` before the field type is known.
            DataValue::BoolArray(arr) => Ok(DataValue::Int64Array(
                arr.iter().map(|b| i64::from(*b)).collect(),
            )),
            // Element-wise extension of the scalar `Text` parse below
            // (#1175).
            DataValue::TextArray(arr) => arr
                .iter()
                .map(|s| {
                    s.trim().parse::<i64>().map_err(|_| {
                        LaurusError::invalid_argument(format!(
                            "field '{field_name}': cannot parse '{s}' as an integer"
                        ))
                    })
                })
                .collect::<Result<Vec<i64>>>()
                .map(DataValue::Int64Array),
            DataValue::Text(s) => s
                .trim()
                .parse::<i64>()
                .map(|n| DataValue::Int64Array(vec![n]))
                .map_err(|_| {
                    LaurusError::invalid_argument(format!(
                        "field '{field_name}': cannot parse '{s}' as an integer"
                    ))
                }),
            other => Err(LaurusError::invalid_argument(format!(
                "field '{field_name}': cannot coerce {} to a multi-valued integer",
                describe(&other)
            ))),
        }
    } else {
        match value {
            DataValue::Int64(i) => Ok(DataValue::Int64(i)),
            // Information-losing truncation: documented as intentional. A
            // `NaN` or infinite float is rejected rather than truncated
            // (Issue #1604).
            DataValue::Float64(f) => Ok(DataValue::Int64(float_to_integer(field_name, f)?)),
            DataValue::Bool(b) => Ok(DataValue::Int64(if b { 1 } else { 0 })),
            DataValue::Text(s) => s.trim().parse::<i64>().map(DataValue::Int64).map_err(|_| {
                LaurusError::invalid_argument(format!(
                    "field '{field_name}': cannot parse '{s}' as an integer"
                ))
            }),
            // Multi-valued input to a single-valued field is rejected
            // rather than silently truncating to one element.
            DataValue::Int64Array(_)
            | DataValue::Float64Array(_)
            | DataValue::BoolArray(_)
            | DataValue::TextArray(_) => Err(LaurusError::invalid_argument(format!(
                "field '{field_name}': received an array but the field is single-valued; \
                 declare the field with multi_valued = true to accept arrays"
            ))),
            other => Err(LaurusError::invalid_argument(format!(
                "field '{field_name}': cannot coerce {} to an integer",
                describe(&other)
            ))),
        }
    }
}

fn coerce_to_float(
    field_name: &str,
    option: &crate::lexical::core::field::FloatOption,
    value: DataValue,
) -> Result<DataValue> {
    if option.multi_valued {
        match value {
            DataValue::Float64Array(arr) => Ok(DataValue::Float64Array(arr)),
            DataValue::Int64Array(arr) => Ok(DataValue::Float64Array(
                arr.iter().map(|i| *i as f64).collect(),
            )),
            DataValue::Float64(f) => Ok(DataValue::Float64Array(vec![f])),
            DataValue::Int64(i) => Ok(DataValue::Float64Array(vec![i as f64])),
            DataValue::Bool(b) => Ok(DataValue::Float64Array(vec![if b { 1.0 } else { 0.0 }])),
            // Element-wise extension of the scalar `Bool` -> 0.0 / 1.0 rule
            // above (#1180).
            DataValue::BoolArray(arr) => Ok(DataValue::Float64Array(
                arr.iter().map(|b| if *b { 1.0 } else { 0.0 }).collect(),
            )),
            // Element-wise extension of the scalar `Text` parse below
            // (#1175).
            DataValue::TextArray(arr) => arr
                .iter()
                .map(|s| {
                    s.trim().parse::<f64>().map_err(|_| {
                        LaurusError::invalid_argument(format!(
                            "field '{field_name}': cannot parse '{s}' as a float"
                        ))
                    })
                })
                .collect::<Result<Vec<f64>>>()
                .map(DataValue::Float64Array),
            DataValue::Text(s) => s
                .trim()
                .parse::<f64>()
                .map(|n| DataValue::Float64Array(vec![n]))
                .map_err(|_| {
                    LaurusError::invalid_argument(format!(
                        "field '{field_name}': cannot parse '{s}' as a float"
                    ))
                }),
            other => Err(LaurusError::invalid_argument(format!(
                "field '{field_name}': cannot coerce {} to a multi-valued float",
                describe(&other)
            ))),
        }
    } else {
        match value {
            DataValue::Float64(f) => Ok(DataValue::Float64(f)),
            DataValue::Int64(i) => Ok(DataValue::Float64(i as f64)),
            DataValue::Bool(b) => Ok(DataValue::Float64(if b { 1.0 } else { 0.0 })),
            DataValue::Text(s) => s
                .trim()
                .parse::<f64>()
                .map(DataValue::Float64)
                .map_err(|_| {
                    LaurusError::invalid_argument(format!(
                        "field '{field_name}': cannot parse '{s}' as a float"
                    ))
                }),
            DataValue::Int64Array(_)
            | DataValue::Float64Array(_)
            | DataValue::BoolArray(_)
            | DataValue::TextArray(_) => Err(LaurusError::invalid_argument(format!(
                "field '{field_name}': received an array but the field is single-valued; \
                 declare the field with multi_valued = true to accept arrays"
            ))),
            other => Err(LaurusError::invalid_argument(format!(
                "field '{field_name}': cannot coerce {} to a float",
                describe(&other)
            ))),
        }
    }
}

/// The scalar Boolean rule shared by both [`coerce_to_boolean`] branches
/// (#1180): a typed bool, the integers `0` / `1`, or the text `true` /
/// `false` (trimmed, case-insensitive). Anything else is an error naming
/// the field.
fn parse_bool_scalar(field_name: &str, value: &DataValue) -> Result<bool> {
    match value {
        DataValue::Bool(b) => Ok(*b),
        DataValue::Int64(0) => Ok(false),
        DataValue::Int64(1) => Ok(true),
        DataValue::Int64(n) => Err(LaurusError::invalid_argument(format!(
            "field '{field_name}': cannot coerce integer {n} to bool (only 0 and 1 are accepted)"
        ))),
        DataValue::Text(s) => match s.trim().to_ascii_lowercase().as_str() {
            "true" => Ok(true),
            "false" => Ok(false),
            _ => Err(LaurusError::invalid_argument(format!(
                "field '{field_name}': cannot parse '{s}' as a bool (expected 'true' or 'false')"
            ))),
        },
        other => Err(LaurusError::invalid_argument(format!(
            "field '{field_name}': cannot coerce {} to a bool",
            describe(other)
        ))),
    }
}

fn coerce_to_boolean(
    field_name: &str,
    option: &crate::lexical::core::field::BooleanOption,
    value: DataValue,
) -> Result<DataValue> {
    if option.multi_valued {
        // Multi-valued boolean field (#1180). A single value is auto-wrapped
        // under the scalar rule; an integer array is widened element-wise
        // under the same 0 / 1 rule — which also covers the empty
        // `Int64Array` every binding sends for `[]` before the field type
        // is known (#1178); an empty float array is that same `[]`.
        match value {
            DataValue::BoolArray(arr) => Ok(DataValue::BoolArray(arr)),
            DataValue::Int64Array(arr) => arr
                .iter()
                .map(|i| parse_bool_scalar(field_name, &DataValue::Int64(*i)))
                .collect::<Result<Vec<bool>>>()
                .map(DataValue::BoolArray),
            DataValue::Float64Array(a) if a.is_empty() => Ok(DataValue::BoolArray(Vec::new())),
            // Element-wise extension of the scalar `Text` rule (#1175).
            DataValue::TextArray(arr) => arr
                .iter()
                .map(|s| parse_bool_scalar(field_name, &DataValue::Text(s.clone())))
                .collect::<Result<Vec<bool>>>()
                .map(DataValue::BoolArray),
            scalar @ (DataValue::Bool(_) | DataValue::Int64(_) | DataValue::Text(_)) => Ok(
                DataValue::BoolArray(vec![parse_bool_scalar(field_name, &scalar)?]),
            ),
            other => Err(LaurusError::invalid_argument(format!(
                "field '{field_name}': cannot coerce {} to a multi-valued bool",
                describe(&other)
            ))),
        }
    } else {
        match value {
            // Multi-valued input to a single-valued field is rejected
            // rather than silently truncating to one element.
            DataValue::BoolArray(_) | DataValue::TextArray(_) => {
                Err(LaurusError::invalid_argument(format!(
                    "field '{field_name}': received an array but the field is single-valued; \
                     declare the field with multi_valued = true to accept arrays"
                )))
            }
            other => Ok(DataValue::Bool(parse_bool_scalar(field_name, &other)?)),
        }
    }
}

fn coerce_to_datetime(
    field_name: &str,
    option: &crate::lexical::core::field::DateTimeOption,
    value: DataValue,
) -> Result<DataValue> {
    let parse = |s: &str| {
        chrono::DateTime::parse_from_rfc3339(s.trim())
            .map(|dt| dt.with_timezone(&chrono::Utc))
            .map_err(|e| {
                LaurusError::invalid_argument(format!(
                    "field '{field_name}': cannot parse '{s}' as an RFC 3339 datetime: {e}"
                ))
            })
    };
    if option.multi_valued {
        // Multi-valued datetime field (#1184). A single instant (typed or
        // RFC 3339 text) is auto-wrapped; an empty *numeric* array is an
        // empty instant list because every binding turns `[]` into
        // `Int64Array(vec![])` before the field type is known (#1178).
        match value {
            DataValue::DateTimeArray(arr) => Ok(DataValue::DateTimeArray(arr)),
            DataValue::DateTime(dt) => Ok(DataValue::DateTimeArray(vec![dt])),
            DataValue::Text(s) => Ok(DataValue::DateTimeArray(vec![parse(&s)?])),
            // Element-wise extension of the scalar `Text` parse (#1175).
            // Required, not cosmetic: since #1175 a JSON array of strings
            // that is not all-RFC-3339 infers a `TextArray`, and inference
            // runs before the schema lookup — without this arm a declared
            // multi-valued DateTime field would report the generic "cannot
            // coerce text array" instead of naming the offending element.
            DataValue::TextArray(arr) => arr
                .iter()
                .map(|s| parse(s))
                .collect::<Result<Vec<_>>>()
                .map(DataValue::DateTimeArray),
            DataValue::Int64Array(a) if a.is_empty() => Ok(DataValue::DateTimeArray(Vec::new())),
            DataValue::Float64Array(a) if a.is_empty() => Ok(DataValue::DateTimeArray(Vec::new())),
            other => Err(LaurusError::invalid_argument(format!(
                "field '{field_name}': cannot coerce {} to a multi-valued datetime",
                describe(&other)
            ))),
        }
    } else {
        match value {
            DataValue::DateTime(dt) => Ok(DataValue::DateTime(dt)),
            DataValue::Text(s) => Ok(DataValue::DateTime(parse(&s)?)),
            // Multi-valued input to a single-valued field is rejected
            // rather than silently truncating to one element.
            DataValue::DateTimeArray(_) | DataValue::TextArray(_) => {
                Err(LaurusError::invalid_argument(format!(
                    "field '{field_name}': received an array but the field is single-valued; \
                     declare the field with multi_valued = true to accept arrays"
                )))
            }
            other => Err(LaurusError::invalid_argument(format!(
                "field '{field_name}': cannot coerce {} to a datetime",
                describe(&other)
            ))),
        }
    }
}

fn coerce_to_geo(
    field_name: &str,
    option: &crate::lexical::core::field::GeoOption,
    value: DataValue,
) -> Result<DataValue> {
    if option.multi_valued {
        // Multi-valued geo field (#1174). A single point is auto-wrapped
        // into a one-element array. An empty *numeric* array is accepted as
        // an empty point list: every binding turns `[]` into
        // `Int64Array(vec![])` before the field type is known (#1178), the
        // same shape `coerce_to_vector` accommodates.
        match value {
            DataValue::GeoArray(arr) => Ok(DataValue::GeoArray(arr)),
            DataValue::Geo(p) => Ok(DataValue::GeoArray(vec![p])),
            DataValue::Int64Array(a) if a.is_empty() => Ok(DataValue::GeoArray(Vec::new())),
            DataValue::Float64Array(a) if a.is_empty() => Ok(DataValue::GeoArray(Vec::new())),
            other => Err(LaurusError::invalid_argument(format!(
                "field '{field_name}': cannot coerce {} to a multi-valued geographic point",
                describe(&other)
            ))),
        }
    } else {
        match value {
            DataValue::Geo(p) => Ok(DataValue::Geo(p)),
            // Multi-valued input to a single-valued field is rejected
            // rather than silently truncating to one element.
            DataValue::GeoArray(_) => Err(LaurusError::invalid_argument(format!(
                "field '{field_name}': received an array but the field is single-valued; \
                 declare the field with multi_valued = true to accept arrays"
            ))),
            other => Err(LaurusError::invalid_argument(format!(
                "field '{field_name}': cannot coerce {} to a geographic point",
                describe(&other)
            ))),
        }
    }
}

fn coerce_to_geo3d(
    field_name: &str,
    option: &crate::lexical::core::field::Geo3dOption,
    value: DataValue,
) -> Result<DataValue> {
    if option.multi_valued {
        // See `coerce_to_geo` for the empty-numeric-array accommodation.
        match value {
            DataValue::GeoEcefArray(arr) => Ok(DataValue::GeoEcefArray(arr)),
            DataValue::GeoEcef(p) => Ok(DataValue::GeoEcefArray(vec![p])),
            DataValue::Int64Array(a) if a.is_empty() => Ok(DataValue::GeoEcefArray(Vec::new())),
            DataValue::Float64Array(a) if a.is_empty() => Ok(DataValue::GeoEcefArray(Vec::new())),
            other => Err(LaurusError::invalid_argument(format!(
                "field '{field_name}': cannot coerce {} to a multi-valued 3D ECEF geo point",
                describe(&other)
            ))),
        }
    } else {
        match value {
            DataValue::GeoEcef(p) => Ok(DataValue::GeoEcef(p)),
            DataValue::GeoEcefArray(_) => Err(LaurusError::invalid_argument(format!(
                "field '{field_name}': received an array but the field is single-valued; \
                 declare the field with multi_valued = true to accept arrays"
            ))),
            other => Err(LaurusError::invalid_argument(format!(
                "field '{field_name}': cannot coerce {} to a 3D ECEF geo point",
                describe(&other)
            ))),
        }
    }
}

fn coerce_to_bytes(
    field_name: &str,
    option: &crate::lexical::core::field::BytesOption,
    value: DataValue,
) -> Result<DataValue> {
    // A plain string on a declared `Bytes` field is unambiguous — the
    // schema already says "this is bytes" — so treat it as base64,
    // matching the `{"data": "<base64>"}` object shape that
    // `type_inference::infer_from_object` produces for undeclared fields.
    // Unlike a bytes-typed `Hnsw`/`Flat`/`Ivf` field (see
    // `coerce_to_vector`), there is no text-vs-bytes ambiguity here to
    // preserve, since a declared `Bytes` field never accepts a
    // to-be-embedded string.
    let scalar = |value: DataValue| -> Result<(Vec<u8>, Option<String>)> {
        match value {
            DataValue::Bytes(data, mime) => Ok((data, mime)),
            DataValue::Text(s) => base64::engine::general_purpose::STANDARD
                .decode(s.trim())
                .map(|data| (data, None))
                .map_err(|e| {
                    LaurusError::invalid_argument(format!(
                        "field '{field_name}': cannot decode '{s}' as base64: {e}"
                    ))
                }),
            other => Err(LaurusError::invalid_argument(format!(
                "field '{field_name}': cannot coerce {} to bytes",
                describe(&other)
            ))),
        }
    };

    if option.multi_valued {
        // Multi-valued bytes field (#1176). A single value is auto-wrapped;
        // an empty numeric array is an empty byte-value list because every
        // binding turns `[]` into `Int64Array(vec![])` before the field
        // type is known (#1178); a text array decodes element-wise as
        // base64 (mime always `None`, matching the scalar rule above).
        // Bytes has no BKD/term-posting query semantics, so unlike the
        // other multi-valued types there is no "any match" query language
        // this array shape needs to satisfy.
        match value {
            DataValue::BytesArray(arr) => Ok(DataValue::BytesArray(arr)),
            DataValue::Int64Array(a) if a.is_empty() => Ok(DataValue::BytesArray(Vec::new())),
            DataValue::TextArray(arr) => arr
                .into_iter()
                .map(|s| scalar(DataValue::Text(s)))
                .collect::<Result<Vec<_>>>()
                .map(DataValue::BytesArray),
            scalar_value @ (DataValue::Bytes(_, _) | DataValue::Text(_)) => {
                Ok(DataValue::BytesArray(vec![scalar(scalar_value)?]))
            }
            other => Err(LaurusError::invalid_argument(format!(
                "field '{field_name}': cannot coerce {} to a multi-valued bytes field",
                describe(&other)
            ))),
        }
    } else {
        match value {
            // Multi-valued input to a single-valued field is rejected
            // rather than silently truncating to one element.
            DataValue::BytesArray(_) | DataValue::TextArray(_) => {
                Err(LaurusError::invalid_argument(format!(
                    "field '{field_name}': received an array but the field is single-valued; \
                     declare the field with multi_valued = true to accept arrays"
                )))
            }
            other => scalar(other).map(|(data, mime)| DataValue::Bytes(data, mime)),
        }
    }
}

fn coerce_to_vector(field_name: &str, value: DataValue) -> Result<DataValue> {
    // Vector fields accept these input shapes, resolved downstream by the
    // vector store:
    //
    // - `Vector`: a pre-computed embedding, indexed verbatim.
    // - `Text` / `Bytes`: passed through unchanged so the vector store's
    //   configured embedder can turn them into vectors. The engine itself
    //   never auto-embeds, but an explicitly-configured embedder may.
    // - `Int64Array` / `Float64Array`: pre-computed embeddings supplied as
    //   numeric arrays via JSON or bindings. Cast element-wise to f32 since
    //   the vector store stores 32-bit floats.
    match value {
        DataValue::Vector(v) => Ok(DataValue::Vector(v)),
        DataValue::Text(s) => Ok(DataValue::Text(s)),
        DataValue::Bytes(data, mime) => Ok(DataValue::Bytes(data, mime)),
        DataValue::Float64Array(arr) => {
            Ok(DataValue::Vector(arr.iter().map(|v| *v as f32).collect()))
        }
        DataValue::Int64Array(arr) => {
            Ok(DataValue::Vector(arr.iter().map(|v| *v as f32).collect()))
        }
        other => Err(LaurusError::invalid_argument(format!(
            "field '{field_name}': vector fields accept Vector, Text, Bytes, \
             or numeric arrays; got {}",
            describe(&other)
        ))),
    }
}

/// A multi-vector field accepts only a `VectorArray` of valid token vectors
/// (Issue #1177). A single vector is rejected rather than wrapped, since it
/// most likely means the field was meant to be `Hnsw` / `Flat` / `Ivf`.
fn coerce_to_vector_array(
    field_name: &str,
    opt: &crate::vector::core::field::MultiVectorOption,
    value: DataValue,
) -> Result<DataValue> {
    match value {
        DataValue::VectorArray(vectors) => {
            opt.validate_vectors(field_name, &vectors)?;
            Ok(DataValue::VectorArray(vectors))
        }
        // Embedded into token vectors by the field's token-level embedder
        // when the document is indexed (Issue #1349), like a dense field's
        // text. Whether such an embedder exists is checked there, so an
        // embedder supplied through `EngineBuilder::embedder` works too.
        DataValue::Text(_) | DataValue::Bytes(..) => Ok(value),
        other => Err(LaurusError::invalid_argument(format!(
            "field '{field_name}': MultiVector fields accept an array of token vectors \
             (an array of numeric arrays) or a value for the field's embedder; got {}",
            describe(&other)
        ))),
    }
}

fn describe(value: &DataValue) -> &'static str {
    match value {
        DataValue::Null => "null",
        DataValue::Bool(_) => "bool",
        DataValue::Int64(_) => "integer",
        DataValue::Float64(_) => "float",
        DataValue::Text(_) => "text",
        DataValue::Bytes(_, _) => "bytes",
        DataValue::Vector(_) => "vector",
        DataValue::DateTime(_) => "datetime",
        DataValue::Geo(_) => "geo",
        DataValue::GeoEcef(_) => "geo3d",
        DataValue::Int64Array(_) => "integer array",
        DataValue::Float64Array(_) => "float array",
        DataValue::GeoArray(_) => "geo array",
        DataValue::GeoEcefArray(_) => "geo3d array",
        DataValue::DateTimeArray(_) => "datetime array",
        DataValue::BoolArray(_) => "bool array",
        DataValue::TextArray(_) => "text array",
        DataValue::BytesArray(_) => "bytes array",
        DataValue::VectorArray(_) => "vector array",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexical::core::field::{
        BooleanOption, FloatOption, Geo3dOption, GeoOption, IntegerOption, TextOption,
    };

    fn integer() -> FieldOption {
        FieldOption::Integer(IntegerOption::default())
    }

    fn float() -> FieldOption {
        FieldOption::Float(FloatOption::default())
    }

    fn boolean() -> FieldOption {
        FieldOption::Boolean(BooleanOption::default())
    }

    fn text() -> FieldOption {
        FieldOption::Text(TextOption::default())
    }

    fn geo() -> FieldOption {
        FieldOption::Geo(GeoOption::default())
    }

    fn geo3d() -> FieldOption {
        FieldOption::Geo3d(Geo3dOption::default())
    }

    fn geo_multi() -> FieldOption {
        FieldOption::Geo(GeoOption {
            multi_valued: true,
            ..Default::default()
        })
    }

    fn geo3d_multi() -> FieldOption {
        FieldOption::Geo3d(Geo3dOption {
            multi_valued: true,
            ..Default::default()
        })
    }

    fn multi_vector(dimension: usize) -> FieldOption {
        FieldOption::MultiVector(crate::vector::core::field::MultiVectorOption::new(
            dimension,
        ))
    }

    /// #1177: a MultiVector field accepts valid token vectors and nothing
    /// else — a single vector or a flat numeric array is a different field
    /// kind, and text needs a multi-vector embedder.
    #[test]
    fn test_multi_vector_coercion() {
        let ok = coerce_value(
            "tokens",
            &multi_vector(2),
            DataValue::VectorArray(vec![vec![1.0, 0.0], vec![0.0, 1.0]]),
        )
        .unwrap();
        assert_eq!(
            ok,
            DataValue::VectorArray(vec![vec![1.0, 0.0], vec![0.0, 1.0]])
        );

        let err = coerce_value(
            "tokens",
            &multi_vector(2),
            DataValue::VectorArray(vec![vec![1.0, 0.0, 0.0]]),
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("field 'tokens': vector 0 has dimension 3"),
            "{err}"
        );

        for value in [
            DataValue::Vector(vec![1.0, 0.0]),
            DataValue::Float64Array(vec![1.0, 0.0]),
            DataValue::TextArray(vec!["hello".to_string()]),
        ] {
            let err = coerce_value("tokens", &multi_vector(2), value).unwrap_err();
            assert!(err.to_string().contains("array of token vectors"), "{err}");
        }

        // #1349: text is left for the field's token-level embedder.
        let text = DataValue::Text("hello".to_string());
        assert_eq!(
            coerce_value("tokens", &multi_vector(2), text.clone()).unwrap(),
            text
        );
    }

    /// #1177: a single-vector field does not take token vectors.
    #[test]
    fn test_vector_field_rejects_vector_array() {
        let hnsw = FieldOption::Hnsw(crate::vector::core::field::HnswOption::new(2));
        let err =
            coerce_value("vec", &hnsw, DataValue::VectorArray(vec![vec![1.0, 0.0]])).unwrap_err();
        assert!(err.to_string().contains("vector array"), "{err}");
    }

    fn dt_single() -> FieldOption {
        FieldOption::DateTime(crate::lexical::core::field::DateTimeOption::default())
    }

    fn dt_multi() -> FieldOption {
        FieldOption::DateTime(crate::lexical::core::field::DateTimeOption {
            multi_valued: true,
            ..Default::default()
        })
    }

    // ---- Multi-valued datetime (#1184) ----

    #[test]
    fn datetime_multi_valued_accepts_array_and_wraps_single() {
        use chrono::TimeZone;
        let a = chrono::Utc.with_ymd_and_hms(2024, 1, 1, 0, 0, 0).unwrap();
        let b = chrono::Utc.with_ymd_and_hms(2024, 6, 15, 12, 0, 0).unwrap();
        assert_eq!(
            coerce_value("t", &dt_multi(), DataValue::DateTimeArray(vec![a, b])).unwrap(),
            DataValue::DateTimeArray(vec![a, b])
        );
        assert_eq!(
            coerce_value("t", &dt_multi(), DataValue::DateTime(a)).unwrap(),
            DataValue::DateTimeArray(vec![a])
        );
        // RFC 3339 text is parsed like the single-valued path, then wrapped.
        assert_eq!(
            coerce_value(
                "t",
                &dt_multi(),
                DataValue::Text("2024-06-15T21:00:00+09:00".to_string())
            )
            .unwrap(),
            DataValue::DateTimeArray(vec![b])
        );
        assert!(coerce_value("t", &dt_multi(), DataValue::Text("yesterday".to_string())).is_err());
    }

    #[test]
    fn datetime_multi_valued_accepts_empty_numeric_array_only() {
        // Bindings turn `[]` into an empty numeric array before the field
        // type is known (#1178); that must read as "no instants".
        assert_eq!(
            coerce_value("t", &dt_multi(), DataValue::Int64Array(Vec::new())).unwrap(),
            DataValue::DateTimeArray(Vec::new())
        );
        assert_eq!(
            coerce_value("t", &dt_multi(), DataValue::Float64Array(Vec::new())).unwrap(),
            DataValue::DateTimeArray(Vec::new())
        );
        assert!(
            coerce_value("t", &dt_multi(), DataValue::Int64Array(vec![1_700_000_000])).is_err(),
            "a non-empty numeric array is not an instant list"
        );
        assert!(coerce_value("t", &dt_multi(), DataValue::Bool(true)).is_err());
    }

    #[test]
    fn datetime_single_valued_rejects_arrays() {
        use chrono::TimeZone;
        let a = chrono::Utc.with_ymd_and_hms(2024, 1, 1, 0, 0, 0).unwrap();
        let err = coerce_value("t", &dt_single(), DataValue::DateTimeArray(vec![a])).unwrap_err();
        assert!(err.to_string().contains("multi_valued = true"), "{err}");
        // The single-valued contract is otherwise untouched.
        assert_eq!(
            coerce_value("t", &dt_single(), DataValue::DateTime(a)).unwrap(),
            DataValue::DateTime(a)
        );
        assert_eq!(
            coerce_value(
                "t",
                &dt_single(),
                DataValue::Text("2024-01-01T00:00:00Z".to_string())
            )
            .unwrap(),
            DataValue::DateTime(a)
        );
    }

    // ---- Multi-valued boolean (#1180) ----

    fn multi_boolean() -> FieldOption {
        FieldOption::Boolean(BooleanOption {
            multi_valued: true,
            ..Default::default()
        })
    }

    fn multi_integer() -> FieldOption {
        FieldOption::Integer(IntegerOption {
            multi_valued: true,
            ..Default::default()
        })
    }

    fn multi_float() -> FieldOption {
        FieldOption::Float(FloatOption {
            multi_valued: true,
            ..Default::default()
        })
    }

    #[test]
    fn boolean_multi_valued_accepts_array_and_wraps_single() {
        assert_eq!(
            coerce_value(
                "f",
                &multi_boolean(),
                DataValue::BoolArray(vec![true, false])
            )
            .unwrap(),
            DataValue::BoolArray(vec![true, false])
        );
        // Every scalar the single-valued path accepts is wrapped.
        assert_eq!(
            coerce_value("f", &multi_boolean(), DataValue::Bool(true)).unwrap(),
            DataValue::BoolArray(vec![true])
        );
        assert_eq!(
            coerce_value("f", &multi_boolean(), DataValue::Int64(1)).unwrap(),
            DataValue::BoolArray(vec![true])
        );
        assert_eq!(
            coerce_value("f", &multi_boolean(), DataValue::Text(" TRUE ".to_string())).unwrap(),
            DataValue::BoolArray(vec![true])
        );
        assert!(coerce_value("f", &multi_boolean(), DataValue::Text("yes".to_string())).is_err());
        assert!(coerce_value("f", &multi_boolean(), DataValue::Float64(1.0)).is_err());
    }

    #[test]
    fn boolean_multi_valued_accepts_int_array_of_zero_one() {
        assert_eq!(
            coerce_value("f", &multi_boolean(), DataValue::Int64Array(vec![0, 1, 1])).unwrap(),
            DataValue::BoolArray(vec![false, true, true])
        );
        let err =
            coerce_value("f", &multi_boolean(), DataValue::Int64Array(vec![0, 2])).unwrap_err();
        assert!(err.to_string().contains("only 0 and 1"), "{err}");
        // Bindings turn `[]` into an empty numeric array before the field
        // type is known (#1178); that must read as "no flags".
        assert_eq!(
            coerce_value("f", &multi_boolean(), DataValue::Int64Array(Vec::new())).unwrap(),
            DataValue::BoolArray(Vec::new())
        );
        assert_eq!(
            coerce_value("f", &multi_boolean(), DataValue::Float64Array(Vec::new())).unwrap(),
            DataValue::BoolArray(Vec::new())
        );
        assert!(
            coerce_value("f", &multi_boolean(), DataValue::Float64Array(vec![1.0])).is_err(),
            "a non-empty float array is not a flag list (the scalar rule rejects floats too)"
        );
    }

    #[test]
    fn boolean_single_valued_rejects_arrays() {
        let err = coerce_value("f", &boolean(), DataValue::BoolArray(vec![true])).unwrap_err();
        assert!(err.to_string().contains("multi_valued = true"), "{err}");
        // The single-valued contract is otherwise untouched.
        assert_eq!(
            coerce_value("f", &boolean(), DataValue::Bool(false)).unwrap(),
            DataValue::Bool(false)
        );
        assert_eq!(
            coerce_value("f", &boolean(), DataValue::Int64(0)).unwrap(),
            DataValue::Bool(false)
        );
        assert_eq!(
            coerce_value("f", &boolean(), DataValue::Text("false".to_string())).unwrap(),
            DataValue::Bool(false)
        );
        let err = coerce_value("f", &boolean(), DataValue::Int64(2)).unwrap_err();
        assert!(err.to_string().contains("only 0 and 1"), "{err}");
    }

    /// A `BoolArray` arriving at a multi-valued numeric field is widened
    /// element-wise, exactly like a scalar `Bool` is today.
    #[test]
    fn numeric_multi_valued_widens_bool_array() {
        assert_eq!(
            coerce_value(
                "n",
                &multi_integer(),
                DataValue::BoolArray(vec![true, false])
            )
            .unwrap(),
            DataValue::Int64Array(vec![1, 0])
        );
        assert_eq!(
            coerce_value("n", &multi_float(), DataValue::BoolArray(vec![true, false])).unwrap(),
            DataValue::Float64Array(vec![1.0, 0.0])
        );
    }

    #[test]
    fn numeric_single_valued_rejects_bool_array_with_hint() {
        for opt in [integer(), float()] {
            let err = coerce_value("n", &opt, DataValue::BoolArray(vec![true])).unwrap_err();
            assert!(err.to_string().contains("multi_valued = true"), "{err}");
        }
    }

    // ---- Multi-valued text (#1175) ----

    fn multi_text() -> FieldOption {
        FieldOption::Text(TextOption {
            multi_valued: true,
            ..Default::default()
        })
    }

    #[test]
    fn text_multi_valued_accepts_array_and_wraps_single() {
        assert_eq!(
            coerce_value(
                "n",
                &multi_text(),
                DataValue::TextArray(vec!["a".into(), "b c".into()])
            )
            .unwrap(),
            DataValue::TextArray(vec!["a".into(), "b c".into()])
        );
        // Every scalar the single-valued path stringifies is wrapped.
        assert_eq!(
            coerce_value("n", &multi_text(), DataValue::Text("a".into())).unwrap(),
            DataValue::TextArray(vec!["a".into()])
        );
        assert_eq!(
            coerce_value("n", &multi_text(), DataValue::Int64(7)).unwrap(),
            DataValue::TextArray(vec!["7".into()])
        );
        assert_eq!(
            coerce_value("n", &multi_text(), DataValue::Bool(true)).unwrap(),
            DataValue::TextArray(vec!["true".into()])
        );
        // `Null` is "no values", not a phantom empty element.
        assert_eq!(
            coerce_value("n", &multi_text(), DataValue::Null).unwrap(),
            DataValue::TextArray(Vec::new())
        );
        assert!(coerce_value("n", &multi_text(), DataValue::Vector(vec![1.0])).is_err());
    }

    #[test]
    fn text_multi_valued_stringifies_other_arrays() {
        assert_eq!(
            coerce_value("n", &multi_text(), DataValue::Int64Array(vec![1, 2])).unwrap(),
            DataValue::TextArray(vec!["1".into(), "2".into()])
        );
        assert_eq!(
            coerce_value("n", &multi_text(), DataValue::BoolArray(vec![true, false])).unwrap(),
            DataValue::TextArray(vec!["true".into(), "false".into()])
        );
        // The `[]` every binding sends before the field type is known.
        assert_eq!(
            coerce_value("n", &multi_text(), DataValue::Int64Array(Vec::new())).unwrap(),
            DataValue::TextArray(Vec::new())
        );
    }

    #[test]
    fn text_single_valued_rejects_arrays() {
        let err = coerce_value("n", &text(), DataValue::TextArray(vec!["a".into()])).unwrap_err();
        assert!(err.to_string().contains("multi_valued = true"), "{err}");
        // The single-valued contract is otherwise untouched.
        assert_eq!(
            coerce_value("n", &text(), DataValue::Int64(7)).unwrap(),
            DataValue::Text("7".into())
        );
        assert_eq!(
            coerce_value("n", &text(), DataValue::Null).unwrap(),
            DataValue::Text(String::new())
        );
    }

    /// A `TextArray` reaching a declared multi-valued field of another type
    /// is parsed element-wise, exactly as a scalar `Text` already is.
    #[test]
    fn typed_multi_valued_fields_parse_text_arrays() {
        assert_eq!(
            coerce_value(
                "n",
                &multi_integer(),
                DataValue::TextArray(vec!["1".into(), "2".into()])
            )
            .unwrap(),
            DataValue::Int64Array(vec![1, 2])
        );
        assert_eq!(
            coerce_value(
                "n",
                &multi_boolean(),
                DataValue::TextArray(vec!["true".into()])
            )
            .unwrap(),
            DataValue::BoolArray(vec![true])
        );
        // #1175 turns a mixed string array into a `TextArray`, so the
        // datetime field must still name the offending element.
        let dt_err = coerce_value(
            "n",
            &dt_multi(),
            DataValue::TextArray(vec!["2024-01-01T00:00:00Z".into(), "oops".into()]),
        )
        .unwrap_err();
        assert!(dt_err.to_string().contains("oops"), "{dt_err}");
    }

    #[test]
    fn typed_single_valued_fields_reject_text_arrays_with_hint() {
        for opt in [integer(), float(), boolean(), dt_single()] {
            let err = coerce_value("n", &opt, DataValue::TextArray(vec!["1".into()])).unwrap_err();
            assert!(err.to_string().contains("multi_valued = true"), "{err}");
        }
    }

    fn bytes() -> FieldOption {
        FieldOption::Bytes(crate::lexical::core::field::BytesOption::default())
    }

    #[test]
    fn integer_passthrough() {
        assert_eq!(
            coerce_value("n", &integer(), DataValue::Int64(5)).unwrap(),
            DataValue::Int64(5)
        );
    }

    #[test]
    fn integer_truncates_float() {
        assert_eq!(
            coerce_value("n", &integer(), DataValue::Float64(4.7)).unwrap(),
            DataValue::Int64(4)
        );
        assert_eq!(
            coerce_value("n", &integer(), DataValue::Float64(-3.9)).unwrap(),
            DataValue::Int64(-3)
        );
    }

    #[test]
    fn integer_parses_text() {
        assert_eq!(
            coerce_value("n", &integer(), DataValue::Text("42".into())).unwrap(),
            DataValue::Int64(42)
        );
    }

    #[test]
    fn integer_rejects_unparseable_text() {
        assert!(coerce_value("n", &integer(), DataValue::Text("abc".into())).is_err());
    }

    #[test]
    fn integer_from_bool() {
        assert_eq!(
            coerce_value("n", &integer(), DataValue::Bool(true)).unwrap(),
            DataValue::Int64(1)
        );
    }

    #[test]
    fn float_from_integer() {
        assert_eq!(
            coerce_value("x", &float(), DataValue::Int64(42)).unwrap(),
            DataValue::Float64(42.0)
        );
    }

    #[test]
    fn float_parses_text() {
        assert_eq!(
            coerce_value("x", &float(), DataValue::Text("4.5".into())).unwrap(),
            DataValue::Float64(4.5)
        );
    }

    #[test]
    fn float_rejects_unparseable_text() {
        assert!(coerce_value("x", &float(), DataValue::Text("abc".into())).is_err());
    }

    #[test]
    fn boolean_from_int_zero_one() {
        assert_eq!(
            coerce_value("b", &boolean(), DataValue::Int64(0)).unwrap(),
            DataValue::Bool(false)
        );
        assert_eq!(
            coerce_value("b", &boolean(), DataValue::Int64(1)).unwrap(),
            DataValue::Bool(true)
        );
    }

    #[test]
    fn boolean_rejects_other_ints() {
        assert!(coerce_value("b", &boolean(), DataValue::Int64(2)).is_err());
    }

    #[test]
    fn boolean_from_text() {
        assert_eq!(
            coerce_value("b", &boolean(), DataValue::Text("true".into())).unwrap(),
            DataValue::Bool(true)
        );
        assert_eq!(
            coerce_value("b", &boolean(), DataValue::Text("False".into())).unwrap(),
            DataValue::Bool(false)
        );
    }

    #[test]
    fn boolean_rejects_yes() {
        assert!(coerce_value("b", &boolean(), DataValue::Text("yes".into())).is_err());
    }

    #[test]
    fn text_stringifies_any_scalar() {
        assert_eq!(
            coerce_value("t", &text(), DataValue::Int64(42)).unwrap(),
            DataValue::Text("42".into())
        );
        assert_eq!(
            coerce_value("t", &text(), DataValue::Float64(4.5)).unwrap(),
            DataValue::Text("4.5".into())
        );
        assert_eq!(
            coerce_value("t", &text(), DataValue::Bool(true)).unwrap(),
            DataValue::Text("true".into())
        );
    }

    #[test]
    fn geo_passthrough_only() {
        assert_eq!(
            coerce_value(
                "g",
                &geo(),
                DataValue::Geo(crate::data::GeoPoint::new(35.1, 139.0))
            )
            .unwrap(),
            DataValue::Geo(crate::data::GeoPoint::new(35.1, 139.0))
        );
        assert!(coerce_value("g", &geo(), DataValue::Int64(35)).is_err());
    }

    #[test]
    fn geo3d_passthrough_only() {
        let p = crate::data::GeoEcefPoint::new(1_234_567.0, 2_345_678.0, 3_456_789.0);
        assert_eq!(
            coerce_value("g3", &geo3d(), DataValue::GeoEcef(p)).unwrap(),
            DataValue::GeoEcef(p)
        );
        // 2D geo cannot coerce to 3D ECEF: the schema declared the field
        // as Geo3d, so the writer must reject a 2D value rather than
        // silently lose the altitude dimension.
        let p2d = crate::data::GeoPoint::new(35.1, 139.0);
        assert!(coerce_value("g3", &geo3d(), DataValue::Geo(p2d)).is_err());
        assert!(coerce_value("g3", &geo3d(), DataValue::Int64(35)).is_err());
    }

    // ---- Multi-valued geo (#1174) ----

    #[test]
    fn multi_valued_geo_accepts_arrays_and_wraps_singles() {
        use crate::data::GeoPoint;
        let pts = vec![GeoPoint::new(35.1, 139.0), GeoPoint::new(-33.9, 151.2)];
        assert_eq!(
            coerce_value("g", &geo_multi(), DataValue::GeoArray(pts.clone())).unwrap(),
            DataValue::GeoArray(pts)
        );
        // A single point is auto-wrapped, mirroring Integer/Float.
        assert_eq!(
            coerce_value(
                "g",
                &geo_multi(),
                DataValue::Geo(GeoPoint::new(35.1, 139.0))
            )
            .unwrap(),
            DataValue::GeoArray(vec![GeoPoint::new(35.1, 139.0)])
        );
        // Bindings turn `[]` into an empty numeric array before the field
        // type is known (#1178); that must read as "no points", not an error.
        assert_eq!(
            coerce_value("g", &geo_multi(), DataValue::Int64Array(Vec::new())).unwrap(),
            DataValue::GeoArray(Vec::new())
        );
        assert_eq!(
            coerce_value("g", &geo_multi(), DataValue::Float64Array(Vec::new())).unwrap(),
            DataValue::GeoArray(Vec::new())
        );
        // ...but a non-empty numeric array is not a point list.
        assert!(coerce_value("g", &geo_multi(), DataValue::Int64Array(vec![35, 139])).is_err());
        assert!(coerce_value("g", &geo_multi(), DataValue::Text("x".into())).is_err());
        // Dimension mismatch is rejected rather than truncated.
        assert!(
            coerce_value(
                "g",
                &geo_multi(),
                DataValue::GeoEcefArray(vec![crate::data::GeoEcefPoint::new(1.0, 2.0, 3.0)])
            )
            .is_err()
        );
    }

    #[test]
    fn single_valued_geo_rejects_arrays() {
        let err = coerce_value(
            "g",
            &geo(),
            DataValue::GeoArray(vec![crate::data::GeoPoint::new(35.1, 139.0)]),
        )
        .unwrap_err();
        assert!(err.to_string().contains("multi_valued = true"), "{err}");
    }

    #[test]
    fn multi_valued_geo3d_accepts_arrays_and_wraps_singles() {
        use crate::data::GeoEcefPoint;
        let pts = vec![
            GeoEcefPoint::new(1.0, 2.0, 3.0),
            GeoEcefPoint::new(-4.0, 5.0, -6.0),
        ];
        assert_eq!(
            coerce_value("g3", &geo3d_multi(), DataValue::GeoEcefArray(pts.clone())).unwrap(),
            DataValue::GeoEcefArray(pts)
        );
        assert_eq!(
            coerce_value(
                "g3",
                &geo3d_multi(),
                DataValue::GeoEcef(GeoEcefPoint::new(1.0, 2.0, 3.0))
            )
            .unwrap(),
            DataValue::GeoEcefArray(vec![GeoEcefPoint::new(1.0, 2.0, 3.0)])
        );
        assert_eq!(
            coerce_value("g3", &geo3d_multi(), DataValue::Int64Array(Vec::new())).unwrap(),
            DataValue::GeoEcefArray(Vec::new())
        );
        assert_eq!(
            coerce_value("g3", &geo3d_multi(), DataValue::Float64Array(Vec::new())).unwrap(),
            DataValue::GeoEcefArray(Vec::new())
        );
        assert!(
            coerce_value(
                "g3",
                &geo3d_multi(),
                DataValue::Float64Array(vec![1.0, 2.0, 3.0])
            )
            .is_err()
        );
        assert!(
            coerce_value(
                "g3",
                &geo3d_multi(),
                DataValue::GeoArray(vec![crate::data::GeoPoint::new(35.1, 139.0)])
            )
            .is_err()
        );
    }

    #[test]
    fn single_valued_geo3d_rejects_arrays() {
        let err = coerce_value(
            "g3",
            &geo3d(),
            DataValue::GeoEcefArray(vec![crate::data::GeoEcefPoint::new(1.0, 2.0, 3.0)]),
        )
        .unwrap_err();
        assert!(err.to_string().contains("multi_valued = true"), "{err}");
    }

    #[test]
    fn bytes_passthrough() {
        assert_eq!(
            coerce_value("f", &bytes(), DataValue::Bytes(b"hi".to_vec(), None)).unwrap(),
            DataValue::Bytes(b"hi".to_vec(), None)
        );
        assert_eq!(
            coerce_value(
                "f",
                &bytes(),
                DataValue::Bytes(b"hi".to_vec(), Some("image/jpeg".to_string()))
            )
            .unwrap(),
            DataValue::Bytes(b"hi".to_vec(), Some("image/jpeg".to_string()))
        );
    }

    #[test]
    fn bytes_decodes_base64_text() {
        // base64("hi") == "aGk="
        assert_eq!(
            coerce_value("f", &bytes(), DataValue::Text("aGk=".to_string())).unwrap(),
            DataValue::Bytes(b"hi".to_vec(), None)
        );
    }

    #[test]
    fn bytes_rejects_invalid_base64_text() {
        assert!(
            coerce_value(
                "f",
                &bytes(),
                DataValue::Text("not valid base64!!".to_string())
            )
            .is_err()
        );
    }

    #[test]
    fn bytes_rejects_other_types() {
        assert!(coerce_value("f", &bytes(), DataValue::Int64(42)).is_err());
        assert!(coerce_value("f", &bytes(), DataValue::Bool(true)).is_err());
    }

    /// Issue #1604: a `NaN` or infinite number is rejected whatever it was
    /// coerced from, and the error names the field. The document store
    /// could not read such a value back, and an indexed `NaN` failed every
    /// commit; an `Integer` field turned it into 0 or `i64::MAX`.
    #[test]
    fn non_finite_values_are_rejected() {
        use crate::data::{GeoEcefPoint, GeoPoint};
        let nan = f64::NAN;
        let inf = f64::INFINITY;
        let point = |lat, lon| GeoPoint { lat, lon };
        let cases: Vec<(&str, FieldOption, DataValue)> = vec![
            ("Float NaN", float(), DataValue::Float64(nan)),
            ("Float inf", float(), DataValue::Float64(inf)),
            ("Float -inf", float(), DataValue::Float64(-inf)),
            ("Float text nan", float(), DataValue::Text("nan".into())),
            ("Float text inf", float(), DataValue::Text("inf".into())),
            (
                "Float text -Infinity",
                float(),
                DataValue::Text("-Infinity".into()),
            ),
            ("Float text 1e400", float(), DataValue::Text("1e400".into())),
            (
                "multi Float array",
                multi_float(),
                DataValue::Float64Array(vec![1.0, nan]),
            ),
            ("multi Float single", multi_float(), DataValue::Float64(inf)),
            (
                "multi Float text array",
                multi_float(),
                DataValue::TextArray(vec!["1".into(), "inf".into()]),
            ),
            (
                "multi Float text",
                multi_float(),
                DataValue::Text("nan".into()),
            ),
            ("Integer NaN", integer(), DataValue::Float64(nan)),
            ("Integer inf", integer(), DataValue::Float64(inf)),
            (
                "multi Integer array",
                multi_integer(),
                DataValue::Float64Array(vec![1.0, nan]),
            ),
            (
                "multi Integer single",
                multi_integer(),
                DataValue::Float64(-inf),
            ),
            ("Geo NaN lat", geo(), DataValue::Geo(point(nan, 0.0))),
            ("Geo inf lon", geo(), DataValue::Geo(point(0.0, inf))),
            (
                "multi Geo array",
                geo_multi(),
                DataValue::GeoArray(vec![point(1.0, 1.0), point(nan, 0.0)]),
            ),
            (
                "multi Geo single",
                geo_multi(),
                DataValue::Geo(point(0.0, nan)),
            ),
            (
                "Geo3d NaN z",
                geo3d(),
                DataValue::GeoEcef(GeoEcefPoint::new(0.0, 0.0, nan)),
            ),
            (
                "multi Geo3d array",
                geo3d_multi(),
                DataValue::GeoEcefArray(vec![GeoEcefPoint::new(inf, 0.0, 0.0)]),
            ),
        ];
        let mut wrong = Vec::new();
        for (name, option, value) in cases {
            let result = coerce_value("price", &option, value);
            if !matches!(
                &result,
                Err(LaurusError::InvalidArgument(m))
                    if m.contains("field 'price'") && m.contains("must be finite")
            ) {
                wrong.push(format!("{name}: {result:?}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1604: finite values coerce as before, including the largest
    /// float, `-0.0`, a fraction truncated into an `Integer` field and a
    /// float out of `i64`'s range, which saturates.
    #[test]
    fn finite_values_still_coerce() {
        use crate::data::{GeoEcefPoint, GeoPoint};
        let tokyo = DataValue::Geo(GeoPoint {
            lat: 35.0,
            lon: 139.0,
        });
        let ecef = DataValue::GeoEcef(GeoEcefPoint::new(1.0, 2.0, 3.0));
        let cases: Vec<(&str, FieldOption, DataValue, DataValue)> = vec![
            (
                "Float max",
                float(),
                DataValue::Float64(f64::MAX),
                DataValue::Float64(f64::MAX),
            ),
            (
                "Float -0.0",
                float(),
                DataValue::Float64(-0.0),
                DataValue::Float64(-0.0),
            ),
            (
                "Float text 1e308",
                float(),
                DataValue::Text("1e308".into()),
                DataValue::Float64(1e308),
            ),
            (
                "Integer 3.9",
                integer(),
                DataValue::Float64(3.9),
                DataValue::Int64(3),
            ),
            (
                "Integer 1e30",
                integer(),
                DataValue::Float64(1e30),
                DataValue::Int64(i64::MAX),
            ),
            (
                "multi Integer",
                multi_integer(),
                DataValue::Float64Array(vec![1.5, -2.5]),
                DataValue::Int64Array(vec![1, -2]),
            ),
            ("Geo", geo(), tokyo.clone(), tokyo),
            ("Geo3d", geo3d(), ecef.clone(), ecef),
        ];
        let mut wrong = Vec::new();
        for (name, option, value, want) in cases {
            let result = coerce_value("price", &option, value);
            if result.as_ref().ok() != Some(&want) {
                wrong.push(format!("{name}: {result:?}, want {want:?}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1604: `check_finite`, which the engine also runs on an
    /// undeclared field's value under the dynamic policy, rejects each
    /// variant that holds a non-finite number and passes everything else.
    #[test]
    fn check_finite_covers_every_float_variant() {
        use crate::data::{GeoEcefPoint, GeoPoint};
        let nan = f64::NAN;
        let mut wrong = Vec::new();
        for (name, value, rejected) in [
            ("Float64", DataValue::Float64(nan), true),
            (
                "Float64Array",
                DataValue::Float64Array(vec![0.0, nan]),
                true,
            ),
            ("Geo", DataValue::Geo(GeoPoint { lat: nan, lon: 0.0 }), true),
            (
                "GeoArray",
                DataValue::GeoArray(vec![GeoPoint { lat: 0.0, lon: nan }]),
                true,
            ),
            (
                "GeoEcef",
                DataValue::GeoEcef(GeoEcefPoint::new(0.0, nan, 0.0)),
                true,
            ),
            (
                "GeoEcefArray",
                DataValue::GeoEcefArray(vec![GeoEcefPoint::new(0.0, 0.0, nan)]),
                true,
            ),
            ("finite Float64", DataValue::Float64(1.5), false),
            ("Text", DataValue::Text("nan".into()), false),
            ("Vector", DataValue::Vector(vec![f32::NAN]), false),
        ] {
            let result = check_finite("price", &value);
            if result.is_err() != rejected {
                wrong.push(format!("{name}: {result:?}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Issue #1683: for a single-valued option, `coerce_stored_value`
    /// unwraps a one-element array of every kind to its element and leaves
    /// no value for an empty one, while two values still fail; a
    /// multi-valued option keeps the array.
    #[test]
    fn coerce_stored_value_unwraps_one_element_for_a_single_valued_option() {
        use crate::data::{GeoEcefPoint, GeoPoint};
        use chrono::TimeZone;

        let instant = chrono::Utc.with_ymd_and_hms(2024, 1, 1, 0, 0, 0).unwrap();
        let point = GeoPoint::new(35.1, 139.0);
        let ecef = GeoEcefPoint::new(1_234_567.0, 2_345_678.0, 3_456_789.0);
        let bytes_option = bytes();
        let cases: Vec<(&str, FieldOption, DataValue, DataValue, DataValue)> = vec![
            (
                "integer",
                integer(),
                DataValue::Int64Array(vec![7]),
                DataValue::Int64(7),
                DataValue::Int64Array(vec![7, 8]),
            ),
            (
                "float",
                float(),
                DataValue::Float64Array(vec![1.5]),
                DataValue::Float64(1.5),
                DataValue::Float64Array(vec![1.5, 2.5]),
            ),
            (
                "boolean",
                boolean(),
                DataValue::BoolArray(vec![true]),
                DataValue::Bool(true),
                DataValue::BoolArray(vec![true, false]),
            ),
            (
                "text",
                text(),
                DataValue::TextArray(vec!["a".into()]),
                DataValue::Text("a".into()),
                DataValue::TextArray(vec!["a".into(), "b".into()]),
            ),
            (
                "datetime",
                dt_single(),
                DataValue::DateTimeArray(vec![instant]),
                DataValue::DateTime(instant),
                DataValue::DateTimeArray(vec![instant, instant]),
            ),
            (
                "geo",
                geo(),
                DataValue::GeoArray(vec![point]),
                DataValue::Geo(point),
                DataValue::GeoArray(vec![point, point]),
            ),
            (
                "geo3d",
                geo3d(),
                DataValue::GeoEcefArray(vec![ecef]),
                DataValue::GeoEcef(ecef),
                DataValue::GeoEcefArray(vec![ecef, ecef]),
            ),
            (
                "bytes",
                bytes_option,
                DataValue::BytesArray(vec![(b"hi".to_vec(), None)]),
                DataValue::Bytes(b"hi".to_vec(), None),
                DataValue::BytesArray(vec![(b"hi".to_vec(), None), (b"ho".to_vec(), None)]),
            ),
        ];
        let mut wrong = Vec::new();
        for (kind, option, one, unwrapped, two) in cases {
            match coerce_stored_value("f", &option, one) {
                Ok(Some(value)) if value == unwrapped => {}
                other => wrong.push(format!("{kind}, one element: {other:?}")),
            }
            let empty = match two.clone() {
                DataValue::Int64Array(_) => DataValue::Int64Array(Vec::new()),
                DataValue::Float64Array(_) => DataValue::Float64Array(Vec::new()),
                DataValue::BoolArray(_) => DataValue::BoolArray(Vec::new()),
                DataValue::TextArray(_) => DataValue::TextArray(Vec::new()),
                DataValue::DateTimeArray(_) => DataValue::DateTimeArray(Vec::new()),
                DataValue::GeoArray(_) => DataValue::GeoArray(Vec::new()),
                DataValue::GeoEcefArray(_) => DataValue::GeoEcefArray(Vec::new()),
                DataValue::BytesArray(_) => DataValue::BytesArray(Vec::new()),
                other => panic!("not an array: {other:?}"),
            };
            match coerce_stored_value("f", &option, empty) {
                Ok(None) => {}
                other => wrong.push(format!("{kind}, empty: {other:?}")),
            }
            if let Ok(value) = coerce_stored_value("f", &option, two) {
                wrong.push(format!("{kind}, two elements: Ok({value:?})"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");

        // A multi-valued option keeps a one-element array.
        assert_eq!(
            coerce_stored_value("f", &multi_integer(), DataValue::Int64Array(vec![7])).unwrap(),
            Some(DataValue::Int64Array(vec![7]))
        );
    }

    /// Issue #1874: `coerce_for_option` returns what `coerce_value` returns,
    /// value or error, for each lexical option, single- and multi-valued,
    /// and each kind of value; a value it returns borrowed is one that
    /// `coerce_value` leaves as it is; every value `coerce_value` returns,
    /// as `Engine` hands the writer, is returned borrowed; and each option
    /// takes some value borrowed.
    #[test]
    fn coerce_for_option_returns_what_coerce_value_returns() {
        use crate::data::{GeoEcefPoint, GeoPoint};
        use crate::lexical::core::field::{BytesOption, DateTimeOption, FieldOption as Lexical};

        let options = |multi_valued: bool| -> Vec<Lexical> {
            vec![
                Lexical::Text(TextOption {
                    multi_valued,
                    ..Default::default()
                }),
                Lexical::Integer(IntegerOption {
                    multi_valued,
                    ..Default::default()
                }),
                Lexical::Float(FloatOption {
                    multi_valued,
                    ..Default::default()
                }),
                Lexical::Boolean(BooleanOption {
                    multi_valued,
                    ..Default::default()
                }),
                Lexical::DateTime(DateTimeOption {
                    multi_valued,
                    ..Default::default()
                }),
                Lexical::Geo(GeoOption {
                    multi_valued,
                    ..Default::default()
                }),
                Lexical::Geo3d(Geo3dOption {
                    multi_valued,
                    ..Default::default()
                }),
                Lexical::Bytes(BytesOption {
                    multi_valued,
                    ..Default::default()
                }),
            ]
        };
        let now = chrono::DateTime::from_timestamp(1_700_000_000, 0).unwrap();
        let geo = GeoPoint {
            lat: 35.0,
            lon: 139.0,
        };
        let ecef = GeoEcefPoint {
            x: 1.0,
            y: 2.0,
            z: 3.0,
        };
        let values = vec![
            DataValue::Null,
            DataValue::Bool(true),
            DataValue::Int64(42),
            DataValue::Float64(4.5),
            DataValue::Float64(f64::NAN),
            DataValue::Float64(f64::INFINITY),
            DataValue::Text("42".into()),
            DataValue::Text("4.5".into()),
            DataValue::Text("true".into()),
            DataValue::Text("abc".into()),
            DataValue::Text(now.to_rfc3339()),
            DataValue::Bytes(vec![1, 2], None),
            DataValue::Vector(vec![0.5]),
            DataValue::DateTime(now),
            DataValue::Geo(geo),
            DataValue::Geo(GeoPoint {
                lat: f64::NAN,
                lon: 0.0,
            }),
            DataValue::GeoEcef(ecef),
            DataValue::GeoEcef(GeoEcefPoint {
                x: 1.0,
                y: f64::NAN,
                z: 3.0,
            }),
            DataValue::Int64Array(vec![1, 2]),
            DataValue::Int64Array(vec![]),
            DataValue::Float64Array(vec![1.5]),
            DataValue::Float64Array(vec![1.5, f64::NAN]),
            DataValue::Float64Array(vec![1.5, f64::INFINITY]),
            DataValue::GeoArray(vec![geo]),
            DataValue::GeoArray(vec![
                geo,
                GeoPoint {
                    lat: 0.0,
                    lon: f64::NAN,
                },
            ]),
            DataValue::GeoEcefArray(vec![ecef]),
            DataValue::GeoEcefArray(vec![
                ecef,
                GeoEcefPoint {
                    x: f64::INFINITY,
                    y: 0.0,
                    z: 0.0,
                },
            ]),
            DataValue::DateTimeArray(vec![now]),
            DataValue::BoolArray(vec![true]),
            DataValue::TextArray(vec!["42".into()]),
            DataValue::BytesArray(vec![(vec![1], None)]),
        ];

        let mut borrowed = std::collections::BTreeSet::new();
        let mut wrong = Vec::new();
        for multi_valued in [false, true] {
            for (kind, option) in options(multi_valued).into_iter().enumerate() {
                for value in &values {
                    let got = coerce_for_option("f", &option, value);
                    let want = coerce_value(
                        "f",
                        &FieldOption::from_lexical(option.clone()),
                        value.clone(),
                    );
                    let case = format!("{option:?} with {value:?}");
                    match (&got, &want) {
                        (Ok(got), Ok(want)) => {
                            if got.as_ref() != want {
                                wrong.push(format!("{case}: {got:?}, not {want:?}"));
                            }
                            if matches!(got, Cow::Borrowed(_)) {
                                if want != value {
                                    wrong.push(format!(
                                        "{case}: borrowed, but coerce_value gives {want:?}"
                                    ));
                                }
                                borrowed.insert((kind, multi_valued));
                            }
                            // What `coerce_value` returns, as `Engine` hands
                            // the writer, takes the fast path.
                            if !matches!(
                                coerce_for_option("f", &option, want),
                                Ok(Cow::Borrowed(_))
                            ) {
                                wrong.push(format!("{case}: {want:?} is converted again"));
                            }
                        }
                        (Err(got), Err(want)) => {
                            if got.to_string() != want.to_string() {
                                wrong.push(format!("{case}: {got}, not {want}"));
                            }
                        }
                        _ => wrong.push(format!("{case}: {got:?}, not {want:?}")),
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
        assert_eq!(
            borrowed.len(),
            16,
            "options taking a value borrowed: {borrowed:?}"
        );
    }
}
