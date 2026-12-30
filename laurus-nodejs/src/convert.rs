//! Conversions between serde_json values and Laurus types, and of the
//! numbers passed to integer parameters.
//!
//! napi-rs v3 with `serde-json` feature automatically converts `serde_json::Value`
//! to/from JS values, so we work at the serde_json level.

use chrono::DateTime;
use laurus::{DataValue, Document, TrackTotalHits};
use napi::Status;
use serde_json::Value;

/// Convert a number passed to an unsigned integer parameter to a `u32`.
///
/// Such a parameter was a `u32`, which napi-rs reads with
/// `napi_get_value_uint32`: it keeps the low 32 bits of the number without
/// an error, so `-1` became 4294967295, `1.5` became 1, 4294967296 became
/// 0, and `NaN` and the infinities became 0 (Issue #1612). The parameter is
/// now a number, checked here.
///
/// `value.fract() == 0.0` rejects a fraction, and `NaN` and the infinities
/// as well, whose `fract()` is `NaN`; the range rejects the rest. `-0` is
/// taken as 0.
///
/// # Arguments
///
/// * `context` - The method, or the class for a constructor, such as
///   `Schema.addHnswField`, which starts the error message.
/// * `name` - The parameter's JavaScript name, such as `efConstruction`,
///   or an option field's path, such as `highlight.fragmentSize`.
/// * `value` - The number passed.
///
/// # Errors
///
/// Returns an `InvalidArg` error such as
/// `Schema.addHnswField: m must be an integer from 0 to 4294967295, got -1`
/// unless `value` is an integer from 0 to 4294967295.
pub fn unsigned_param(context: &str, name: &str, value: f64) -> napi::Result<u32> {
    if value.fract() == 0.0 && (0.0..=f64::from(u32::MAX)).contains(&value) {
        Ok(value as u32)
    } else {
        Err(napi::Error::new(
            Status::InvalidArg,
            format!(
                "{context}: {name} must be an integer from 0 to {}, got {}",
                u32::MAX,
                js_number(value)
            ),
        ))
    }
}

/// [`unsigned_param`] for an optional parameter or option field: `None`
/// (omitted, `undefined` or `null`) stays `None`.
///
/// # Errors
///
/// Returns the `InvalidArg` error of [`unsigned_param`].
pub fn optional_unsigned_param(
    context: &str,
    name: &str,
    value: Option<f64>,
) -> napi::Result<Option<u32>> {
    value.map(|v| unsigned_param(context, name, v)).transpose()
}

/// Convert a number of bytes passed to a parameter to a `usize`.
///
/// [`unsigned_param`] stops at 4 GiB. This one takes every integer that a
/// JavaScript number holds exactly, up to `Number.MAX_SAFE_INTEGER`, as far
/// as a `usize` holds it.
///
/// # Arguments
///
/// * `context` - The class, which starts the error message.
/// * `name` - The parameter's JavaScript name.
/// * `value` - The number passed.
///
/// # Errors
///
/// Returns an `InvalidArg` error such as
/// `QueryCacheLimits: maxCacheMemory must be an integer from 0 to
/// 9007199254740991, got -1` for any other value.
pub fn byte_count_param(context: &str, name: &str, value: f64) -> napi::Result<usize> {
    const MAX_SAFE_INTEGER: u64 = (1 << 53) - 1;
    let max = MAX_SAFE_INTEGER.min(usize::MAX as u64);
    if value.fract() == 0.0 && (0.0..=max as f64).contains(&value) {
        Ok(value as usize)
    } else {
        Err(napi::Error::new(
            Status::InvalidArg,
            format!(
                "{context}: {name} must be an integer from 0 to {max}, got {}",
                js_number(value)
            ),
        ))
    }
}

/// Read a `trackTotalHits` argument or option as the HTTP gateway reads
/// `"track_total_hits"` (Issue #1472): an integer from 0 to 4294967295
/// counts exactly up to it, `true` counts every match, and `false`, `null`
/// or `undefined` (`None`) counts nothing.
///
/// The range is that of every integer parameter ([`unsigned_param`], Issue
/// #1612); `true` counts past it. A 0 is passed on: the engine rejects it.
/// The value is taken as JSON so that a value of another type gets this
/// error, naming the parameter; napi-rs itself rejects `NaN` and the
/// infinities, which JSON cannot hold, with an `InvalidArg` error of its
/// own.
///
/// # Arguments
///
/// * `context` - The method, or `SearchRequest`, which starts the error
///   message.
/// * `value` - The value passed.
///
/// # Errors
///
/// Returns an `InvalidArg` error such as
/// `Index.search: trackTotalHits must be true, false or an integer from 0 to 4294967295, got "1000"`
/// for any other value.
pub fn track_total_hits_param(
    context: &str,
    value: Option<&Value>,
) -> napi::Result<TrackTotalHits> {
    let invalid = |got: String| {
        napi::Error::new(
            Status::InvalidArg,
            format!(
                "{context}: trackTotalHits must be true, false or an integer from 0 to {}, got {got}",
                u32::MAX
            ),
        )
    };
    match value {
        None | Some(Value::Null) | Some(Value::Bool(false)) => Ok(TrackTotalHits::Disabled),
        Some(Value::Bool(true)) => Ok(TrackTotalHits::Exact),
        // A number is written as the other integer parameters write it.
        Some(Value::Number(n)) => {
            let number = n.as_f64().unwrap_or(f64::NAN);
            unsigned_param(context, "trackTotalHits", number)
                .map(|n| TrackTotalHits::UpTo(u64::from(n)))
                .map_err(|_| invalid(js_number(number)))
        }
        Some(other) => Err(invalid(other.to_string())),
    }
}

/// Write a number as JavaScript writes `NaN`, `Infinity` and `-Infinity`,
/// where Rust writes `NaN`, `inf` and `-inf`. Other numbers are written by
/// Rust, which writes a large integer in full (`1e21` as 22 digits).
fn js_number(value: f64) -> String {
    if value == f64::INFINITY {
        "Infinity".to_string()
    } else if value == f64::NEG_INFINITY {
        "-Infinity".to_string()
    } else {
        value.to_string()
    }
}

/// Convert a `serde_json::Value` (object) to a [`Document`].
///
/// The input must be a JSON object whose keys are field names.
///
/// # Arguments
///
/// * `value` - A JSON object value.
///
/// # Returns
///
/// A [`Document`] with fields populated from the JSON object.
///
/// # Errors
///
/// Returns an `InvalidArg` error, a caller's mistake, if `value` is not an
/// object or one of its values cannot be converted (see
/// [`json_to_data_value`]); it was `GenericFailure` (Issue #1630).
pub fn json_to_document(value: &Value) -> napi::Result<Document> {
    let obj = value
        .as_object()
        .ok_or_else(|| napi::Error::new(Status::InvalidArg, "Document must be a JSON object"))?;

    let mut builder = Document::builder();
    for (field, val) in obj {
        let dv = json_to_data_value(val)?;
        builder = builder.add_field(field, dv);
    }
    Ok(builder.build())
}

/// Convert a `serde_json::Value` to a [`DataValue`].
///
/// Type mapping:
/// - `null`                  -> `DataValue::Null`
/// - `bool`                  -> `DataValue::Bool`
/// - `number` (integer)      -> `DataValue::Int64`
/// - `number` (float)        -> `DataValue::Float64`
/// - `string`                -> `DataValue::Text` (or `DateTime` if ISO8601)
/// - `array` of integers     -> `DataValue::Int64Array`
/// - `array` of numbers      -> `DataValue::Float64Array` (vector fields
///   cast either array to `Vector` downstream; an empty array is an empty `Int64Array`)
/// - `array` of `{ "lat", "lon" }` -> `DataValue::GeoArray` (multi-valued geo, #1174)
/// - `array` of `{ "x", "y", "z" }` -> `DataValue::GeoEcefArray`
/// - `array` of number arrays -> `DataValue::VectorArray` (multi-vector field token
///   vectors, #1351)
/// - `array` of RFC 3339 strings -> `DataValue::DateTimeArray` (multi-valued datetime, #1184)
/// - `array` of booleans     -> `DataValue::BoolArray` (multi-valued boolean, #1180)
/// - `array` of other strings -> `DataValue::TextArray` (multi-valued text, #1175); on a
///   multi-valued `Bytes` field the schema-aware coercion further base64-decodes each
///   element into a `DataValue::BytesArray` (#1176) — this function still returns
///   `TextArray`, the same as the scalar `Bytes` case (see `DataValue::Bytes` doc)
/// - `{ "lat", "lon" }`      -> `DataValue::Geo`
/// - `{ "x", "y", "z" }`     -> `DataValue::GeoEcef` (3D ECEF Cartesian, meters)
///
/// # Arguments
///
/// * `value` - A JSON value.
///
/// # Returns
///
/// The corresponding [`DataValue`].
pub fn json_to_data_value(value: &Value) -> napi::Result<DataValue> {
    match value {
        Value::Null => Ok(DataValue::Null),
        Value::Bool(b) => Ok(DataValue::Bool(*b)),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(DataValue::Int64(i))
            } else if let Some(f) = n.as_f64() {
                Ok(DataValue::Float64(f))
            } else {
                Err(napi::Error::new(Status::InvalidArg, "Invalid number value"))
            }
        }
        Value::String(s) => {
            // Try parsing as DateTime
            if let Ok(dt) = s.parse::<DateTime<chrono::Utc>>() {
                return Ok(DataValue::DateTime(dt));
            }
            Ok(DataValue::Text(s.clone()))
        }
        Value::Array(arr) => {
            // Non-empty arrays go through the same inference the server
            // gateway and CLI already use (`laurus::infer_from_json`):
            // all-integer -> `Int64Array`, otherwise numeric -> `Float64Array`,
            // all geo objects -> `GeoArray` / `GeoEcefArray` (#1174),
            // non-numeric elements -> error. The core's schema-aware
            // `coerce_value` then routes the result — vector fields cast it
            // to `Vector`, multi-valued numeric fields keep it, single-valued
            // fields reject it (#1178). Emitting `Vector` here unconditionally
            // made multi-valued numeric fields unreachable from this binding.
            // An empty array becomes an empty `Int64Array`: `coerce_to_vector`
            // casts it to the same empty `Vector` as before, while multi-valued
            // numeric fields — which reject `Vector` outright — now accept it.
            if arr.is_empty() {
                return Ok(DataValue::Int64Array(Vec::new()));
            }
            match laurus::infer_from_json(value)
                .map_err(|e| napi::Error::new(Status::InvalidArg, e.to_string()))?
            {
                laurus::InferredValue::Inferred {
                    value: inferred, ..
                } => Ok(inferred),
                laurus::InferredValue::Skip => Ok(DataValue::Vector(Vec::new())),
            }
        }
        Value::Object(obj) => {
            // Check for geo { lat, lon }
            if let (Some(lat), Some(lon)) = (
                obj.get("lat").and_then(|v| v.as_f64()),
                obj.get("lon").and_then(|v| v.as_f64()),
            ) {
                let point = laurus::lexical::GeoPoint::try_new(lat, lon).map_err(|e| {
                    napi::Error::new(Status::InvalidArg, format!("invalid geo point: {e}"))
                })?;
                return Ok(DataValue::Geo(point));
            }
            // Check for geo3d { x, y, z } (must come after the 2D Geo check
            // so existing { lat, lon } semantics are preserved).
            if let (Some(x), Some(y), Some(z)) = (
                obj.get("x").and_then(|v| v.as_f64()),
                obj.get("y").and_then(|v| v.as_f64()),
                obj.get("z").and_then(|v| v.as_f64()),
            ) {
                return Ok(DataValue::GeoEcef(laurus::GeoEcefPoint::new(x, y, z)));
            }
            Err(napi::Error::new(
                Status::InvalidArg,
                "Cannot convert JSON object to DataValue: expected { lat, lon } or { x, y, z }",
            ))
        }
    }
}

/// Convert a [`Document`] to a `serde_json::Value`.
///
/// # Arguments
///
/// * `doc` - The document to convert.
///
/// # Returns
///
/// A JSON object with fields from the document.
pub fn document_to_json(doc: &Document) -> Value {
    let mut map = serde_json::Map::new();
    for (field, value) in &doc.fields {
        map.insert(field.clone(), data_value_to_json(value));
    }
    Value::Object(map)
}

/// Convert a [`DataValue`] to a `serde_json::Value`.
///
/// # Arguments
///
/// * `value` - The data value to convert.
///
/// # Returns
///
/// The corresponding JSON value.
pub fn data_value_to_json(value: &DataValue) -> Value {
    match value {
        DataValue::Null => Value::Null,
        DataValue::Bool(b) => Value::Bool(*b),
        DataValue::Int64(i) => serde_json::json!(*i),
        DataValue::Float64(f) => serde_json::json!(*f),
        DataValue::Text(s) => Value::String(s.clone()),
        DataValue::Bytes(b, _) => {
            Value::Array(b.iter().map(|byte| serde_json::json!(*byte)).collect())
        }
        DataValue::Vector(v) => Value::Array(v.iter().map(|f| serde_json::json!(*f)).collect()),
        DataValue::DateTime(dt) => Value::String(dt.to_rfc3339()),
        DataValue::Geo(p) => {
            serde_json::json!({ "lat": p.lat, "lon": p.lon })
        }
        DataValue::GeoEcef(p) => {
            serde_json::json!({ "x": p.x, "y": p.y, "z": p.z })
        }
        DataValue::Int64Array(arr) => {
            Value::Array(arr.iter().map(|v| serde_json::json!(*v)).collect())
        }
        DataValue::Float64Array(arr) => {
            Value::Array(arr.iter().map(|v| serde_json::json!(*v)).collect())
        }
        // Arrays of the same objects the single-valued arms produce, so the
        // output feeds back into `json_to_data_value` unchanged.
        DataValue::GeoArray(arr) => Value::Array(
            arr.iter()
                .map(|p| serde_json::json!({ "lat": p.lat, "lon": p.lon }))
                .collect(),
        ),
        DataValue::GeoEcefArray(arr) => Value::Array(
            arr.iter()
                .map(|p| serde_json::json!({ "x": p.x, "y": p.y, "z": p.z }))
                .collect(),
        ),
        // RFC 3339 strings, which `infer_from_json` reads back as a
        // multi-valued datetime (#1184).
        DataValue::DateTimeArray(arr) => Value::Array(
            arr.iter()
                .map(|dt| Value::String(dt.to_rfc3339()))
                .collect(),
        ),
        // JSON booleans, which `infer_from_json` reads back as a
        // multi-valued boolean (#1180).
        DataValue::BoolArray(arr) => Value::Array(arr.iter().map(|b| Value::Bool(*b)).collect()),
        // JSON strings, which `infer_from_json` reads back as a multi-valued
        // text field (#1175) — or a datetime array if every element is RFC 3339.
        DataValue::TextArray(arr) => {
            Value::Array(arr.iter().map(|s| Value::String(s.clone())).collect())
        }
        // Each element rendered the same way the scalar `Bytes` arm above
        // renders it (mime dropped; #1176). Not expected to round-trip back
        // into a `BytesArray` through `json_to_data_value` — same
        // intentional asymmetry as the scalar case, which also renders as a
        // byte-integer array but only accepts base64 text as input.
        DataValue::BytesArray(arr) => Value::Array(
            arr.iter()
                .map(|(data, _mime)| {
                    Value::Array(data.iter().map(|b| serde_json::json!(*b)).collect())
                })
                .collect(),
        ),
        // Nested number arrays, which `infer_from_json` reads back as a
        // MultiVector value (#1177).
        DataValue::VectorArray(arr) => serde_json::json!(arr),
    }
}
