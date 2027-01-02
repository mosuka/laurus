//! Reading the `sortBy` options, what a search orders its results by, and
//! the `distance` options, the distance it returns with each of them (Issue
//! #2143).

use laurus::lexical::GeoPoint;
use laurus::{DistanceCenter, DistanceFrom, GeoEcefPoint, SortField, SortOrder};
use serde::Deserialize;
use wasm_bindgen::{JsCast, JsValue};

use crate::convert::{own_keys_only, reject_unknown_keys};

/// JS-facing shape of a [`SortField`], deserialized via `serde_wasm_bindgen`
/// from a plain JS object, e.g.
/// `{ field: "location", center: { lat: 35.68, lon: 139.77 } }` or
/// `{ field: "year", order: "desc" }`.
#[derive(Deserialize)]
struct WasmSortByOptions {
    field: String,
    order: Option<String>,
    center: Option<WasmDistanceCenter>,
}

/// The keys of [`WasmSortByOptions`].
const SORT_BY_KEYS: &[&str] = &["field", "order", "center"];

/// JS-facing shape of a [`DistanceFrom`], read as [`WasmSortByOptions`] is.
#[derive(Deserialize)]
struct WasmDistanceFromOptions {
    field: String,
    center: WasmDistanceCenter,
}

/// The keys of [`WasmDistanceFromOptions`].
const DISTANCE_KEYS: &[&str] = &["field", "center"];

/// The point distances are measured from, as a document has it:
/// `{ lat, lon }` for a Geo field or `{ x, y, z }` for a Geo3d one.
#[derive(Deserialize)]
struct WasmDistanceCenter {
    lat: Option<f64>,
    lon: Option<f64>,
    x: Option<f64>,
    y: Option<f64>,
    z: Option<f64>,
}

/// The keys of [`WasmDistanceCenter`].
const CENTER_KEYS: &[&str] = &["lat", "lon", "x", "y", "z"];

impl WasmDistanceCenter {
    /// The point of the `center` of the options `what`.
    fn to_core(&self, context: &str, what: &str) -> Result<DistanceCenter, JsValue> {
        match (self.lat, self.lon, self.x, self.y, self.z) {
            // Not `GeoPoint::new`, which asserts the range the engine checks.
            (Some(lat), Some(lon), None, None, None) => Ok(GeoPoint { lat, lon }.into()),
            (None, None, Some(x), Some(y), Some(z)) => Ok(GeoEcefPoint { x, y, z }.into()),
            _ => Err(JsValue::from_str(&format!(
                "{context}: {what}.center must be {{ lat, lon }} for a Geo field or \
                 {{ x, y, z }} for a Geo3d field"
            ))),
        }
    }
}

/// Parse an optional sort JS object into a [`SortField`]. Only the shape is
/// checked here; the engine checks the field and the center's range when
/// searching. `None` (no object passed) means "order by score".
///
/// # Arguments
///
/// * `options` - The sort options object.
/// * `context` - The method the options were passed to, such as
///   `Index.search`, which starts an error message.
///
/// # Errors
///
/// Returns an error string if the object or its `center` has a key it does
/// not take or does not have the shape above, if `order` is neither `"asc"`
/// nor `"desc"`, in any case, or if `center` has neither `lat` and `lon` nor
/// `x`, `y` and `z`.
pub fn parse_sort_by_options(
    options: Option<js_sys::Object>,
    context: &str,
) -> Result<Option<SortField>, JsValue> {
    let Some(options) = options else {
        return Ok(None);
    };
    let options = own_options(&options, SORT_BY_KEYS, context, "sortBy")?;
    let parsed: WasmSortByOptions = serde_wasm_bindgen::from_value(options)
        .map_err(|e| JsValue::from_str(&format!("Invalid sortBy options: {e}")))?;
    let order = match &parsed.order {
        Some(name) => name.parse().map_err(|_| {
            JsValue::from_str(&format!(
                "{context}: sortBy.order must be \"asc\" or \"desc\", got {name:?}"
            ))
        })?,
        None => SortOrder::Asc,
    };
    let field = parsed.field;
    Ok(Some(match &parsed.center {
        Some(center) => SortField::Distance {
            field,
            center: center.to_core(context, "sortBy")?,
            order,
        },
        None => SortField::Field { name: field, order },
    }))
}

/// Parse an optional distance JS object into a [`DistanceFrom`], checked as
/// [`parse_sort_by_options`] checks its object. `None` (no object passed)
/// means "return no distance".
///
/// # Errors
///
/// Returns the errors [`parse_sort_by_options`] returns for a `center`.
pub fn parse_distance_options(
    options: Option<js_sys::Object>,
    context: &str,
) -> Result<Option<DistanceFrom>, JsValue> {
    let Some(options) = options else {
        return Ok(None);
    };
    let options = own_options(&options, DISTANCE_KEYS, context, "distance")?;
    let parsed: WasmDistanceFromOptions = serde_wasm_bindgen::from_value(options)
        .map_err(|e| JsValue::from_str(&format!("Invalid distance options: {e}")))?;
    let center = parsed.center.to_core(context, "distance")?;
    Ok(Some(DistanceFrom::new(parsed.field, center)))
}

/// A copy of the options object `what`, and of its `center`, with their own
/// keys only (Issue #2016), refusing a key they do not take.
fn own_options(
    options: &js_sys::Object,
    keys: &[&str],
    context: &str,
    what: &str,
) -> Result<JsValue, JsValue> {
    let options = own_keys_only(options)?;
    reject_unknown_keys(options.unchecked_ref(), keys, context, Some(what))?;
    // `Reflect.get` throws on a value that is not an object, which is left to
    // the struct it is read into, so that the error names its type.
    if options.is_object() {
        let key = JsValue::from_str("center");
        let center = own_keys_only(&js_sys::Reflect::get(&options, &key)?)?;
        if center.is_object() {
            js_sys::Reflect::set(&options, &key, &center)?;
        }
        let what = format!("{what}.center");
        reject_unknown_keys(center.unchecked_ref(), CENTER_KEYS, context, Some(&what))?;
    }
    Ok(options)
}

#[cfg(test)]
mod tests {
    use wasm_bindgen_test::wasm_bindgen_test;

    use super::*;
    use crate::convert::serde_keys_testing::keys_of;

    /// Each list of keys an options object takes is its struct's keys, so
    /// that a field added to a struct is not refused as unknown (Issue
    /// #1969).
    #[wasm_bindgen_test]
    fn each_list_of_keys_is_its_struct_keys() {
        assert_eq!(keys_of::<WasmSortByOptions>(), SORT_BY_KEYS);
        assert_eq!(keys_of::<WasmDistanceFromOptions>(), DISTANCE_KEYS);
        assert_eq!(keys_of::<WasmDistanceCenter>(), CENTER_KEYS);
    }
}
