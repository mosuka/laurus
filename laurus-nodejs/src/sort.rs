//! The `sortBy` options, what a search orders its results by, and the
//! `distance` options, the distance it returns with each of them (Issue
//! #2143).

use laurus::lexical::GeoPoint;
use laurus::{DistanceCenter, DistanceFrom, GeoEcefPoint, SortField, SortOrder};
use napi::bindgen_prelude::*;
use napi_derive::napi;

use crate::option_keys::{Checked, OptionKeys};

/// Order the search results by the value of a field, or by the distance of
/// its points from a center, instead of by score (Issue #2143), e.g.
/// `{ field: "location", center: { lat: 35.68, lon: 139.77 } }` or
/// `{ field: "year", order: "desc" }`. A document without a value of the
/// field comes last in both orders.
///
/// With a `center`, each result has its `distance`, a document with several
/// points counts with the closest, and a document without a point comes last
/// in both orders. A search with a vector query cannot be sorted: its results
/// are ordered by score.
#[napi(object, object_to_js = false)]
pub struct JsSortByOptions {
    /// Without a `center`, `_id` or a stored field; with one, a stored Geo
    /// or Geo3d field.
    pub field: String,
    /// `"asc"` (the default; the nearest first with a `center`) or `"desc"`.
    #[napi(ts_type = "'asc' | 'desc' | null")]
    pub order: Option<String>,
    /// The point the distances are from.
    #[napi(ts_type = "JsDistanceCenter | null")]
    pub center: Option<Checked<JsDistanceCenter>>,
}

impl OptionKeys for JsSortByOptions {
    const NAME: Option<&'static str> = Some("sortBy");
    const KEYS: &'static [&'static str] = &["field", "order", "center"];
}

/// Return with each search result the distance in meters of a field's points
/// from a center (Issue #2143), e.g.
/// `{ field: "location", center: { lat: 35.68, lon: 139.77 } }`.
///
/// It does not order the results: `sortBy` with a `center` orders them, and
/// returns the distance without this. A document with several points counts
/// with the closest.
#[napi(object, object_to_js = false)]
pub struct JsDistanceFromOptions {
    /// A stored Geo or Geo3d field.
    pub field: String,
    /// The point the distances are from.
    #[napi(ts_type = "JsDistanceCenter")]
    pub center: Checked<JsDistanceCenter>,
}

impl OptionKeys for JsDistanceFromOptions {
    const NAME: Option<&'static str> = Some("distance");
    const KEYS: &'static [&'static str] = &["field", "center"];
}

/// The point distances are measured from, as a document has it:
/// `{ lat, lon }` in degrees for a Geo field, or `{ x, y, z }` in meters for
/// a Geo3d one.
#[napi(object, object_to_js = false)]
pub struct JsDistanceCenter {
    /// The latitude in degrees, from -90 to 90.
    #[napi(ts_type = "number | null")]
    pub lat: Option<f64>,
    /// The longitude in degrees, from -180 to 180.
    #[napi(ts_type = "number | null")]
    pub lon: Option<f64>,
    /// The ECEF X coordinate in meters.
    #[napi(ts_type = "number | null")]
    pub x: Option<f64>,
    /// The ECEF Y coordinate in meters.
    #[napi(ts_type = "number | null")]
    pub y: Option<f64>,
    /// The ECEF Z coordinate in meters.
    #[napi(ts_type = "number | null")]
    pub z: Option<f64>,
}

impl OptionKeys for JsDistanceCenter {
    const NAME: Option<&'static str> = Some("center");
    const KEYS: &'static [&'static str] = &["lat", "lon", "x", "y", "z"];
}

/// Convert [`JsSortByOptions`] into the core [`SortField`]. Only the shape is
/// checked here; the engine checks the field and the center's range when
/// searching.
///
/// # Arguments
///
/// * `options` - The sort options.
/// * `context` - The method the options were passed to, such as
///   `Index.search`, which starts an error message.
///
/// # Errors
///
/// Returns an `InvalidArg` error if `order` is neither `"asc"` nor `"desc"`,
/// in any case, or if `center` has a key it does not take or has neither
/// `lat` and `lon` nor `x`, `y` and `z`, and an `ObjectExpected` error if it
/// is not an object.
pub fn js_sort_by_options_to_core(options: &JsSortByOptions, context: &str) -> Result<SortField> {
    let order = match &options.order {
        Some(name) => name.parse().map_err(|_| {
            Error::new(
                Status::InvalidArg,
                format!("{context}: sortBy.order must be \"asc\" or \"desc\", got {name:?}"),
            )
        })?,
        None => SortOrder::Asc,
    };
    let field = options.field.clone();
    Ok(match &options.center {
        Some(center) => SortField::Distance {
            field,
            center: js_center_to_core(center, context, "sortBy")?,
            order,
        },
        None => SortField::Field { name: field, order },
    })
}

/// Convert [`JsDistanceFromOptions`] into the core [`DistanceFrom`], checked
/// as [`js_sort_by_options_to_core`] checks a center.
///
/// # Errors
///
/// Returns the errors [`js_sort_by_options_to_core`] returns for a `center`.
pub fn js_distance_from_options_to_core(
    options: &JsDistanceFromOptions,
    context: &str,
) -> Result<DistanceFrom> {
    Ok(DistanceFrom::new(
        options.field.clone(),
        js_center_to_core(&options.center, context, "distance")?,
    ))
}

/// Convert the `center` of the options `what`.
fn js_center_to_core(
    center: &Checked<JsDistanceCenter>,
    context: &str,
    what: &str,
) -> Result<DistanceCenter> {
    let &JsDistanceCenter { lat, lon, x, y, z } = center.get(context)?;
    match (lat, lon, x, y, z) {
        // Not `GeoPoint::new`, which asserts the range the engine checks.
        (Some(lat), Some(lon), None, None, None) => Ok(GeoPoint { lat, lon }.into()),
        (None, None, Some(x), Some(y), Some(z)) => Ok(GeoEcefPoint { x, y, z }.into()),
        _ => Err(Error::new(
            Status::InvalidArg,
            format!(
                "{context}: {what}.center must be {{ lat, lon }} for a Geo field or \
                 {{ x, y, z }} for a Geo3d field"
            ),
        )),
    }
}
