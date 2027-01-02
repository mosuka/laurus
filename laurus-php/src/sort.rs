//! `SortBy`, what a search orders its results by, and `DistanceFrom`, the
//! distance it returns with each of them (Issue #2143).

use ext_php_rs::convert::FromZval;
use ext_php_rs::prelude::*;
use ext_php_rs::types::{ZendClassObject, Zval};
use laurus::{DataValue, DistanceCenter, DistanceFrom, SortField, SortOrder};

use crate::convert::{data_value_to_zval, type_error, zval_to_data_value};
use crate::errors::{laurus_err, with_context};

/// Order the results by the value of a field, or by the distance of its
/// points from a center, instead of by score (`Laurus\SortBy`, Issue #2143).
///
/// Without a `center`, `field` is `"_id"` or a stored field, and a document
/// without a value comes last in both orders. With one, it is
/// a stored Geo or Geo3d field: `getDistance()` of each result then returns
/// its distance, a document with several points counts with the closest, and a
/// document without a point comes last in both orders.
///
/// A search with a vector query cannot be sorted: its results are ordered by
/// score.
///
/// ## Example
///
/// ```php
/// $nearest = new Laurus\SortBy("location", center: ["lat" => 35.6812, "lon" => 139.7671]);
/// $results = $index->search("category:cafe", sortBy: $nearest)->getResults();
///
/// $newest = new Laurus\SortBy("year", order: "desc");
/// ```
#[php_class]
#[php(name = "Laurus\\SortBy")]
pub struct PhpSortBy {
    field: String,
    order: SortOrder,
    center: Option<DistanceCenter>,
}

#[php_impl]
impl PhpSortBy {
    /// Create a sort.
    ///
    /// # Arguments
    ///
    /// * `field` - The field to sort by. It is checked when searching.
    /// * `order` - `"asc"` (the default; the nearest first with a `center`)
    ///   or `"desc"`, in any case.
    /// * `center` - The point the distances are from, as a document has it:
    ///   an array with the keys `'lat'` and `'lon'` for a Geo field, or
    ///   `'x'`, `'y'` and `'z'` for a Geo3d one.
    ///
    /// # Errors
    ///
    /// Throws `\ValueError` if `order` is neither or a point of `center` is
    /// out of range, and `\TypeError` if `center` is not an array with those
    /// keys or a coordinate is not a float.
    pub fn __construct(
        field: String,
        order: Option<String>,
        center: Option<&Zval>,
    ) -> PhpResult<Self> {
        Ok(Self {
            field,
            order: match order {
                Some(order) => order.parse().map_err(laurus_err)?,
                None => SortOrder::Asc,
            },
            center: center
                .filter(|zv| !zv.is_null())
                .map(center_from_zval)
                .transpose()?,
        })
    }

    /// Return the field to sort by.
    pub fn get_field(&self) -> String {
        self.field.clone()
    }

    /// Return `"asc"` or `"desc"`.
    pub fn get_order(&self) -> String {
        self.order.as_str().to_string()
    }

    /// Return the point the distances are from, or null.
    pub fn get_center(&self) -> PhpResult<Zval> {
        match self.center {
            Some(center) => center_to_zval(center),
            None => {
                let mut zv = Zval::new();
                zv.set_null();
                Ok(zv)
            }
        }
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        let center = self.center.map_or("null".to_string(), center_text);
        format!(
            "SortBy(field='{}', order='{}', center={center})",
            self.field,
            self.order.as_str()
        )
    }
}

impl PhpSortBy {
    /// What the engine sorts by.
    fn to_core(&self) -> SortField {
        let (field, order) = (self.field.clone(), self.order);
        match self.center {
            Some(center) => SortField::Distance {
                field,
                center,
                order,
            },
            None => SortField::Field { name: field, order },
        }
    }
}

/// Return with each result the distance in meters of a field's points from a
/// center (`Laurus\DistanceFrom`, Issue #2143).
///
/// It works with any search, also one with a vector query, and does not order
/// the results: `SortBy` with a `center` orders them, and returns the
/// distance without this. A document with several points counts with the
/// closest.
///
/// ## Example
///
/// ```php
/// $fromTokyo = new Laurus\DistanceFrom("location", ["lat" => 35.6812, "lon" => 139.7671]);
/// $results = $index->search("category:cafe", distance: $fromTokyo)->getResults();
/// ```
#[php_class]
#[php(name = "Laurus\\DistanceFrom")]
pub struct PhpDistanceFrom {
    distance: DistanceFrom,
}

#[php_impl]
impl PhpDistanceFrom {
    /// Create the distance to return.
    ///
    /// # Arguments
    ///
    /// * `field` - A stored Geo or Geo3d field. It is checked when searching.
    /// * `center` - The point the distances are from, as for `SortBy`.
    ///
    /// # Errors
    ///
    /// Throws the exceptions `SortBy` throws for a `center`.
    pub fn __construct(field: String, center: &Zval) -> PhpResult<Self> {
        Ok(Self {
            distance: DistanceFrom::new(field, center_from_zval(center)?),
        })
    }

    /// Return the field whose points are measured.
    pub fn get_field(&self) -> String {
        self.distance.field.clone()
    }

    /// Return the point the distances are from.
    pub fn get_center(&self) -> PhpResult<Zval> {
        center_to_zval(self.distance.center)
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        format!(
            "DistanceFrom(field='{}', center={})",
            self.distance.field,
            center_text(self.distance.center)
        )
    }
}

/// Convert a PHP `$sortBy` argument into the [`SortField`] the engine sorts
/// by.
///
/// # Errors
///
/// Throws `\TypeError` if `sort_by` is not a `Laurus\SortBy`.
pub fn parse_sort_by_option(sort_by: Option<&Zval>) -> PhpResult<Option<SortField>> {
    let Some(sort_by) = sort_by.filter(|zv| !zv.is_null()) else {
        return Ok(None);
    };
    <&ZendClassObject<PhpSortBy>>::from_zval(sort_by)
        .map(|sort_by| Some(sort_by.to_core()))
        .ok_or_else(|| type_error("sortBy must be a Laurus\\SortBy"))
}

/// Convert a PHP `$distance` argument into [`DistanceFrom`].
///
/// # Errors
///
/// Throws `\TypeError` if `distance` is not a `Laurus\DistanceFrom`.
pub fn parse_distance_option(distance: Option<&Zval>) -> PhpResult<Option<DistanceFrom>> {
    let Some(distance) = distance.filter(|zv| !zv.is_null()) else {
        return Ok(None);
    };
    <&ZendClassObject<PhpDistanceFrom>>::from_zval(distance)
        .map(|distance| Some(distance.distance.clone()))
        .ok_or_else(|| type_error("distance must be a Laurus\\DistanceFrom"))
}

/// Read a `center`, an array, as a document's point is read, so that it takes
/// the same keys and the same range.
fn center_from_zval(center: &Zval) -> PhpResult<DistanceCenter> {
    if center.is_array() {
        match zval_to_data_value(center).map_err(|e| with_context(e, "center"))? {
            DataValue::Geo(point) => return Ok(point.into()),
            DataValue::GeoEcef(point) => return Ok(point.into()),
            _ => {}
        }
    }
    Err(type_error(
        "center must be an array with the keys 'lat' and 'lon' for a Geo field, or 'x', 'y' and \
         'z' for a Geo3d field",
    ))
}

fn center_to_zval(center: DistanceCenter) -> PhpResult<Zval> {
    data_value_to_zval(&match center {
        DistanceCenter::Geo(point) => DataValue::Geo(point),
        DistanceCenter::Geo3d(point) => DataValue::GeoEcef(point),
    })
}

/// A center as `__toString` shows it.
fn center_text(center: DistanceCenter) -> String {
    match center {
        DistanceCenter::Geo(p) => format!("[lat={}, lon={}]", p.lat, p.lon),
        DistanceCenter::Geo3d(p) => format!("[x={}, y={}, z={}]", p.x, p.y, p.z),
    }
}
