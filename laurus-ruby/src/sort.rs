//! `SortBy`, what a search orders its results by, and `DistanceFrom`, the
//! distance it returns with each of them (Issue #2143).

use laurus::{DataValue, DistanceCenter, DistanceFrom, SortField, SortOrder};
use magnus::prelude::*;
use magnus::scan_args::{get_kwargs, scan_args};
use magnus::{Error, RHash, RModule, Ruby, TryConvert, Value};

use crate::convert::{data_value_to_rb, rb_to_data_value};
use crate::errors::{laurus_err, with_context};

/// Order the results by the value of a field, or by the distance of its
/// points from a center, instead of by score (`Laurus::SortBy`, Issue #2143).
///
/// Without a `center:`, `field` is `"_id"` or a stored field, and a document
/// without a value comes last in both orders. With one, it is
/// a stored Geo or Geo3d field: each result then has its `distance`, a
/// document with several points counts with the closest, and a document
/// without a point comes last in both orders.
///
/// A search with a vector query cannot be sorted: its results are ordered by
/// score.
///
/// ## Example
///
/// ```ruby
/// tokyo = { "lat" => 35.6812, "lon" => 139.7671 }
/// nearest = Laurus::SortBy.new("location", center: tokyo)
/// index.search("category:cafe", sort_by: nearest).results.each { |r| puts r.distance }
///
/// newest = Laurus::SortBy.new("year", order: "desc")
/// ```
#[magnus::wrap(class = "Laurus::SortBy")]
pub struct RbSortBy {
    field: String,
    order: SortOrder,
    center: Option<DistanceCenter>,
}

impl RbSortBy {
    /// Create a sort.
    ///
    /// # Arguments
    ///
    /// * `args` - Positional and keyword arguments:
    ///   - `field` (String): The field to sort by. It is checked when
    ///     searching.
    ///   - `order:` (String): `"asc"` (the default; the nearest first with a
    ///     `center:`) or `"desc"`, in any case.
    ///   - `center:` (Hash): The point the distances are from, as a document
    ///     has it, with String keys: `"lat"` and `"lon"` for a Geo field,
    ///     `"x"`, `"y"` and `"z"` for a Geo3d one.
    ///
    /// # Errors
    ///
    /// Raises `ArgumentError` if `order:` is neither, or `center:` lacks a
    /// key or is out of range, and `TypeError` if `center:` is not a Hash or
    /// a coordinate is not a number. `nil` keeps a default.
    fn new(args: &[Value]) -> Result<Self, Error> {
        let args = scan_args::<(String,), (), (), (), RHash, ()>(args)?;
        let (field,) = args.required;
        let kwargs = get_kwargs::<_, (), (Option<Option<String>>, Option<Option<Value>>), ()>(
            args.keywords,
            &[],
            &["order", "center"],
        )?;
        let (order, center) = kwargs.optional;
        Ok(Self {
            field,
            order: match order.flatten() {
                Some(order) => order.parse().map_err(laurus_err)?,
                None => SortOrder::Asc,
            },
            center: center.flatten().map(center_from_rb).transpose()?,
        })
    }

    /// Return the field to sort by.
    fn field(&self) -> String {
        self.field.clone()
    }

    /// Return `"asc"` or `"desc"`.
    fn order(&self) -> &'static str {
        self.order.as_str()
    }

    /// Return the point the distances are from, or nil.
    fn center(&self) -> Result<Value, Error> {
        match self.center {
            Some(center) => center_to_rb(center),
            None => {
                let ruby = Ruby::get().expect("called from Ruby thread");
                Ok(ruby.qnil().as_value())
            }
        }
    }

    fn inspect(&self) -> Result<String, Error> {
        Ok(format!(
            "SortBy(field='{}', order='{}', center={})",
            self.field,
            self.order(),
            self.center()?.inspect()
        ))
    }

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
/// center (`Laurus::DistanceFrom`, Issue #2143).
///
/// It works with any search, also one with a vector query, and does not order
/// the results: `SortBy` with a `center:` orders them, and returns the
/// distance without this. A document with several points counts with the
/// closest.
///
/// ## Example
///
/// ```ruby
/// tokyo = { "lat" => 35.6812, "lon" => 139.7671 }
/// index.search("category:cafe", distance: Laurus::DistanceFrom.new("location", tokyo))
/// ```
#[magnus::wrap(class = "Laurus::DistanceFrom")]
pub struct RbDistanceFrom {
    distance: DistanceFrom,
}

impl RbDistanceFrom {
    /// Create the distance to return.
    ///
    /// # Arguments
    ///
    /// * `field` - A stored Geo or Geo3d field. It is checked when searching.
    /// * `center` - The point the distances are from, as for `SortBy`.
    ///
    /// # Errors
    ///
    /// Raises the exceptions `SortBy` raises for a `center:`.
    fn new(field: String, center: Value) -> Result<Self, Error> {
        Ok(Self {
            distance: DistanceFrom::new(field, center_from_rb(center)?),
        })
    }

    /// Return the field whose points are measured.
    fn field(&self) -> String {
        self.distance.field.clone()
    }

    /// Return the point the distances are from.
    fn center(&self) -> Result<Value, Error> {
        center_to_rb(self.distance.center)
    }

    fn inspect(&self) -> Result<String, Error> {
        Ok(format!(
            "DistanceFrom(field='{}', center={})",
            self.distance.field,
            self.center()?.inspect()
        ))
    }
}

/// Convert a Ruby `sort_by:` value into the [`SortField`] the engine sorts
/// by.
///
/// # Errors
///
/// Raises `TypeError` if `value` is not a `Laurus::SortBy`.
pub fn rb_to_sort_by(value: Value) -> Result<SortField, Error> {
    <&RbSortBy>::try_convert(value)
        .map(RbSortBy::to_core)
        .map_err(|_| type_error("sort_by must be a Laurus::SortBy".to_string()))
}

/// Convert a Ruby `distance:` value into [`DistanceFrom`].
///
/// # Errors
///
/// Raises `TypeError` if `value` is not a `Laurus::DistanceFrom`.
pub fn rb_to_distance(value: Value) -> Result<DistanceFrom, Error> {
    <&RbDistanceFrom>::try_convert(value)
        .map(|distance| distance.distance.clone())
        .map_err(|_| type_error("distance must be a Laurus::DistanceFrom".to_string()))
}

/// Read a `center`, a Hash, as a document's point is read, so that it takes
/// the same keys and the same range.
fn center_from_rb(center: Value) -> Result<DistanceCenter, Error> {
    let ruby = Ruby::get().expect("called from Ruby thread");
    if center.is_kind_of(ruby.class_hash()) {
        match rb_to_data_value(&ruby, center).map_err(|e| with_context(e, "center"))? {
            DataValue::Geo(point) => return Ok(point.into()),
            DataValue::GeoEcef(point) => return Ok(point.into()),
            _ => {}
        }
    }
    Err(type_error(format!(
        "center must be a Hash with the keys \"lat\" and \"lon\" for a Geo field, or \"x\", \"y\" \
         and \"z\" for a Geo3d field, got {}",
        center.class()
    )))
}

fn center_to_rb(center: DistanceCenter) -> Result<Value, Error> {
    let ruby = Ruby::get().expect("called from Ruby thread");
    let point = match center {
        DistanceCenter::Geo(point) => DataValue::Geo(point),
        DistanceCenter::Geo3d(point) => DataValue::GeoEcef(point),
    };
    data_value_to_rb(&ruby, &point)
}

fn type_error(message: String) -> Error {
    let ruby = Ruby::get().expect("called from Ruby thread");
    Error::new(ruby.exception_type_error(), message)
}

/// Register `SortBy` and `DistanceFrom` under the `Laurus` module.
///
/// # Arguments
///
/// * `ruby` - Ruby interpreter handle.
/// * `module` - The `Laurus` module.
pub fn define(ruby: &Ruby, module: &RModule) -> Result<(), Error> {
    let sort_by = module.define_class("SortBy", ruby.class_object())?;
    sort_by.define_singleton_method("new", magnus::function!(RbSortBy::new, -1))?;
    sort_by.define_method("field", magnus::method!(RbSortBy::field, 0))?;
    sort_by.define_method("order", magnus::method!(RbSortBy::order, 0))?;
    sort_by.define_method("center", magnus::method!(RbSortBy::center, 0))?;
    sort_by.define_method("inspect", magnus::method!(RbSortBy::inspect, 0))?;
    sort_by.define_method("to_s", magnus::method!(RbSortBy::inspect, 0))?;

    let distance = module.define_class("DistanceFrom", ruby.class_object())?;
    distance.define_singleton_method("new", magnus::function!(RbDistanceFrom::new, 2))?;
    distance.define_method("field", magnus::method!(RbDistanceFrom::field, 0))?;
    distance.define_method("center", magnus::method!(RbDistanceFrom::center, 0))?;
    distance.define_method("inspect", magnus::method!(RbDistanceFrom::inspect, 0))?;
    distance.define_method("to_s", magnus::method!(RbDistanceFrom::inspect, 0))?;
    Ok(())
}
