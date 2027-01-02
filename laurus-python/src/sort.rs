//! `SortBy`, what a search orders its results by, and `DistanceFrom`, the
//! distance it returns with each of them (Issue #2143).

use laurus::{DataValue, DistanceCenter, DistanceFrom, SortField, SortOrder};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::convert::{data_value_to_py, py_to_data_value};
use crate::errors::{laurus_err, with_context};

/// Order the results by the value of a field, or by the distance of its
/// points from a center, instead of by score (Issue #2143).
///
/// Without a ``center``, ``field`` is ``"_id"`` or a stored field, and a
/// document without a value comes last in both orders. With
/// one, it is a stored ``Geo`` or ``Geo3d`` field: each result then has its
/// ``distance``, a document with several points counts with the closest, and
/// a document without a point comes last in both orders.
///
/// A search with a vector query cannot be sorted: its results are ordered by
/// score.
///
/// ## Example
///
/// ```python
/// tokyo = {"lat": 35.6812, "lon": 139.7671}
/// nearest = laurus.SortBy("location", center=tokyo)
/// for result in index.search("category:cafe", sort_by=nearest).results:
///     print(result.id, result.distance)
///
/// newest = laurus.SortBy("year", order="desc")
/// ```
#[pyclass(name = "SortBy", from_py_object)]
#[derive(Clone)]
pub struct PySortBy {
    field: String,
    order: SortOrder,
    center: Option<DistanceCenter>,
}

#[pymethods]
impl PySortBy {
    /// Args:
    ///     field: The field to sort by. It is checked when searching.
    ///     order: ``"asc"`` (the default; the nearest first with a
    ///         ``center``) or ``"desc"``, in any case.
    ///     center: The point the distances are from, as a document has it:
    ///         ``{"lat": ..., "lon": ...}`` for a ``Geo`` field,
    ///         ``{"x": ..., "y": ..., "z": ...}`` for a ``Geo3d`` one.
    ///
    /// Raises:
    ///     ValueError: If ``order`` is neither, or ``center`` lacks a key,
    ///         has a coordinate that is not a number, or is out of range.
    ///     TypeError: If ``center`` is not a dict.
    #[new]
    #[pyo3(signature = (field, *, order="asc", center=None))]
    fn new(field: String, order: &str, center: Option<&Bound<PyAny>>) -> PyResult<Self> {
        Ok(Self {
            field,
            order: order.parse().map_err(laurus_err)?,
            center: center.map(center_from_py).transpose()?,
        })
    }

    /// The field to sort by.
    #[getter]
    fn field(&self) -> &str {
        &self.field
    }

    /// ``"asc"`` or ``"desc"``.
    #[getter]
    fn order(&self) -> &'static str {
        self.order.as_str()
    }

    /// The point the distances are from, or ``None``.
    #[getter]
    fn center(&self, py: Python) -> PyResult<Py<PyAny>> {
        match self.center {
            Some(center) => center_to_py(py, center),
            None => Ok(py.None()),
        }
    }

    fn __repr__(&self, py: Python) -> PyResult<String> {
        Ok(format!(
            "SortBy(field='{}', order='{}', center={})",
            self.field,
            self.order(),
            self.center(py)?.bind(py).repr()?
        ))
    }
}

impl PySortBy {
    /// What the engine sorts by.
    pub fn to_core(&self) -> SortField {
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
/// center (Issue #2143).
///
/// It works with any search, also one with a vector query, and does not
/// order the results: ``SortBy`` with a ``center`` orders them, and returns
/// the distance without this. A document with several points counts with the
/// closest.
///
/// ## Example
///
/// ```python
/// tokyo = {"lat": 35.6812, "lon": 139.7671}
/// results = index.search("category:cafe", distance=laurus.DistanceFrom("location", tokyo)).results
/// ```
#[pyclass(name = "DistanceFrom", from_py_object)]
#[derive(Clone)]
pub struct PyDistanceFrom {
    /// What the engine measures.
    pub distance: DistanceFrom,
}

#[pymethods]
impl PyDistanceFrom {
    /// Args:
    ///     field: A stored ``Geo`` or ``Geo3d`` field. It is checked when
    ///         searching.
    ///     center: The point the distances are from, as for ``SortBy``.
    ///
    /// Raises:
    ///     The exceptions ``SortBy`` raises for a ``center``.
    #[new]
    fn new(field: String, center: &Bound<PyAny>) -> PyResult<Self> {
        Ok(Self {
            distance: DistanceFrom::new(field, center_from_py(center)?),
        })
    }

    /// The field whose points are measured.
    #[getter]
    fn field(&self) -> &str {
        &self.distance.field
    }

    /// The point the distances are from.
    #[getter]
    fn center(&self, py: Python) -> PyResult<Py<PyAny>> {
        center_to_py(py, self.distance.center)
    }

    fn __repr__(&self, py: Python) -> PyResult<String> {
        Ok(format!(
            "DistanceFrom(field='{}', center={})",
            self.distance.field,
            self.center(py)?.bind(py).repr()?
        ))
    }
}

/// Read a `center`, a dict, as a document's point is read, so that it takes
/// the same keys and the same range.
fn center_from_py(center: &Bound<PyAny>) -> PyResult<DistanceCenter> {
    let py = center.py();
    if center.is_instance_of::<PyDict>() {
        match py_to_data_value(py, center).map_err(|e| with_context(py, e, "center"))? {
            DataValue::Geo(point) => return Ok(point.into()),
            DataValue::GeoEcef(point) => return Ok(point.into()),
            _ => {}
        }
    }
    Err(PyTypeError::new_err(format!(
        "center must be a dict with the keys \"lat\" and \"lon\" for a Geo field, or \"x\", \"y\" \
         and \"z\" for a Geo3d field, got {}",
        center.get_type().name()?
    )))
}

fn center_to_py(py: Python, center: DistanceCenter) -> PyResult<Py<PyAny>> {
    let point = match center {
        DistanceCenter::Geo(point) => DataValue::Geo(point),
        DistanceCenter::Geo3d(point) => DataValue::GeoEcef(point),
    };
    data_value_to_py(py, &point)
}
