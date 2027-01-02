//! Conversion of a search's `sort_by`, and of the `distance` it returns with
//! each hit (Issue #2143), between the `laurus` crate's [`SortField`] and
//! [`DistanceFrom`] and protobuf, and their JSON form.
//!
//! [`sort_by_from_proto`] and [`distance_from_proto`] serve the gRPC search
//! calls. [`sort_by_from_json`] and [`distance_from_json`] are the one JSON
//! form that the HTTP gateway's `POST /v1/search` and the MCP search tools
//! share, so that their keys and checks cannot drift apart. The engine checks
//! the fields and the range of the centers.

use laurus::{
    DataValue, DistanceCenter, DistanceFrom, GeoEcefPoint, GeoPoint, InferredValue, SortField,
    SortOrder, infer_from_json,
};
use serde_json::{Map, Value};

use crate::convert::json::{json_optional_object, json_optional_str, reject_unknown_keys};
use crate::proto::laurus::v1;

/// The keys of the JSON form of a `sort_by`, which [`sort_by_from_json`]
/// takes.
pub const SORT_BY_KEYS: &[&str] = &["field", "order", "center"];

/// The keys of the JSON form of a `distance`, which [`distance_from_json`]
/// takes.
pub const DISTANCE_KEYS: &[&str] = &["field", "center"];

/// The keys a center takes: those of a document's 2D point, which has more
/// than one name for each coordinate, and of its 3D one.
pub const CENTER_KEYS: &[&str] = &["lat", "latitude", "lon", "lng", "longitude", "x", "y", "z"];

/// Build a [`SortField`] from the proto `SortSpec`: by distance with a
/// `center`, by the field's value without one, and by score without either,
/// when `field` is empty.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for an `order` this server does not know,
/// instead of sorting ascending (Issue #1476), and for a `center` without a
/// point.
#[allow(clippy::result_large_err)]
pub fn sort_by_from_proto(spec: &v1::SortSpec) -> Result<SortField, tonic::Status> {
    let order = match v1::SortOrder::try_from(spec.order) {
        Ok(v1::SortOrder::Asc) => SortOrder::Asc,
        Ok(v1::SortOrder::Desc) => SortOrder::Desc,
        Err(_) => {
            return Err(tonic::Status::invalid_argument(format!(
                "lexical_params: unknown sort_by.order {}",
                spec.order
            )));
        }
    };
    Ok(match &spec.center {
        Some(center) => SortField::Distance {
            field: spec.field.clone(),
            center: center_from_proto(center, "lexical_params: sort_by")?,
            order,
        },
        None if spec.field.is_empty() => SortField::Score,
        None => SortField::Field {
            name: spec.field.clone(),
            order,
        },
    })
}

/// Build a [`DistanceFrom`] from the proto message.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` when it has no `center`, or one without a
/// point.
#[allow(clippy::result_large_err)]
pub fn distance_from_proto(distance: &v1::DistanceFrom) -> Result<DistanceFrom, tonic::Status> {
    let center = distance.center.unwrap_or_default();
    Ok(DistanceFrom {
        field: distance.field.clone(),
        center: center_from_proto(&center, "distance")?,
    })
}

/// The center of `what`. Its range is left to the engine: unlike a
/// document's point, one out of range is not read as (0, 0).
#[allow(clippy::result_large_err)]
fn center_from_proto(
    center: &v1::DistanceCenter,
    what: &str,
) -> Result<DistanceCenter, tonic::Status> {
    use v1::distance_center::Point;

    match &center.point {
        Some(Point::Geo(point)) => Ok(DistanceCenter::Geo(GeoPoint {
            lat: point.latitude,
            lon: point.longitude,
        })),
        Some(Point::Geo3d(point)) => Ok(DistanceCenter::Geo3d(GeoEcefPoint {
            x: point.x,
            y: point.y,
            z: point.z,
        })),
        None => Err(tonic::Status::invalid_argument(format!(
            "{what}: center needs a geo or a geo3d point"
        ))),
    }
}

/// Parse the JSON form of a `sort_by`, `{"field": "year", "order": "desc"}`,
/// or `{"field": "location", "center": {"lat": 35.68, "lon": 139.77}}` for a
/// sort by distance (Issue #2143).
///
/// `order` is `"asc"` or `"desc"`, matched case-insensitively like the
/// other enum strings; absent or `null` is ascending. An empty `field`
/// means a sort by score, as over gRPC. `center` is a point as a document
/// has it: a latitude and a longitude, or x, y and z.
///
/// # Errors
///
/// Returns an error when `json` is not an object or has a key it does not
/// take, when `field` is not a string, absent or `null` included, when
/// `order` is present and not `null` but not `"asc"` or `"desc"`, and when
/// `center` is present and not `null` but not a point. A `sort_by` without a
/// string `field` used to be dropped and any other `order`, such as
/// `"DESC"`, sorted ascending (Issues #1476, #1524).
pub fn sort_by_from_json(json: &Value) -> Result<v1::SortSpec, String> {
    let error = |message: String| format!("sort_by: {message}");
    let obj = json.as_object().ok_or("sort_by must be an object")?;
    reject_unknown_keys(obj, "sort_by", SORT_BY_KEYS)?;
    let field = field_from_json(obj).map_err(error)?;
    let order = match obj.get("order") {
        None | Some(Value::Null) => v1::SortOrder::Asc,
        Some(name) => match name.as_str().and_then(|name| name.parse().ok()) {
            Some(SortOrder::Asc) => v1::SortOrder::Asc,
            Some(SortOrder::Desc) => v1::SortOrder::Desc,
            None => {
                return Err(error(format!(
                    "order must be \"asc\" or \"desc\", got {name}"
                )));
            }
        },
    };
    Ok(v1::SortSpec {
        field,
        order: order as i32,
        center: center_from_json(obj).map_err(error)?,
    })
}

/// Parse the JSON form of a `distance` (Issue #2143):
/// `{"field": "location", "center": {"lat": 35.68, "lon": 139.77}}`, with a
/// `center` as in [`sort_by_from_json`]. Both keys are required.
///
/// # Errors
///
/// Returns an error when `json` is not an object or has a key it does not
/// take, when `field` is not a string, and when `center` is not a point.
pub fn distance_from_json(json: &Value) -> Result<v1::DistanceFrom, String> {
    let error = |message: String| format!("distance: {message}");
    let obj = json.as_object().ok_or("distance must be an object")?;
    reject_unknown_keys(obj, "distance", DISTANCE_KEYS)?;
    let field = field_from_json(obj).map_err(error)?;
    let center = center_from_json(obj)
        .and_then(|center| center.ok_or_else(|| "center must be an object".to_string()))
        .map_err(error)?;
    Ok(v1::DistanceFrom {
        field,
        center: Some(center),
    })
}

fn field_from_json(obj: &Map<String, Value>) -> Result<String, String> {
    json_optional_str(obj, "field")?
        .map(str::to_string)
        .ok_or_else(|| "field must be a string".to_string())
}

/// Read the optional `center` of `obj` as a document's point is read, so
/// that it takes the same names and the same range.
fn center_from_json(obj: &Map<String, Value>) -> Result<Option<v1::DistanceCenter>, String> {
    use v1::distance_center::Point;

    let Some(center) = json_optional_object(obj, "center")? else {
        return Ok(None);
    };
    reject_unknown_keys(center, "center", CENTER_KEYS)?;
    // `null` is the same as leaving the key out, as everywhere else.
    let given = center.iter().filter(|(_, value)| !value.is_null());
    let given = Value::Object(given.map(|(k, v)| (k.clone(), v.clone())).collect());
    let point = match infer_from_json(&given) {
        Ok(InferredValue::Inferred {
            value: DataValue::Geo(point),
            ..
        }) => Point::Geo(v1::GeoPoint {
            latitude: point.lat,
            longitude: point.lon,
        }),
        Ok(InferredValue::Inferred {
            value: DataValue::GeoEcef(point),
            ..
        }) => Point::Geo3d(v1::Geo3dPoint {
            x: point.x,
            y: point.y,
            z: point.z,
        }),
        _ => {
            return Err(format!(
                "center must be a latitude from -90 to 90 and a longitude from -180 to 180 \
                 (\"lat\", \"lon\"), or \"x\", \"y\" and \"z\", got {given}"
            ));
        }
    };
    Ok(Some(v1::DistanceCenter { point: Some(point) }))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn geo(latitude: f64, longitude: f64) -> v1::DistanceCenter {
        v1::DistanceCenter {
            point: Some(v1::distance_center::Point::Geo(v1::GeoPoint {
                latitude,
                longitude,
            })),
        }
    }

    fn geo3d(x: f64, y: f64, z: f64) -> v1::DistanceCenter {
        v1::DistanceCenter {
            point: Some(v1::distance_center::Point::Geo3d(v1::Geo3dPoint {
                x,
                y,
                z,
            })),
        }
    }

    /// A sort is by distance with a center, by the field without one, and by
    /// score without a field either.
    #[test]
    fn a_center_makes_a_sort_by_distance() {
        let sorted = |field: &str, center| {
            sort_by_from_proto(&v1::SortSpec {
                field: field.to_string(),
                order: v1::SortOrder::Desc as i32,
                center,
            })
            .unwrap()
        };
        let by_distance = |field: &str, center| SortField::Distance {
            field: field.to_string(),
            center,
            order: SortOrder::Desc,
        };
        assert_eq!(sorted("", None), SortField::Score);
        assert_eq!(
            sorted("year", None),
            SortField::Field {
                name: "year".to_string(),
                order: SortOrder::Desc
            }
        );
        // The engine rejects the empty field: it is not a sort by score.
        for field in ["location", ""] {
            assert_eq!(
                sorted(field, Some(geo(35.5, 139.5))),
                by_distance(field, GeoPoint::new(35.5, 139.5).into())
            );
        }
        assert_eq!(
            sorted("position", Some(geo3d(1.0, 2.0, 3.0))),
            by_distance("position", GeoEcefPoint::new(1.0, 2.0, 3.0).into())
        );
    }

    /// A center out of range reaches the engine as it is, which rejects it,
    /// instead of as the (0, 0) a document's point is read as.
    #[test]
    fn a_center_out_of_range_is_left_to_the_engine() {
        let distance = distance_from_proto(&v1::DistanceFrom {
            field: "location".to_string(),
            center: Some(geo(91.0, -181.0)),
        })
        .unwrap();
        let DistanceCenter::Geo(point) = distance.center else {
            panic!("{distance:?}");
        };
        assert_eq!((point.lat, point.lon), (91.0, -181.0));
    }

    /// Over gRPC, a center without a point is an error that names it, and so
    /// is a distance without a center.
    #[test]
    fn a_center_without_a_point_is_rejected() {
        let empty = v1::DistanceCenter { point: None };
        let sort = sort_by_from_proto(&v1::SortSpec {
            field: "location".to_string(),
            order: 0,
            center: Some(empty),
        });
        let distance = |center| {
            distance_from_proto(&v1::DistanceFrom {
                field: "location".to_string(),
                center,
            })
        };
        for (status, what) in [
            (sort.map(drop), "lexical_params: sort_by"),
            (distance(Some(empty)).map(drop), "distance"),
            (distance(None).map(drop), "distance"),
        ] {
            let status = status.unwrap_err();
            assert_eq!(status.code(), tonic::Code::InvalidArgument);
            assert_eq!(
                status.message(),
                format!("{what}: center needs a geo or a geo3d point")
            );
        }
    }

    /// The JSON center takes the names a document's point takes, `null` being
    /// the same as leaving a key out.
    #[test]
    fn the_json_center_is_read_as_a_documents_point() {
        for (center, expected) in [
            (json!({"lat": 35.5, "lon": 139.5}), Some(geo(35.5, 139.5))),
            (
                json!({"latitude": -35.5, "longitude": -139.5}),
                Some(geo(-35.5, -139.5)),
            ),
            (json!({"lat": 1, "lng": 2}), Some(geo(1.0, 2.0))),
            (json!({"lat": 1, "lon": 2, "x": null}), Some(geo(1.0, 2.0))),
            (
                json!({"x": 1, "y": -2.5, "z": 3e6}),
                Some(geo3d(1.0, -2.5, 3e6)),
            ),
            (Value::Null, None),
        ] {
            let spec = json!({"field": "location", "order": "DESC", "center": center});
            assert_eq!(
                sort_by_from_json(&spec),
                Ok(v1::SortSpec {
                    field: "location".to_string(),
                    order: v1::SortOrder::Desc as i32,
                    center: expected,
                }),
                "{spec}"
            );
            let spec = json!({"field": "location", "center": center});
            let distance = distance_from_json(&spec);
            match expected {
                Some(_) => assert_eq!(
                    distance,
                    Ok(v1::DistanceFrom {
                        field: "location".to_string(),
                        center: expected,
                    }),
                    "{spec}"
                ),
                None => assert_eq!(
                    distance,
                    Err("distance: center must be an object".to_string())
                ),
            }
        }
    }

    /// What is not a point is an error that names the key and the value, for
    /// a sort and for a distance.
    #[test]
    fn a_json_center_that_is_not_a_point_is_rejected() {
        let mut wrong = Vec::new();
        for (center, expected) in [
            (json!("35.5,139.5"), "center must be an object"),
            (json!([35.5, 139.5]), "center must be an object"),
            (json!({}), "center must be a latitude from -90 to 90"),
            (json!({"lat": 35.5}), "got {\"lat\":35.5}"),
            (json!({"x": 1, "y": 2}), "got {\"x\":1,\"y\":2}"),
            (
                json!({"lat": "35.5", "lon": 139.5}),
                "center must be a latitude",
            ),
            (json!({"lat": 90.5, "lon": 0}), "center must be a latitude"),
            (
                json!({"lat": 0, "lon": -180.5}),
                "center must be a latitude",
            ),
            (
                json!({"lat": 1, "lon": 2, "x": 3, "y": 4, "z": 5}),
                "center must be a latitude",
            ),
            (
                json!({"lat": 1, "lon": 2, "alt": 3}),
                "unknown key \"alt\" in center",
            ),
            (json!({"data": "aGk="}), "unknown key \"data\" in center"),
        ] {
            let spec = json!({"field": "location", "center": center});
            for (error, what) in [
                (sort_by_from_json(&spec).map(drop), "sort_by: "),
                (distance_from_json(&spec).map(drop), "distance: "),
            ] {
                match &error {
                    Err(e) if e.starts_with(what) && e.contains(expected) => {}
                    _ => wrong.push(format!("{what}{center}: {error:?}")),
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn a_json_sort_or_distance_of_another_shape_is_rejected() {
        let center = json!({"lat": 1, "lon": 2});
        for (json, expected) in [
            (json!("location"), "distance must be an object"),
            (
                json!({"center": center}),
                "distance: field must be a string",
            ),
            (
                json!({"field": "location", "center": center, "order": "asc"}),
                "unknown key \"order\" in distance",
            ),
        ] {
            let error = distance_from_json(&json).unwrap_err();
            assert!(error.starts_with(expected), "{json}: {error}");
        }
        for (json, expected) in [
            (json!("location"), "sort_by must be an object"),
            (json!({"center": center}), "sort_by: field must be a string"),
            (
                json!({"field": "location", "order": "nearest", "center": center}),
                "sort_by: order must be",
            ),
            (
                json!({"field": "location", "centre": center}),
                "unknown key \"centre\" in sort_by",
            ),
        ] {
            let error = sort_by_from_json(&json).unwrap_err();
            assert!(error.starts_with(expected), "{json}: {error}");
        }
    }
}
