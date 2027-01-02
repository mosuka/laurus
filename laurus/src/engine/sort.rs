//! Sorting by distance, and the distance of each hit, for
//! [`Engine::search`](super::Engine::search) (Issue #2143).
//!
//! The lexical searcher sorts; this module checks what the request asks of it
//! against the schema, and decides whether a hit has the distance it was
//! ranked by, or one measured from another point.

use crate::engine::schema::{FieldOption, RESERVED_ID_FIELD, Schema};
use crate::engine::search::DistanceFrom;
use crate::error::{LaurusError, Result};
use crate::lexical::search::searcher::{DistanceCenter, SortField};

/// Check the request's `sort_by` and `distance` against the schema.
///
/// # Arguments
///
/// * `schema` - The engine's schema.
/// * `sort_by` - What the request sorts by.
/// * `distance` - The distance the request asks for with each hit.
///
/// # Returns
///
/// What the distance of each hit is measured from, from the document that is
/// returned for it. `None` when the request asks for no distance, or for the
/// one it sorts by, which the hits then have from the sort.
///
/// # Errors
///
/// Returns [`LaurusError::InvalidArgument`] when a distance names a field that
/// is not a stored `Geo` or `Geo3d` field, or a center that is not of the
/// field's kind or not a valid point; and when `sort_by` sorts by the value of
/// a field that is unknown, not stored, or of points or vectors, which have no
/// order of their own. Such a sort used to leave the hits in the order of
/// their document ids, or `Geo` points in that of their latitudes.
pub(super) fn validate(
    schema: &Schema,
    sort_by: &SortField,
    distance: Option<DistanceFrom>,
) -> Result<Option<DistanceFrom>> {
    let sorted = match sort_by {
        SortField::Score => None,
        SortField::Field { name, .. } => {
            check_values(schema, name).map_err(|reason| invalid("sort_by", reason))?;
            None
        }
        SortField::Distance { field, center, .. } => {
            check(schema, field, center).map_err(|reason| invalid("sort_by", reason))?;
            Some(DistanceFrom {
                field: field.clone(),
                center: *center,
            })
        }
    };
    if let Some(DistanceFrom { field, center }) = &distance {
        check(schema, field, center).map_err(|reason| invalid("distance", reason))?;
    }
    Ok(distance.filter(|distance| Some(distance) != sorted.as_ref()))
}

/// Reject a `sort_by` on a search with a vector part, whose hits are ordered
/// by score: it used to be ignored.
///
/// # Errors
///
/// Returns [`LaurusError::InvalidArgument`] when `sort_by` is not the score.
pub(super) fn reject_beside_vectors(sort_by: &SortField) -> Result<()> {
    match sort_by {
        SortField::Score => Ok(()),
        SortField::Field { .. } | SortField::Distance { .. } => Err(invalid(
            "sort_by",
            "cannot be combined with a vector query, whose results are ordered by score"
                .to_string(),
        )),
    }
}

/// Check that the values of `field` can be sorted by, or say why not.
fn check_values(schema: &Schema, field: &str) -> std::result::Result<(), String> {
    // No schema declares it, and every document has it.
    if field == RESERVED_ID_FIELD {
        return Ok(());
    }
    let Some(option) = schema.fields.get(field) else {
        return Err(format!("unknown field '{field}'"));
    };
    if let FieldOption::Geo(_) | FieldOption::Geo3d(_) = option {
        return Err(format!(
            "field '{field}' holds points, which have no order of their own; give a center to \
             sort by their distance from it"
        ));
    }
    // A vector field has no lexical option.
    let Some(option) = option.to_lexical() else {
        return Err(format!(
            "field '{field}' holds vectors, which have no order of their own"
        ));
    };
    // The DocValues of a field that is not stored are not written either.
    if !option.stored() {
        return Err(format!(
            "field '{field}' is not stored, so its values cannot be read to sort by them"
        ));
    }
    Ok(())
}

/// Check that the points of `field` can be measured from `center`, or say why
/// not.
fn check(schema: &Schema, field: &str, center: &DistanceCenter) -> std::result::Result<(), String> {
    let (kind, stored) = match (schema.fields.get(field), center) {
        (Some(FieldOption::Geo(option)), DistanceCenter::Geo(_)) => ("Geo", option.stored),
        (Some(FieldOption::Geo3d(option)), DistanceCenter::Geo3d(_)) => ("Geo3d", option.stored),
        (Some(FieldOption::Geo(_)), DistanceCenter::Geo3d(_)) => {
            return Err(format!(
                "field '{field}' is a Geo field, so its center is a latitude and a longitude, \
                 not x, y and z"
            ));
        }
        (Some(FieldOption::Geo3d(_)), DistanceCenter::Geo(_)) => {
            return Err(format!(
                "field '{field}' is a Geo3d field, so its center is x, y and z, not a latitude \
                 and a longitude"
            ));
        }
        (Some(_), _) => {
            return Err(format!(
                "field '{field}' holds no points; a distance is measured from a Geo or a Geo3d \
                 field"
            ));
        }
        (None, _) => return Err(format!("unknown field '{field}'")),
    };
    if !stored {
        return Err(format!(
            "{kind} field '{field}' is not stored, so its distance cannot be measured"
        ));
    }
    match *center {
        DistanceCenter::Geo(point) => {
            for (name, value, most) in [
                ("latitude", point.lat, 90.0),
                ("longitude", point.lon, 180.0),
            ] {
                if !(-most..=most).contains(&value) {
                    return Err(format!(
                        "the center's {name} must be between -{most} and {most}, got {value}"
                    ));
                }
            }
        }
        DistanceCenter::Geo3d(point) => {
            for (name, value) in [("x", point.x), ("y", point.y), ("z", point.z)] {
                if !value.is_finite() {
                    return Err(format!("the center's {name} must be finite, got {value}"));
                }
            }
        }
    }
    Ok(())
}

fn invalid(option: &str, reason: String) -> LaurusError {
    LaurusError::invalid_argument(format!("{option}: {reason}"))
}
