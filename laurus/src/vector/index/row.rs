//! The vectors a segment is built and written from (Issue #2076).

use crate::error::{LaurusError, Result};
use crate::vector::core::vector::Vector;

/// A vector of a segment, borrowed from where it is kept.
///
/// The code that builds and writes a segment takes a list of these, so that
/// it does not depend on the buffer of a writer.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Row<'a> {
    /// The document the vector is of.
    pub(crate) doc_id: u64,

    /// The field the vector is of.
    pub(crate) field: &'a str,

    /// The vector, normalized if the field asks for it.
    pub(crate) values: &'a [f32],
}

/// The rows of `vectors`, the buffer of a writer, in the same order.
pub(crate) fn rows_of(vectors: &[(u64, String, Vector)]) -> Vec<Row<'_>> {
    vectors
        .iter()
        .map(|(doc_id, field, vector)| Row {
            doc_id: *doc_id,
            field,
            values: &vector.data,
        })
        .collect()
}

/// Check that a segment of vectors of `dimension` values can hold `values`,
/// a vector of the document `doc_id`.
///
/// # Errors
///
/// Returns [`LaurusError::InvalidOperation`] if the vector has another
/// dimension, or a value that is not finite.
pub(crate) fn check_vector(doc_id: u64, values: &[f32], dimension: usize) -> Result<()> {
    if values.len() != dimension {
        return Err(LaurusError::InvalidOperation(format!(
            "Vector {doc_id} has dimension {}, expected {dimension}",
            values.len()
        )));
    }
    if !values.iter().all(|value| value.is_finite()) {
        return Err(LaurusError::InvalidOperation(format!(
            "Vector {doc_id} contains invalid values (NaN or infinity)"
        )));
    }
    Ok(())
}
