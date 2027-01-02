//! Reads the `f32`s of a stored vector from JSON (Issue #2156).
//!
//! `serde_json` reads an `f32` of up to 7 digits on a fast path, and one of 8
//! or 9 digits, as most components of an embedding are, on a slow one that
//! its `float_roundtrip` feature needs to be exact. Read as an `f64`, both
//! take the fast path, so the components are read that way and narrowed.
//!
//! Only formats of text are read so: one that writes an `f32` as its 4 bytes
//! has no `f64` to read.

use serde::{Deserialize, Deserializer};

/// A component of a vector, read as an `f64` if the format is one of text.
struct Component(f32);

impl<'de> Deserialize<'de> for Component {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        if deserializer.is_human_readable() {
            f64::deserialize(deserializer).map(|number| Component(narrow(number)))
        } else {
            f32::deserialize(deserializer).map(Component)
        }
    }
}

/// The `f32` that was written as the decimal that reads as `number`.
///
/// That is the nearest one, unless `number` is halfway between two of them.
/// The decimal is then beside `number`, closer to one of the two, which
/// rounding `number` cannot tell. Of all the `f32`s, only `7.038531e-26` and
/// its negative are written so.
fn narrow(number: f64) -> f32 {
    let nearest = number as f32;
    // Halfway between two `f32`s, a number has at most 25 significant bits,
    // so the last 28 of the 53 are zeros.
    const LAST_BITS: u64 = (1 << 28) - 1;
    if number.to_bits() & LAST_BITS != 0 || f64::from(nearest) == number {
        return nearest;
    }
    let other = if f64::from(nearest) < number {
        nearest.next_up()
    } else {
        nearest.next_down()
    };
    if other.to_string().parse() == Ok(number) {
        other
    } else {
        nearest
    }
}

fn narrowed(components: Vec<Component>) -> Vec<f32> {
    components
        .into_iter()
        .map(|component| component.0)
        .collect()
}

/// Deserialize the components of a vector.
pub(super) fn vector<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<f32>, D::Error> {
    Vec::deserialize(deserializer).map(narrowed)
}

/// Deserialize the components of several vectors.
pub(super) fn vectors<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<Vec<f32>>, D::Error> {
    let vectors: Vec<Vec<Component>> = Vec::deserialize(deserializer)?;
    Ok(vectors.into_iter().map(narrowed).collect())
}

#[cfg(test)]
mod tests {
    use serde::de::value::Error;
    use serde::de::{Error as _, Visitor};
    use serde::{Deserialize, Deserializer, forward_to_deserialize_any};

    use super::Component;
    use crate::data::DataValue;

    /// A component in a format that writes an `f32` as its 4 bytes.
    struct Binary(f32);

    impl<'de> Deserializer<'de> for Binary {
        type Error = Error;

        fn is_human_readable(&self) -> bool {
            false
        }

        fn deserialize_f32<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
            visitor.visit_f32(self.0)
        }

        fn deserialize_any<V: Visitor<'de>>(self, _visitor: V) -> Result<V::Value, Error> {
            Err(Error::custom("only an f32 can be read"))
        }

        forward_to_deserialize_any! {
            bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f64 char str string
            bytes byte_buf option unit unit_struct newtype_struct seq tuple
            tuple_struct map struct enum identifier ignored_any
        }
    }

    /// A binary format has the `f32` itself, and no `f64` in its place.
    #[test]
    fn a_binary_format_is_read_as_an_f32() {
        for number in [0.1, 7.038531e-26, f32::INFINITY] {
            let read = Component::deserialize(Binary(number)).unwrap();
            assert_eq!(read.0.to_bits(), number.to_bits());
        }
    }

    /// Every `f32` of a stored vector is read as it was written: a sample of
    /// them all, the largest and smallest ones, both zeros, and the one whose
    /// decimal reads as an `f64` halfway between two `f32`s.
    #[test]
    fn components_are_read_as_they_were_written() {
        let mut components = vec![
            0.0,
            -0.0,
            0.5,
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
            f32::MIN_POSITIVE.next_down(),
            f32::from_bits(1),
            7.038531e-26,
            -7.038531e-26,
        ];
        components.extend(
            (0..u32::MAX)
                .step_by(40_009)
                .map(f32::from_bits)
                .filter(|component| component.is_finite()),
        );
        let bits = |vector: &[f32]| vector.iter().map(|c| c.to_bits()).collect::<Vec<_>>();

        let json = serde_json::to_string(&DataValue::Vector(components.clone())).unwrap();
        let DataValue::Vector(read) = serde_json::from_str(&json).unwrap() else {
            panic!("not a vector");
        };
        assert_eq!(bits(&read), bits(&components));

        let json = serde_json::to_string(&DataValue::VectorArray(vec![components.clone(), vec![]]))
            .unwrap();
        let DataValue::VectorArray(read) = serde_json::from_str(&json).unwrap() else {
            panic!("not several vectors");
        };
        assert_eq!(read.len(), 2);
        assert_eq!(bits(&read[0]), bits(&components));
        assert!(read[1].is_empty());
    }
}
