//! The distances of documents from a center, as a sort ranks by them and as a
//! search returns them with its hits (Issue #2143).
//!
//! Both measure a document by the closest of its points, in the
//! [`NearestSpace`] of the field's kind. A sort measures from the field's
//! DocValues, and its hits carry the distances they were ranked by. A distance
//! that is asked for with any other search is measured from the documents that
//! are read for the page. The two can differ: the document store may round the
//! last digit of a coordinate, and it still has the points of a field that was
//! deleted and added again, which a sort does not see.

use crate::data::DataValue;
use crate::error::Result;
use crate::lexical::query::nearest::{Ecef, NearestSpace, Sphere, nearest_distance};
use crate::lexical::reader::{LexicalIndexReader, PointColumns};
use crate::lexical::search::searcher::DistanceCenter;

impl DistanceCenter {
    /// The distance, in meters, of the closest of a stored value's points, or
    /// `None` when it has none of this center's kind.
    pub(crate) fn distance_to(&self, value: &DataValue) -> Option<f64> {
        match Space::of(self) {
            Space::Sphere(sphere) => sphere.stored_distance(value),
            Space::Ecef(ecef) => ecef.stored_distance(value),
        }
    }
}

/// How the points of a field are measured from a center of their kind.
#[derive(Debug)]
enum Space {
    Sphere(Sphere),
    Ecef(Ecef),
}

impl Space {
    fn of(center: &DistanceCenter) -> Self {
        match *center {
            DistanceCenter::Geo(center) => Space::Sphere(Sphere { center }),
            DistanceCenter::Geo3d(center) => Space::Ecef(Ecef {
                center: [center.x, center.y, center.z],
            }),
        }
    }
}

/// Where a document is, for a sort by distance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Distance {
    /// At this distance, in meters, or without a point.
    At(Option<f64>),
    /// Farther than asked, which was told without measuring it.
    Farther,
}

/// The distances that a sort reads, one document at a time.
#[derive(Debug)]
pub(crate) enum Distances {
    /// Of a `Geo` field's points.
    Sphere(SpaceDistances<Sphere>),
    /// Of a `Geo3d` field's points.
    Ecef(SpaceDistances<Ecef>),
}

impl Distances {
    /// The distances of `field`'s points from `center`.
    pub(crate) fn new(field: String, center: &DistanceCenter) -> Self {
        match Space::of(center) {
            Space::Sphere(space) => Distances::Sphere(SpaceDistances::new(field, space)),
            Space::Ecef(space) => Distances::Ecef(SpaceDistances::new(field, space)),
        }
    }

    /// The distance of `doc_id`, one of `reader`'s live documents.
    ///
    /// # Arguments
    ///
    /// * `reader` - The same reader for every document.
    /// * `doc_id` - The document.
    /// * `within` - The largest distance that is of use, if any: a document
    ///   that is farther may be given as [`Distance::Farther`].
    ///
    /// # Errors
    ///
    /// Returns the reader's error when the DocValues or the stored document
    /// cannot be read, rather than taking the document as one without a
    /// point.
    pub(crate) fn of(
        &mut self,
        reader: &dyn LexicalIndexReader,
        doc_id: u64,
        within: Option<f64>,
    ) -> Result<Distance> {
        match self {
            Distances::Sphere(distances) => distances.of(reader, doc_id, within),
            Distances::Ecef(distances) => distances.of(reader, doc_id, within),
        }
    }
}

/// How much smaller than the distance it was made for the largest useful
/// distance gets before the reach is made again. Making it costs about as much
/// as measuring a point, and it can only get smaller, so this bounds how often
/// it is made whatever the order of the documents, for a reach that lets
/// through at most a quarter more points than an exact one.
const REACH_SHRINKS: f64 = 0.9;

/// [`Distances`] in one space.
#[derive(Debug)]
pub(crate) struct SpaceDistances<S: NearestSpace> {
    field: String,
    space: S,
    /// The field's points by document, read by the first document that needs
    /// its distance, so that the error of a read reaches the search. The
    /// inner `None` is that of a reader that keeps no columns.
    columns: Option<Option<PointColumns>>,
    /// What tells the points farther than a distance, and that distance.
    reach: Option<(S::Reach, f64)>,
}

impl<S: NearestSpace> SpaceDistances<S> {
    fn new(field: String, space: S) -> Self {
        SpaceDistances {
            field,
            space,
            columns: None,
            reach: None,
        }
    }

    fn of(
        &mut self,
        reader: &dyn LexicalIndexReader,
        doc_id: u64,
        within: Option<f64>,
    ) -> Result<Distance> {
        let columns = match &mut self.columns {
            Some(columns) => columns,
            none => none.insert(reader.point_columns(&self.field, S::DIMENSIONS)?),
        };
        let Some(points) = columns.as_ref().and_then(|columns| columns.points(doc_id)) else {
            let fields = reader.document_fields(doc_id, &[&self.field])?;
            let value = fields.and_then(|mut fields| fields.remove(&self.field));
            let distance = value.and_then(|value| self.space.stored_distance(&value));
            return Ok(Distance::At(distance));
        };
        if let Some(within) = within
            && !points.is_empty()
        {
            let reach = match &mut self.reach {
                Some((reach, made_for)) if within >= *made_for * REACH_SHRINKS => reach,
                stale => &mut stale.insert((self.space.reach(within), within)).0,
            };
            let mut points = points.chunks_exact(S::DIMENSIONS);
            if points.all(|point| self.space.outside(reach, point)) {
                #[cfg(test)]
                test_hooks::note_farther();
                return Ok(Distance::Farther);
            }
        }
        Ok(Distance::At(nearest_distance(&self.space, points)))
    }
}

#[cfg(test)]
mod test_hooks {
    use std::cell::Cell;

    thread_local! {
        static FARTHER: Cell<u64> = const { Cell::new(0) };
    }

    /// A document was told to be farther without measuring it.
    pub(super) fn note_farther() {
        FARTHER.with(|farther| farther.set(farther.get() + 1));
    }

    /// The documents told so on this thread so far.
    pub(super) fn farther() -> u64 {
        FARTHER.with(Cell::get)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::data::{Document, GeoEcefPoint, GeoPoint};
    use crate::lexical::index::LexicalIndex;
    use crate::lexical::index::config::InvertedIndexConfig;
    use crate::lexical::index::inverted::InvertedIndex;
    use crate::lexical::query::collector::{Collector, SortSpec, TopFieldCollector};
    use crate::lexical::search::searcher::{SortField, SortOrder};
    use crate::storage::memory::{MemoryStorage, MemoryStorageConfig};

    const CENTER: GeoPoint = GeoPoint {
        lat: 35.0,
        lon: 179.9,
    };

    /// A reader of one segment, whose document `i` is at the points north of
    /// the center, and across the 180th meridian from it, by each of the
    /// `degrees[i]`.
    fn reader(degrees: &[&[f64]]) -> Arc<dyn LexicalIndexReader> {
        let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
        let index = InvertedIndex::create(storage, InvertedIndexConfig::default()).unwrap();
        let mut writer = index.writer().unwrap();
        for (doc_id, degrees) in degrees.iter().enumerate() {
            let points: Vec<GeoPoint> = degrees.iter().map(|degrees| at(*degrees)).collect();
            let mut document = Document::builder();
            if !points.is_empty() {
                document = document.add_geo_array("loc", points);
            }
            writer
                .upsert_document(doc_id as u64, document.build())
                .unwrap();
        }
        writer.commit().unwrap();
        index.reader().unwrap()
    }

    fn at(degrees: f64) -> GeoPoint {
        GeoPoint::new(CENTER.lat + degrees, CENTER.lon + 0.2 - 360.0)
    }

    fn meters(degrees: f64) -> f64 {
        CENTER.distance_to(&at(degrees))
    }

    /// A document is told to be farther than asked without measuring it only
    /// when every point of it is, and is measured otherwise, as far as asked
    /// included; also once it is asked for less.
    #[test]
    fn only_a_document_farther_than_asked_is_not_measured() {
        let reader = reader(&[&[0.0], &[5.0], &[5.0, 0.0], &[]]);
        let mut distances = Distances::new("loc".to_string(), &CENTER.into());
        let (near, far) = (meters(0.0), meters(5.0));
        let mut of = |doc_id, within| distances.of(reader.as_ref(), doc_id, within).unwrap();

        assert_eq!(of(1, None), Distance::At(Some(far)));
        for doc_id in [0, 1, 2] {
            let want = if doc_id == 1 { far } else { near };
            let got = of(doc_id, Some(far));
            assert_eq!(got, Distance::At(Some(want)), "{doc_id} within {far}");
        }
        // Less than asked before, by little and by much.
        for within in [far * 0.95, near * 1.01, near] {
            for doc_id in [0, 2] {
                let got = of(doc_id, Some(within));
                assert_eq!(got, Distance::At(Some(near)), "{doc_id} within {within}");
            }
            assert_eq!(of(3, Some(within)), Distance::At(None));
        }
        assert_eq!(of(1, Some(near)), Distance::Farther);
    }

    /// A sort with the nearest first does not measure the documents farther
    /// than the ones it keeps, and a sort with the farthest first measures
    /// every one.
    #[test]
    fn a_sort_by_distance_does_not_measure_the_documents_it_need_not() {
        let reader = reader(&[&[], &[3.0], &[1.0], &[9.0], &[0.0, 9.0], &[2.0], &[8.0]]);
        for (order, kept, skipped) in [(SortOrder::Asc, [4, 2], 3), (SortOrder::Desc, [3, 6], 0)] {
            let sort = SortSpec::of(&SortField::Distance {
                field: "loc".to_string(),
                center: CENTER.into(),
                order,
            });
            let before = test_hooks::farther();
            let mut collector =
                TopFieldCollector::sorted_by(2, 0.0, &sort.unwrap(), reader.as_ref());
            for doc_id in 0..7 {
                collector.collect(doc_id, 1.0).unwrap();
            }
            let ids: Vec<u64> = collector.results().iter().map(|hit| hit.doc_id).collect();
            assert_eq!(ids, kept, "{order:?}");
            assert_eq!(collector.total_hits(), 7, "{order:?}");
            assert_eq!(test_hooks::farther() - before, skipped, "{order:?}");
        }
    }

    /// A stored value is measured by its closest point, and one of another
    /// kind than the center's has no distance.
    #[test]
    fn a_stored_value_is_measured_by_its_closest_point() {
        let geo = DistanceCenter::from(CENTER);
        let ecef = DistanceCenter::from(GeoEcefPoint::new(1.0, 2.0, 3.0));
        let flat = [at(2.0), at(1.0)];
        let solid = [
            GeoEcefPoint::new(1.0, 2.0, 13.0),
            GeoEcefPoint::new(4.0, 6.0, 3.0),
        ];
        for (center, value, want) in [
            (geo, DataValue::Geo(flat[0]), Some(meters(2.0))),
            (geo, DataValue::GeoArray(flat.to_vec()), Some(meters(1.0))),
            (geo, DataValue::GeoArray(Vec::new()), None),
            (geo, DataValue::GeoEcef(solid[0]), None),
            (ecef, DataValue::GeoEcef(solid[0]), Some(10.0)),
            (ecef, DataValue::GeoEcefArray(solid.to_vec()), Some(5.0)),
            (ecef, DataValue::GeoEcefArray(Vec::new()), None),
            (ecef, DataValue::Geo(flat[0]), None),
            (ecef, DataValue::Float64(1.0), None),
        ] {
            assert_eq!(center.distance_to(&value), want, "{center:?}, {value:?}");
        }
    }
}
