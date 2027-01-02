//! Issue #2143: a search sorts its matches by the distance of their points
//! from a center, and returns each hit's distance, in meters.
//!
//! The order is compared with that of a brute force over random points, and
//! the distances with [`GeoPoint::distance_to`] and the straight line between
//! two ECEF points.

use std::cmp::Ordering;
use std::sync::Arc;

use async_trait::async_trait;

use laurus::lexical::TermQuery;
use laurus::storage::Storage;
use laurus::storage::memory::MemoryStorage;
use laurus::util::ecef::wgs84_to_ecef;
use laurus::vector::Vector;
use laurus::{
    BytesOption, DataValue, DistanceCenter, DistanceFrom, Document, EmbedInput, EmbedInputType,
    Embedder, Engine, FieldOption, FlatOption, FloatOption, FusionAlgorithm, Geo3dOption,
    GeoEcefPoint, GeoOption, GeoPoint, GroupBy, HybridMode, LaurusError, LexicalSearchQuery,
    MultiVectorOption, QueryVector, RescoreOptions, Schema, SearchQuery, SearchRequest,
    SearchRequestBuilder, SearchResult, SortField, SortOrder, SpellCorrection, TextOption,
    TrackTotalHits, UpdateFieldOptions, VectorSearchQuery,
};

/// Deterministic pseudo-random numbers (xorshift64*), so that a failure
/// reproduces.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: u64) -> u64 {
        (self.next() >> 32) % n
    }

    /// A number in `low..high`.
    fn between(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * (self.next() >> 11) as f64 / (1_u64 << 53) as f64
    }
}

/// Where the points gather, and where the distances are measured from: a
/// city, both sides of the 180th meridian, a place near a pole, and a pole.
const CENTERS: [(f64, f64); 5] = [
    (35.68, 139.76),
    (10.0, 179.95),
    (-17.5, -179.9),
    (89.4, 20.0),
    (-90.0, 0.0),
];

/// A random point: half of them on a coarse grid around one of the
/// [`CENTERS`], so that many are equally far, and half anywhere.
fn point(rng: &mut Rng) -> GeoPoint {
    if rng.below(2) == 0 {
        return GeoPoint::new(rng.between(-90.0, 90.0), rng.between(-180.0, 180.0));
    }
    let (lat, lon) = CENTERS[rng.below(CENTERS.len() as u64) as usize];
    let mut step = || (rng.below(9) as f64 - 4.0) * 0.05;
    let (lat, lon) = ((lat + step()).clamp(-90.0, 90.0), lon + step());
    GeoPoint::new(lat, (lon + 180.0).rem_euclid(360.0) - 180.0)
}

/// A document as it was written last.
#[derive(Clone)]
struct Written {
    id: String,
    tags: Vec<&'static str>,
    points: Vec<GeoPoint>,
}

impl Written {
    /// One of every ten has no point, and one of every five has two or three.
    fn random(id: u64, rng: &mut Rng) -> Self {
        let count = [0, 1, 1, 1, 1, 1, 1, 1, 2, 3][rng.below(10) as usize];
        let tags = [(1, "common"), (2, "half"), (25, "scarce")];
        Written {
            id: format!("d{id}"),
            tags: tags
                .into_iter()
                .filter(|(every, _)| rng.below(*every) == 0)
                .map(|(_, tag)| tag)
                .collect(),
            points: (0..count).map(|_| point(rng)).collect(),
        }
    }

    /// The same points in the 2D and the 3D field, on the ground.
    fn document(&self) -> Document {
        let builder = Document::builder().add_text("tag", self.tags.join(" "));
        match self.points.as_slice() {
            [] => builder.build(),
            [point] => builder
                .add_field("loc", DataValue::Geo(*point))
                .add_field("pos", DataValue::GeoEcef(ecef(point)))
                .build(),
            points => builder
                .add_geo_array("loc", points.to_vec())
                .add_geo_ecef_array("pos", points.iter().map(ecef).collect())
                .build(),
        }
    }

    /// The distance of the closest of the points.
    fn distance(&self, center: &DistanceCenter) -> Option<f64> {
        let distances = self.points.iter().map(|point| match center {
            DistanceCenter::Geo(center) => center.distance_to(point),
            DistanceCenter::Geo3d(center) => straight(center, &ecef(point)),
        });
        distances.min_by(f64::total_cmp)
    }
}

fn ecef(point: &GeoPoint) -> GeoEcefPoint {
    wgs84_to_ecef(point.lat, point.lon, 0.0)
}

fn straight(a: &GeoEcefPoint, b: &GeoEcefPoint) -> f64 {
    let (x, y, z) = (b.x - a.x, b.y - a.y, b.z - a.z);
    (x * x + y * y + z * z).sqrt()
}

/// How the point fields of a [`Corpus`] are kept.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Kept {
    /// With DocValues and a tree.
    Default,
    /// With DocValues and no tree.
    NotIndexed,
    /// With a tree and no DocValues.
    NoDocValues,
    /// Without DocValues in the last of the segments.
    SomeDocValues,
}

/// An engine of random documents, over several segments, with some deleted
/// and some written again.
struct Corpus {
    engine: Engine,
    /// The live documents, in the order they were written, which is that of
    /// their internal ids.
    live: Vec<Written>,
}

impl Corpus {
    const DOCS: u64 = 500;
    const SEGMENTS: u64 = 4;

    async fn new(kept: Kept, seed: u64) -> Corpus {
        let indexed = kept != Kept::NotIndexed;
        let doc_values = kept != Kept::NoDocValues;
        let geo = |doc_values| {
            FieldOption::Geo(GeoOption {
                indexed,
                stored: true,
                multi_valued: true,
                doc_values,
            })
        };
        let geo3d = |doc_values| {
            FieldOption::Geo3d(Geo3dOption {
                indexed,
                stored: true,
                multi_valued: true,
                doc_values,
            })
        };
        let schema = Schema::builder()
            .add_text_field("tag", TextOption::default())
            .add_field("loc", geo(doc_values))
            .add_field("pos", geo3d(doc_values))
            .build();
        let storage: Arc<dyn Storage> = Arc::new(MemoryStorage::new(Default::default()));
        let engine = Engine::new(storage.clone(), schema).await.unwrap();

        let mut rng = Rng(seed);
        let mut live: Vec<Written> = Vec::new();
        for segment in 0..Self::SEGMENTS {
            if kept == Kept::SomeDocValues && segment == Self::SEGMENTS - 1 {
                for (field, option) in [("loc", geo(false)), ("pos", geo3d(false))] {
                    engine
                        .update_field(field, option, UpdateFieldOptions::default())
                        .await
                        .unwrap();
                }
            }
            for id in (segment..Self::DOCS).step_by(Self::SEGMENTS as usize) {
                let written = Written::random(id, &mut rng);
                engine
                    .put_document(&written.id, written.document())
                    .await
                    .unwrap();
                live.push(written);
            }
            if segment == Self::SEGMENTS - 1 {
                // The last segment also holds documents of the others,
                // written again at other places.
                for _ in 0..40 {
                    let old = live.remove(rng.below(live.len() as u64) as usize);
                    if rng.below(2) == 0 {
                        engine.delete_documents(&old.id).await.unwrap();
                        continue;
                    }
                    let id = old.id[1..].parse().unwrap();
                    let written = Written::random(id, &mut rng);
                    engine
                        .put_document(&written.id, written.document())
                        .await
                        .unwrap();
                    live.push(written);
                }
            }
            engine.commit().await.unwrap();
        }
        let files = storage.list_files().unwrap();
        let segments = files
            .iter()
            .filter(|f| f.starts_with("lexical/") && f.ends_with(".cfs"))
            .count();
        assert_eq!(segments as u64, Self::SEGMENTS, "the lexical segments");
        Corpus { engine, live }
    }

    /// The documents with `tag` and their distances, in the order of a sort.
    fn sorted(
        &self,
        tag: &str,
        center: &DistanceCenter,
        order: SortOrder,
    ) -> Vec<(String, Option<f64>)> {
        let mut matches: Vec<(String, Option<f64>)> = self
            .live
            .iter()
            .filter(|written| written.tags.contains(&tag))
            .map(|written| (written.id.clone(), written.distance(center)))
            .collect();
        // A stable sort: equally far documents stay in the order they were
        // written.
        matches.sort_by(|(_, a), (_, b)| match (a, b) {
            (Some(a), Some(b)) if order == SortOrder::Asc => a.total_cmp(b),
            (Some(a), Some(b)) => b.total_cmp(a),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => Ordering::Equal,
        });
        matches
    }

    /// Compare every page of every sort with [`Self::sorted`], and add what
    /// differs to `wrong`.
    async fn compare(&self, label: &str, wrong: &mut Vec<String>) {
        for (place, &(lat, lon)) in CENTERS.iter().enumerate() {
            let center = GeoPoint::new(lat, lon);
            for (field, center) in [("loc", center.into()), ("pos", ecef(&center).into())] {
                for order in [SortOrder::Asc, SortOrder::Desc] {
                    for tag in ["common", "half", "scarce"] {
                        let want = self.sorted(tag, &center, order);
                        assert!(!want.is_empty(), "{tag} matches");
                        for (offset, limit) in [(0, 1), (0, 10), (10, 10), (37, 50), (0, 1_000)] {
                            // With a time limit, a search runs another way.
                            for timeout_ms in [None, Some(600_000)] {
                                let mut request = by_distance(field, center, order)
                                    .query_dsl(format!("tag:{tag}"))
                                    .offset(offset)
                                    .limit(limit)
                                    .track_total_hits(TrackTotalHits::Exact)
                                    .build();
                                request.lexical_options.timeout_ms = timeout_ms;
                                let response = self.engine.search(request).await.unwrap();
                                let got = hits(&response.results);
                                let total = response.total_hits.map(|total| total.value);
                                let page: Vec<_> =
                                    want.iter().skip(offset).take(limit).cloned().collect();
                                if got != page || total != Some(want.len() as u64) {
                                    wrong.push(format!(
                                        "{label}, {field} from place {place}, {order:?}, {tag}, \
                                         {offset}+{limit}, timeout {timeout_ms:?}: {:?} of \
                                         {total:?}, expected {:?} of {}",
                                        &got[..got.len().min(3)],
                                        &page[..page.len().min(3)],
                                        want.len()
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

fn by_distance(
    field: &str,
    center: impl Into<DistanceCenter>,
    order: SortOrder,
) -> SearchRequestBuilder {
    SearchRequestBuilder::new().sort_by(SortField::Distance {
        field: field.to_string(),
        center: center.into(),
        order,
    })
}

/// The ids and the distances of `results`.
fn hits(results: &[SearchResult]) -> Vec<(String, Option<f64>)> {
    results
        .iter()
        .map(|hit| (hit.id.clone(), hit.distance))
        .collect()
}

/// Every page of a sort, either way, is that of a brute force: over several
/// segments, past deleted and rewritten documents, for documents with no
/// point, which are last either way, and with several, whose closest counts,
/// for equally far documents, across the 180th meridian and around a pole, in
/// 2D and in 3D, however the field is kept.
#[tokio::test(flavor = "multi_thread")]
async fn a_sort_by_distance_is_that_of_a_brute_force() {
    let mut wrong = Vec::new();
    for (kept, seed) in [
        (Kept::Default, 1),
        (Kept::NotIndexed, 2),
        (Kept::NoDocValues, 3),
        (Kept::SomeDocValues, 4),
    ] {
        let corpus = Corpus::new(kept, seed).await;
        let without = corpus.live.iter().filter(|w| w.points.is_empty()).count();
        let several = corpus.live.iter().filter(|w| w.points.len() > 1).count();
        assert!(without > 20 && several > 40, "{without}, {several}");
        corpus.compare(&format!("{kept:?}"), &mut wrong).await;
    }
    assert!(wrong.is_empty(), "{} wrong: {wrong:#?}", wrong.len());
}

/// An embedder whose every vector is the same, for the vector clauses of a
/// query string.
#[derive(Debug)]
struct SameVector;

#[async_trait]
impl Embedder for SameVector {
    async fn embed(&self, _input: &EmbedInput<'_>) -> laurus::Result<Vector> {
        Ok(Vector::new(vec![1.0, 0.0]))
    }

    fn supported_input_types(&self) -> Vec<EmbedInputType> {
        vec![EmbedInputType::Text]
    }

    fn name(&self) -> &str {
        "same"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

fn schema() -> Schema {
    Schema::builder()
        .add_text_field("title", TextOption::default())
        .add_text_field("shop", TextOption::default())
        .add_float_field("price", FloatOption::default())
        .add_geo_field("loc", GeoOption::default())
        .add_geo3d_field("pos", Geo3dOption::default())
        .add_geo_field("unstored", GeoOption::default().stored(false))
        .add_geo3d_field("unstored3d", Geo3dOption::default().stored(false))
        .add_float_field("hidden", FloatOption::default().stored(false))
        .add_float_field("no_values", FloatOption::default().doc_values(false))
        .add_bytes_field("code", BytesOption::default())
        .add_flat_field("vec", FlatOption::new(2))
        .add_field(
            "tokens",
            FieldOption::MultiVector(MultiVectorOption::new(2)),
        )
        .build()
}

async fn empty_engine() -> Engine {
    Engine::builder(Arc::new(MemoryStorage::new(Default::default())), schema())
        .embedder(Arc::new(SameVector))
        .build()
        .await
        .unwrap()
}

/// Cafes on the equator, one degree of longitude apart from `a` on, and one
/// without a place, in two segments. `a` and `c` are of one shop.
async fn cafes() -> Engine {
    let engine = empty_engine().await;
    let cafe = |shop: &str, lon: Option<f64>, price: f64, turn: f32| {
        let builder = Document::builder()
            .add_text("title", "cafe")
            .add_text("shop", shop)
            .add_float("price", price)
            .add_float("hidden", price)
            .add_float("no_values", price)
            .add_bytes("code", vec![price as u8])
            .add_vector("vec", vec![turn.cos(), turn.sin()])
            .add_vector_array("tokens", vec![vec![turn.cos(), turn.sin()]]);
        match lon {
            Some(lon) => builder
                .add_geo("loc", 0.0, lon)
                .add_geo_ecef("pos", 3.0 * lon, 4.0 * lon, 0.0)
                .build(),
            None => builder.build(),
        }
    };
    let cafes = [
        ("a", cafe("one", Some(0.0), 3.0, 0.9)),
        ("b", cafe("two", Some(1.0), 1.0, 0.6)),
        ("c", cafe("one", Some(2.0), 2.0, 0.3)),
        ("d", cafe("two", None, 4.0, 0.0)),
    ];
    for (i, (id, document)) in cafes.into_iter().enumerate() {
        engine.put_document(id, document).await.unwrap();
        if i % 2 == 1 {
            engine.commit().await.unwrap();
        }
    }
    engine
}

/// The distance of each cafe from longitude 0 of the equator, within a
/// millimeter: a degree of it is 1/360 of a circle of 6,371,000 m.
fn assert_cafe_distances(results: &[SearchResult], label: &str) {
    let degree = 2.0 * std::f64::consts::PI * 6_371_000.0 / 360.0;
    for hit in results {
        let want = match hit.id.as_str() {
            "a" => Some(0.0),
            "b" => Some(degree),
            "c" => Some(2.0 * degree),
            _ => None,
        };
        let same = match (hit.distance, want) {
            (Some(got), Some(want)) => (got - want).abs() < 1e-3,
            (got, want) => got == want,
        };
        assert!(same, "{label}, {}: {:?}, {want:?}", hit.id, hit.distance);
    }
}

fn vectors() -> VectorSearchQuery {
    VectorSearchQuery::Vectors(vec![QueryVector {
        vector: Vector::new(vec![1.0, 0.0]),
        weight: 1.0,
        fields: Some(vec!["vec".to_string()]),
    }])
}

fn ids(results: &[SearchResult]) -> Vec<&str> {
    results.iter().map(|hit| hit.id.as_str()).collect()
}

const ORIGIN: GeoPoint = GeoPoint { lat: 0.0, lon: 0.0 };

/// Every kind of search returns each hit's distance when it is asked for it,
/// and ranks as it does without.
#[tokio::test(flavor = "multi_thread")]
async fn every_kind_of_search_returns_the_distances_it_is_asked_for() {
    let engine = cafes().await;
    let new = SearchRequestBuilder::new;
    let cafe = || LexicalSearchQuery::Obj(Box::new(TermQuery::new("title", "cafe")));
    let rescore = RescoreOptions::late_interaction("tokens", vec![Vector::new(vec![0.0, 1.0])]);
    type Make<'a> = Box<dyn Fn() -> SearchRequestBuilder + 'a>;
    let searches: Vec<(&str, usize, Make)> = vec![
        ("lexical", 4, Box::new(|| new().lexical_query(cafe()))),
        (
            "a query string",
            4,
            Box::new(|| new().query_dsl("title:cafe")),
        ),
        ("vector", 4, Box::new(|| new().vector_query(vectors()))),
        (
            "hybrid",
            4,
            Box::new(|| {
                new()
                    .lexical_query(cafe())
                    .vector_query(vectors())
                    .fusion_algorithm(FusionAlgorithm::RRF { k: 60.0 })
            }),
        ),
        (
            "a field's sort",
            4,
            Box::new(|| {
                new().lexical_query(cafe()).sort_by(SortField::Field {
                    name: "price".to_string(),
                    order: SortOrder::Asc,
                })
            }),
        ),
        (
            "grouped",
            2,
            Box::new(|| {
                new().lexical_query(cafe()).group_by(GroupBy {
                    field: "shop".to_string(),
                    group_size: 2,
                })
            }),
        ),
        (
            "rescored",
            4,
            Box::new(|| new().lexical_query(cafe()).rescore(rescore.clone())),
        ),
    ];
    for (label, count, search) in searches {
        let plain = engine.search(search().build()).await.unwrap().results;
        assert_eq!(plain.len(), count, "{label}");
        assert!(plain.iter().all(|hit| hit.distance.is_none()), "{label}");

        let request = search().distance("loc", ORIGIN).build();
        let measured = engine.search(request).await.unwrap().results;
        assert_eq!(ids(&measured), ids(&plain), "{label}");
        assert_cafe_distances(&measured, label);
        for (hit, plain) in measured.iter().zip(&plain) {
            assert_eq!(hit.score, plain.score, "{label}");
            assert_eq!(ids(&hit.inner_hits), ids(&plain.inner_hits), "{label}");
            assert_cafe_distances(&hit.inner_hits, label);
        }
        if label == "grouped" {
            assert!(measured.iter().all(|hit| hit.inner_hits.len() == 1));
        }

        // In 3D, a straight line: 5 m for each degree of longitude.
        let center = GeoEcefPoint::new(0.0, 0.0, 12.0);
        let request = search().distance("pos", center).build();
        for hit in engine.search(request).await.unwrap().results {
            let want = match hit.id.as_str() {
                "a" => Some(12.0),
                "b" => Some(13.0),
                "c" => Some(f64::from(10 * 10 + 12 * 12).sqrt()),
                _ => None,
            };
            assert_eq!(hit.distance, want, "{label}, {}", hit.id);
        }
    }
}

/// A grouped search by distance ranks each group by its closest document, and
/// its inner hits by their distance, which every hit has.
#[tokio::test(flavor = "multi_thread")]
async fn a_grouped_sort_by_distance_ranks_the_groups_by_their_closest() {
    let engine = cafes().await;
    let mut group_by = GroupBy::new("shop");
    group_by.group_size = 2;
    let request = by_distance("loc", GeoPoint::new(0.0, 0.9), SortOrder::Asc)
        .query_dsl("title:cafe")
        .group_by(group_by)
        .build();
    let results = engine.search(request).await.unwrap().results;
    let groups: Vec<(&str, Vec<&str>)> = results
        .iter()
        .map(|hit| (hit.id.as_str(), ids(&hit.inner_hits)))
        .collect();
    assert_eq!(groups, [("b", vec!["d"]), ("a", vec!["c"])]);
    for group in &results {
        let (leader, inner) = (group.distance, group.inner_hits[0].distance);
        match group.id.as_str() {
            "b" => assert!(leader.is_some_and(|m| m < 12_000.0) && inner.is_none()),
            _ => assert!(leader.is_some() && leader < inner, "{leader:?}, {inner:?}"),
        }
    }
}

/// A search that sorts by distance returns that distance, unless it is asked
/// for another, and one that sorts by a field returns none.
#[tokio::test(flavor = "multi_thread")]
async fn a_sort_by_distance_returns_it_unless_another_is_asked_for() {
    let engine = cafes().await;
    let farthest = || {
        by_distance("loc", ORIGIN, SortOrder::Desc)
            .query_dsl("title:cafe")
            .limit(10)
    };
    let results = engine.search(farthest().build()).await.unwrap().results;
    assert_eq!(ids(&results), ["c", "b", "a", "d"]);
    assert_cafe_distances(&results, "the sort's");

    let center = GeoEcefPoint::new(0.0, 0.0, 0.0);
    let request = farthest().distance("pos", center).build();
    let results = engine.search(request).await.unwrap().results;
    let distances = [
        ("c", Some(10.0)),
        ("b", Some(5.0)),
        ("a", Some(0.0)),
        ("d", None),
    ];
    assert_eq!(
        hits(&results),
        distances.map(|(id, distance)| (id.to_string(), distance))
    );

    let request = SearchRequestBuilder::new()
        .query_dsl("title:cafe")
        .sort_by(SortField::Field {
            name: "price".to_string(),
            order: SortOrder::Asc,
        })
        .build();
    let results = engine.search(request).await.unwrap().results;
    assert_eq!(results.len(), 4);
    assert!(results.iter().all(|hit| hit.distance.is_none()));
}

/// The distance of a hit is the one that the sort ranked it by, also where
/// its document shows another point: a field that was deleted and added again
/// is empty to a search, but documents written before still return its old
/// values.
#[tokio::test(flavor = "multi_thread")]
async fn a_hit_has_the_distance_it_was_ranked_by() {
    let engine = cafes().await;
    engine.delete_field("loc").await.unwrap();
    engine
        .add_field("loc", FieldOption::Geo(GeoOption::default()))
        .await
        .unwrap();
    let new = Document::builder()
        .add_text("title", "cafe")
        .add_geo("loc", 0.0, 50.0)
        .build();
    engine.put_document("new", new).await.unwrap();
    engine.commit().await.unwrap();

    for order in [SortOrder::Asc, SortOrder::Desc] {
        let sorted = || by_distance("loc", ORIGIN, order).query_dsl("title:cafe");
        // Asking for the distance that it sorts by is no different.
        for request in [sorted(), sorted().distance("loc", ORIGIN)] {
            let results = engine.search(request.build()).await.unwrap().results;
            assert_eq!(ids(&results), ["new", "a", "b", "c", "d"], "{order:?}");
            let shown = results[1].document.as_ref().unwrap().get_field("loc");
            assert!(shown.is_some(), "a returns its old point");
            let distances: Vec<bool> = results.iter().map(|hit| hit.distance.is_some()).collect();
            assert_eq!(distances, [true, false, false, false, false], "{order:?}");
        }
    }
}

/// The results of a collation that replace a search's are sorted and measured
/// as the search asked.
#[tokio::test(flavor = "multi_thread")]
async fn a_corrected_search_is_sorted_and_measured_too() {
    let engine = cafes().await;
    let correct = || SpellCorrection {
        field: Some("title".to_string()),
        replace_below: 1,
        ..Default::default()
    };
    let request = by_distance("loc", ORIGIN, SortOrder::Desc)
        .query_dsl("title:cafw")
        .spell_correction(correct())
        .track_total_hits(TrackTotalHits::Exact)
        .build();
    let results = engine.search(request).await.unwrap().results;
    assert_eq!(ids(&results), ["c", "b", "a", "d"]);
    assert_cafe_distances(&results, "sorted");

    let request = SearchRequestBuilder::new()
        .query_dsl("title:cafw")
        .spell_correction(correct())
        .track_total_hits(TrackTotalHits::Exact)
        .distance("loc", ORIGIN)
        .build();
    let results = engine.search(request).await.unwrap().results;
    assert_eq!(results.len(), 4);
    assert_cafe_distances(&results, "measured");
}

/// A `filter_query` and `min_score` apply to a search sorted by distance.
#[tokio::test(flavor = "multi_thread")]
async fn a_sort_by_distance_ranks_only_the_matches() {
    let engine = cafes().await;
    let sorted = || by_distance("loc", ORIGIN, SortOrder::Desc).query_dsl("title:cafe");
    let request = sorted()
        .filter_query(Box::new(TermQuery::new("shop", "one")))
        .build();
    let results = engine.search(request).await.unwrap().results;
    assert_eq!(ids(&results), ["c", "a"]);

    let request = sorted().lexical_min_score(1e6).build();
    assert!(engine.search(request).await.unwrap().results.is_empty());
}

/// What a distance cannot be measured from is an error before the search
/// runs, whether the index has documents and whatever the limit.
#[tokio::test(flavor = "multi_thread")]
async fn a_distance_that_cannot_be_measured_is_an_error() {
    let geo = |lat, lon| DistanceCenter::Geo(GeoPoint { lat, lon });
    let ecef = |x, y, z| DistanceCenter::Geo3d(GeoEcefPoint::new(x, y, z));
    let (nan, infinity) = (f64::NAN, f64::INFINITY);
    let invalid: [(&str, DistanceCenter, &str); 18] = [
        ("nowhere", geo(0.0, 0.0), "unknown field 'nowhere'"),
        ("_id", geo(0.0, 0.0), "unknown field '_id'"),
        ("price", geo(0.0, 0.0), "field 'price' holds no points"),
        ("vec", ecef(0.0, 0.0, 0.0), "field 'vec' holds no points"),
        (
            "unstored",
            geo(0.0, 0.0),
            "Geo field 'unstored' is not stored",
        ),
        (
            "unstored3d",
            ecef(0.0, 0.0, 0.0),
            "Geo3d field 'unstored3d' is not stored",
        ),
        ("loc", ecef(0.0, 0.0, 0.0), "field 'loc' is a Geo field"),
        ("pos", geo(0.0, 0.0), "field 'pos' is a Geo3d field"),
        ("loc", geo(90.1, 0.0), "latitude must be between -90 and 90"),
        ("loc", geo(-90.1, 0.0), "got -90.1"),
        ("loc", geo(nan, 0.0), "latitude must be between -90 and 90"),
        (
            "loc",
            geo(0.0, 180.1),
            "longitude must be between -180 and 180",
        ),
        ("loc", geo(0.0, -180.1), "got -180.1"),
        ("loc", geo(0.0, infinity), "got inf"),
        ("loc", geo(0.0, nan), "got NaN"),
        ("pos", ecef(nan, 0.0, 0.0), "center's x must be finite"),
        ("pos", ecef(0.0, infinity, 0.0), "center's y must be finite"),
        (
            "pos",
            ecef(0.0, 0.0, -infinity),
            "center's z must be finite",
        ),
    ];
    let mut wrong = Vec::new();
    for engine in [empty_engine().await, cafes().await] {
        for limit in [0, 10] {
            let base = || {
                SearchRequestBuilder::new()
                    .query_dsl("title:cafe")
                    .limit(limit)
            };
            for &(field, center, want) in &invalid {
                let sort_by = SortField::Distance {
                    field: field.to_string(),
                    center,
                    order: SortOrder::Asc,
                };
                for (option, request) in [
                    ("sort_by", base().sort_by(sort_by).build()),
                    ("distance", base().distance(field, center).build()),
                ] {
                    expect_invalid(&engine, request, &[option, want], &mut wrong).await;
                }
            }
            // The points of a field have no order of their own.
            for field in ["loc", "pos", "unstored"] {
                for order in [SortOrder::Asc, SortOrder::Desc] {
                    let request = base()
                        .sort_by(SortField::Field {
                            name: field.to_string(),
                            order,
                        })
                        .build();
                    let want = ["sort_by", field, "give a center"];
                    expect_invalid(&engine, request, &want, &mut wrong).await;
                }
            }
            let request = base()
                .sort_by(SortField::Distance {
                    field: "loc".to_string(),
                    center: ORIGIN.into(),
                    order: SortOrder::Asc,
                })
                .rescore(RescoreOptions::late_interaction(
                    "tokens",
                    vec![Vector::new(vec![0.0, 1.0])],
                ))
                .build();
            let want = ["rescore", "a field or a distance"];
            expect_invalid(&engine, request, &want, &mut wrong).await;
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A sort by a field that a search cannot sort by is an error before the
/// search runs, whether the index has documents and whatever the limit: it
/// used to leave the hits in the order of their document ids.
#[tokio::test(flavor = "multi_thread")]
async fn a_sort_by_a_field_without_values_to_sort_by_is_an_error() {
    let invalid = [
        ("prise", "unknown field 'prise'"),
        ("", "unknown field ''"),
        ("vec", "field 'vec' holds vectors"),
        ("tokens", "field 'tokens' holds vectors"),
        ("hidden", "field 'hidden' is not stored"),
    ];
    let by = |field: &str, order, limit| {
        SearchRequestBuilder::new()
            .query_dsl("title:cafe")
            .limit(limit)
            .sort_by(SortField::Field {
                name: field.to_string(),
                order,
            })
            .build()
    };
    let mut wrong = Vec::new();
    for engine in [empty_engine().await, cafes().await] {
        for limit in [0, 10] {
            for (field, want) in invalid {
                for order in [SortOrder::Asc, SortOrder::Desc] {
                    let want = ["sort_by", want];
                    expect_invalid(&engine, by(field, order, limit), &want, &mut wrong).await;
                }
            }
        }
    }

    // The fields that hold values to sort by do sort.
    let engine = cafes().await;
    for (field, ascending) in [
        ("price", ["b", "c", "a", "d"]),
        ("no_values", ["b", "c", "a", "d"]),
        ("code", ["b", "c", "a", "d"]),
        ("_id", ["a", "b", "c", "d"]),
    ] {
        for order in [SortOrder::Asc, SortOrder::Desc] {
            let mut want = ascending;
            if order == SortOrder::Desc {
                want.reverse();
            }
            match engine.search(by(field, order, 10)).await {
                Ok(found) if ids(&found.results) == want => {}
                other => wrong.push(format!(
                    "{field}, {order:?}: {:?}",
                    other.map(|r| hits(&r.results))
                )),
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Add to `wrong` a request that does not fail as invalid with a message that
/// holds each of `want`.
async fn expect_invalid(
    engine: &Engine,
    request: SearchRequest,
    want: &[&str],
    wrong: &mut Vec<String>,
) {
    match engine.search(request).await {
        Err(LaurusError::InvalidArgument(message))
            if want.iter().all(|part| message.contains(part)) => {}
        other => wrong.push(format!("{want:?}: {:?}", other.map(|r| hits(&r.results)))),
    }
}

/// A search with a vector part ranks by score, so it takes no other order: it
/// is an error, where it used to be ignored.
#[tokio::test(flavor = "multi_thread")]
async fn a_search_with_a_vector_part_takes_no_sort() {
    let cafe = || LexicalSearchQuery::Obj(Box::new(TermQuery::new("title", "cafe")));
    let hybrid = |mode| SearchQuery::Hybrid {
        lexical: cafe(),
        vector: vectors(),
        mode,
    };
    let dsl = |dsl: &str| SearchQuery::Dsl(dsl.to_string());
    let with_vectors = |vectors| SearchQuery::DslWithVectors {
        dsl: "title:cafe".to_string(),
        vectors,
    };
    let queries: [(&str, &dyn Fn() -> SearchQuery, bool); 8] = [
        ("lexical", &|| SearchQuery::Lexical(cafe()), true),
        ("a query string", &|| dsl("title:cafe"), true),
        (
            "a query string and no vector",
            &|| with_vectors(VectorSearchQuery::Vectors(Vec::new())),
            true,
        ),
        ("vector", &|| SearchQuery::Vector(vectors()), false),
        ("union", &|| hybrid(HybridMode::Union), false),
        ("intersection", &|| hybrid(HybridMode::Intersection), false),
        ("a vector clause", &|| dsl("title:cafe vec:\"near\""), false),
        (
            "a query string and a vector",
            &|| with_vectors(vectors()),
            false,
        ),
    ];
    let sorts = [
        SortField::Distance {
            field: "loc".to_string(),
            center: ORIGIN.into(),
            order: SortOrder::Desc,
        },
        SortField::Field {
            name: "price".to_string(),
            order: SortOrder::Asc,
        },
    ];
    let mut wrong = Vec::new();
    for engine in [empty_engine().await, cafes().await] {
        for (label, query, takes_a_sort) in &queries {
            for sort_by in &sorts {
                let mut request = SearchRequest {
                    query: query(),
                    ..Default::default()
                };
                request.lexical_options.sort_by = sort_by.clone();
                if *takes_a_sort {
                    if let Err(error) = engine.search(request).await {
                        wrong.push(format!("{label}: {error}"));
                    }
                } else {
                    let want = ["sort_by", "a vector query"];
                    expect_invalid(&engine, request, &want, &mut wrong).await;
                }
            }
            // By score, each of them runs.
            let request = SearchRequest {
                query: query(),
                distance: Some(DistanceFrom::new("loc", ORIGIN)),
                ..Default::default()
            };
            if let Err(error) = engine.search(request).await {
                wrong.push(format!("{label}, by score: {error}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
