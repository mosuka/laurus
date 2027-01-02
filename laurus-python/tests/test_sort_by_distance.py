"""Integration tests for `SortBy` and `DistanceFrom` (Issue #2143).

Covers the order and the distances for a Geo and a Geo3d field, the order by
the value of a field, the distance returned without an order (beside a vector
query and in the hits of a group too), the methods that take both, and the
values they refuse.

The places are added in none of the orders the tests expect. "twin" has two
points, and "nowhere" has none.
"""

import math

import pytest
import laurus


CENTER = {"lat": 10.0, "lon": 30.0}
ORIGIN = {"x": 0.0, "y": 0.0, "z": 0.0}


def north(*degrees):
    """The points this many degrees north of the center."""
    return [{"lat": 10.0 + d, "lon": 30.0} for d in degrees]


def meters(degrees):
    return 6_371_000.0 * math.radians(degrees)


# The kind, the year, the points, the position (5, 50, 300 or 2,000 m from
# the origin) and the vector of each place.
PLACES = {
    "far": ("cafe", 2002, north(0.1), {"x": 0.0, "y": 0.0, "z": 300.0}, [1.0, 0.0]),
    "near": ("cafe", 2003, north(0.001), {"x": 3.0, "y": 4.0, "z": 0.0}, [0.0, 1.0]),
    "nowhere": ("cafe", 2000, None, None, [0.9, 0.1]),
    "twin": ("cafe", 2004, north(1.0, 0.05), {"x": 2000.0, "y": 0.0, "z": 0.0}, [0.5, 0.5]),
    "mid": ("cafe", 2001, north(0.01), {"x": 0.0, "y": 30.0, "z": 40.0}, [0.6, 0.4]),
    "bar": ("bar", 1999, north(0.0), ORIGIN, [0.1, 0.9]),
}
# The distance of each cafe, the nearest first.
DISTANCES = {
    "near": meters(0.001),
    "mid": meters(0.01),
    "twin": meters(0.05),
    "far": meters(0.1),
    "nowhere": None,
}
POSITIONS = {"near": 5.0, "mid": 50.0, "far": 300.0, "twin": 2000.0, "nowhere": None}


@pytest.fixture(scope="module")
def index():
    schema = laurus.Schema()
    schema.add_text_field("kind")
    schema.add_integer_field("year")
    schema.add_geo_field("location", multi_valued=True)
    schema.add_geo_field("unstored", stored=False)
    schema.add_geo3d_field("position")
    schema.add_flat_field("vec", 2)
    idx = laurus.Index(schema=schema)
    for doc_id, (kind, year, location, position, vec) in PLACES.items():
        doc = {"kind": kind, "year": year, "vec": vec}
        if location is not None:
            doc["location"] = location
            doc["unstored"] = location[0]
            doc["position"] = position
        idx.put_document(doc_id, doc)
        # Two segments, so that the order is merged from both.
        if doc_id == "nowhere":
            idx.commit()
    idx.commit()
    return idx


def near(**kwargs):
    return laurus.SortBy("location", center=CENTER, **kwargs)


def from_center():
    return laurus.DistanceFrom("location", CENTER)


def assert_distances(results, expected):
    """The results are `expected`, ids with their distances, in this order."""
    assert [r.id for r in results] == list(expected)
    for result in results:
        distance = expected[result.id]
        if distance is None:
            assert result.distance is None
        else:
            assert result.distance == pytest.approx(distance, abs=1e-6)


def test_the_nearest_come_first_with_their_distances(index):
    results = index.search("kind:cafe", sort_by=near()).results
    assert_distances(results, DISTANCES)


def test_the_farthest_come_first_when_descending(index):
    # "twin" counts with its closest point, and "nowhere" is still last.
    results = index.search("kind:cafe", sort_by=near(order="desc")).results
    order = ["far", "twin", "mid", "near", "nowhere"]
    assert_distances(results, {doc_id: DISTANCES[doc_id] for doc_id in order})


def test_a_geo3d_field_is_measured_in_a_straight_line(index):
    sort_by = laurus.SortBy("position", center=ORIGIN)
    results = index.search("kind:cafe", sort_by=sort_by).results
    assert_distances(results, POSITIONS)


def test_the_pages_follow_the_order(index):
    page = index.search("kind:cafe", limit=2, offset=1, sort_by=near()).results
    assert_distances(page, {doc_id: DISTANCES[doc_id] for doc_id in ["mid", "twin"]})


@pytest.mark.parametrize(
    "order, expected",
    [
        (None, ["nowhere", "mid", "far", "near", "twin"]),
        ("ASC", ["nowhere", "mid", "far", "near", "twin"]),
        ("desc", ["twin", "near", "far", "mid", "nowhere"]),
    ],
)
def test_a_field_orders_by_its_value(index, order, expected):
    sort_by = laurus.SortBy("year", **({"order": order} if order else {}))
    results = index.search("kind:cafe", sort_by=sort_by).results
    assert [r.id for r in results] == expected
    assert {r.distance for r in results} == {None}


def test_a_distance_does_not_order_the_results(index):
    plain = index.search("kind:cafe").results
    assert {r.distance for r in plain} == {None}
    results = index.search("kind:cafe", distance=from_center()).results
    order = [r.id for r in plain]
    assert order != list(DISTANCES)
    assert_distances(results, {doc_id: DISTANCES[doc_id] for doc_id in order})


def test_a_distance_beside_a_vector_query(index):
    query = laurus.VectorQuery("vec", [1.0, 0.0])
    results = index.search(query, limit=3, distance=from_center()).results
    order = ["far", "nowhere", "mid"]
    assert_distances(results, {doc_id: DISTANCES[doc_id] for doc_id in order})


def test_the_hits_of_a_group_have_their_distances(index):
    results = index.search(
        "kind:cafe",
        group_by=laurus.GroupBy("kind", group_size=5),
        distance=from_center(),
    ).results
    assert len(results) == 1
    hits = [results[0], *results[0].inner_hits]
    assert sorted(hit.id for hit in hits) == sorted(DISTANCES)
    assert_distances(hits, {hit.id: DISTANCES[hit.id] for hit in hits})


def test_a_distance_wins_over_the_center_of_the_order(index):
    distance = laurus.DistanceFrom("position", ORIGIN)
    results = index.search("kind:cafe", sort_by=near(), distance=distance).results
    assert_distances(results, {doc_id: POSITIONS[doc_id] for doc_id in DISTANCES})


def test_a_request_and_a_batch_take_both(index):
    request = laurus.SearchRequest(
        lexical_query=laurus.TermQuery("kind", "cafe"),
        sort_by=near(order="desc"),
        distance=laurus.DistanceFrom("position", ORIGIN),
    )
    order = ["far", "twin", "mid", "near", "nowhere"]
    expected = {doc_id: POSITIONS[doc_id] for doc_id in order}
    assert_distances(index.search(request).results, expected)

    # The request in the batch keeps its own.
    by_year = laurus.SortBy("year")
    batch = index.search_batch(
        ["kind:cafe", request], sort_by=by_year, distance=from_center()
    )
    order = ["nowhere", "mid", "far", "near", "twin"]
    assert_distances(batch[0].results, {doc_id: DISTANCES[doc_id] for doc_id in order})
    assert_distances(batch[1].results, expected)


def test_the_accessors_and_the_repr():
    sort_by = laurus.SortBy("location", order="DESC", center=CENTER)
    assert (sort_by.field, sort_by.order, sort_by.center) == ("location", "desc", CENTER)
    assert repr(sort_by) == (
        "SortBy(field='location', order='desc', center={'lat': 10.0, 'lon': 30.0})"
    )
    by_year = laurus.SortBy("year")
    assert (by_year.order, by_year.center) == ("asc", None)
    assert repr(by_year) == "SortBy(field='year', order='asc', center=None)"

    distance = laurus.DistanceFrom("position", ORIGIN)
    assert (distance.field, distance.center) == ("position", ORIGIN)
    assert repr(distance) == (
        "DistanceFrom(field='position', center={'x': 0.0, 'y': 0.0, 'z': 0.0})"
    )


@pytest.mark.parametrize(
    "center, error, message",
    [
        ((10.0, 30.0), TypeError, 'center must be a dict with the keys "lat" and "lon"'),
        ([{"lat": 95.0, "lon": 0.0}], TypeError, "got list"),
        ({"lat": 10.0}, ValueError, "center: "),
        ({"lat": 95.0, "lon": 0.0}, ValueError, "latitude: 95"),
        ({"lat": "x", "lon": 0.0}, ValueError, "center: "),
    ],
)
def test_an_invalid_center_is_rejected_when_built(center, error, message):
    for build in (
        lambda: laurus.SortBy("location", center=center),
        lambda: laurus.DistanceFrom("location", center),
    ):
        with pytest.raises(error) as raised:
            build()
        assert message in str(raised.value)


def test_an_unknown_order_is_rejected_when_built():
    with pytest.raises(ValueError, match='unknown sort order "down"'):
        laurus.SortBy("year", order="down")


def test_a_value_of_another_class_is_rejected(index):
    with pytest.raises(TypeError):
        index.search("kind:cafe", sort_by="year")
    with pytest.raises(TypeError):
        index.search("kind:cafe", distance=near())


@pytest.mark.parametrize(
    "option, field, center, message",
    [
        ("sort_by", "yaer", None, "unknown field 'yaer'"),
        ("sort_by", "location", None, "give a center"),
        ("sort_by", "unstored", CENTER, "is not stored"),
        ("sort_by", "position", CENTER, "is a Geo3d field"),
        ("distance", "year", CENTER, "holds no points"),
        ("distance", "location", ORIGIN, "is a Geo field"),
    ],
)
def test_the_engine_refuses_a_field_it_cannot_use(index, option, field, center, message):
    build = laurus.SortBy if option == "sort_by" else laurus.DistanceFrom
    kwargs = {option: build(field, center=center)}
    with pytest.raises(ValueError) as raised:
        index.search("kind:cafe", **kwargs)
    assert message in str(raised.value)


def test_a_vector_query_cannot_be_sorted(index):
    with pytest.raises(ValueError, match="cannot be combined with a vector query"):
        index.search(laurus.VectorQuery("vec", [1.0, 0.0]), sort_by=near())
