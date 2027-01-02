"""Integration tests for `GeoNearestQuery` (Issue #2142).

Covers the hits, their order and their scores, the same hits from the DSL,
what the clauses of a `BooleanQuery` and the filter of a `SearchRequest` do
to the `k` documents, the largest distance, and the centers rejected when
the query is built.

The two places nearest to the center are bars, so that the nearest cafes are
found only among the cafes. "mirror" is at the center with its latitude and
longitude swapped.
"""

import math

import pytest
import laurus


CENTER = (10.0, 30.0)

# How far each place is from the center is in the comment, in meters.
PLACES = {
    "bar_near": ("bar", 10.001, 30.0),  # 111
    "bar_next": ("bar", 10.0, 30.002),  # 219
    "cafe_closed": ("cafe closed", 10.003, 30.0),  # 334
    "cafe_near": ("cafe", 10.0, 30.004),  # 438
    "cafe_next": ("cafe", 10.005, 30.0),  # 556
    "cafe_far": ("cafe", 10.1, 30.0),  # 11,119
    "mirror": ("cafe", 30.0, 10.0),
}
CAFES = {doc_id for doc_id, (kind, _, _) in PLACES.items() if kind.startswith("cafe")}


@pytest.fixture
def index():
    schema = laurus.Schema()
    schema.add_text_field("kind")
    schema.add_geo_field("location")
    idx = laurus.Index(schema=schema)
    for doc_id, (kind, lat, lon) in PLACES.items():
        idx.put_document(doc_id, {"kind": kind, "location": {"lat": lat, "lon": lon}})
    idx.commit()
    return idx


def nearest(k, **kwargs):
    return laurus.GeoNearestQuery.k_nearest("location", *CENTER, k, **kwargs)


def kind(term):
    return laurus.TermQuery("kind", term)


def ranked(index, query):
    return [r.id for r in index.search(query, limit=20).results]


def test_the_nearest_come_first(index):
    results = index.search(nearest(3), limit=20).results
    assert [r.id for r in results] == ["bar_near", "bar_next", "cafe_closed"]
    km = 6371.0 * math.radians(0.001)
    assert results[0].score == pytest.approx(1 / (1 + km), abs=1e-6)
    km = 6371.0 * math.radians(0.003)
    assert results[2].score == pytest.approx(1 / (1 + km), abs=1e-6)


def test_the_dsl_gives_the_same_hits(index):
    dsl = ranked(index, "location:geo_nearest(10, 30, 4)")
    assert dsl == ["bar_near", "bar_next", "cafe_closed", "cafe_near"]
    assert dsl == ranked(index, nearest(4))


def test_must_and_must_not_narrow_the_documents(index):
    query = laurus.BooleanQuery()
    query.must(kind("cafe"))
    query.must_not(kind("closed"))
    query.must(nearest(2))
    assert ranked(index, query) == ["cafe_near", "cafe_next"]


def test_should_does_not_narrow_the_documents(index):
    query = laurus.BooleanQuery()
    query.should(kind("cafe"))
    query.must(nearest(2))
    assert ranked(index, query) == ["bar_near", "bar_next"]


def test_the_nearest_are_left_out_by_must_not(index):
    query = laurus.BooleanQuery()
    query.must(kind("cafe"))
    query.must_not(nearest(1))
    assert set(ranked(index, query)) == CAFES - {"cafe_closed"}


def test_the_filter_of_a_request_narrows_the_documents(index):
    request = laurus.SearchRequest(
        lexical_query=nearest(2), filter_query=kind("cafe"), limit=20
    )
    assert ranked(index, request) == ["cafe_closed", "cafe_near"]


def test_the_nearest_as_a_filter(index):
    # The filter picks its 3 documents on its own: 2 bars and a cafe.
    request = laurus.SearchRequest(
        lexical_query=kind("cafe"), filter_query=nearest(3), limit=20
    )
    assert ranked(index, request) == ["cafe_closed"]


def test_max_radius_leaves_out_what_is_farther(index):
    assert ranked(index, nearest(10, max_radius_m=300.0)) == ["bar_near", "bar_next"]
    assert ranked(index, nearest(10, max_radius_m=None)) == list(PLACES)
    assert ranked(index, nearest(10)) == list(PLACES)


@pytest.mark.parametrize(
    "lat, lon, message",
    [
        (95.0, 0.0, "latitude: 95"),
        (0.0, -181.0, "longitude: -181"),
        (math.nan, 0.0, "latitude: NaN"),
    ],
)
def test_an_invalid_center_is_rejected_when_built(lat, lon, message):
    with pytest.raises(ValueError, match=message):
        laurus.GeoNearestQuery.k_nearest("location", lat, lon, 10)


def test_the_repr():
    assert repr(nearest(5)) == (
        "GeoNearestQuery.k_nearest(field='location', lat=10, lon=30, k=5)"
    )
