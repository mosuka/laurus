"""Spelling suggestions through `Index.suggest` (Issue #1945)."""

import pytest
import laurus

# The `body` of each document: "search" is in 2 of them, "engine" in 2 and
# the misspelling "engin" in 1.
BODIES = ["search engine", "search index", "engine room", "engin"]


@pytest.fixture
def index():
    """An in-memory index of BODIES, with an Integer field `count`."""
    schema = laurus.Schema()
    schema.add_text_field("body")
    schema.add_integer_field("count")
    idx = laurus.Index(schema=schema)
    for i, body in enumerate(BODIES):
        idx.put_document(f"doc{i}", {"body": body})
    idx.commit()
    return idx


def words(response):
    """The suggested words of each token, in order."""
    return [[s["word"] for s in token["suggestions"]] for token in response["tokens"]]


def test_each_token_gets_its_suggestions(index):
    response = index.suggest("body", "serch engne")
    tokens = response["tokens"]
    assert [(t["token"], t["start_offset"], t["end_offset"]) for t in tokens] == [
        ("serch", 0, 5),
        ("engne", 6, 11),
    ]
    assert words(response) == [["search"], ["engine", "engin"]]
    search = tokens[0]["suggestions"][0]
    # "search" is 1 edit from "serch", whose length is 5, and is in 2
    # documents.
    assert search["score"] == pytest.approx(0.8)
    assert search["freq"] == 2


def test_a_token_without_suggestions_is_listed(index):
    # Each token names its field, as a search's spell correction does
    # (Issue #1960).
    assert index.suggest("body", "search") == {
        "tokens": [
            {
                "field": "body",
                "token": "search",
                "start_offset": 0,
                "end_offset": 6,
                "suggestions": [],
            }
        ]
    }
    assert index.suggest("body", "") == {"tokens": []}


def test_the_settings_reach_the_engine(index):
    # "engin" is in the index, so by default it gets no suggestions.
    assert words(index.suggest("body", "engin")) == [[]]
    for mode in ["always", "MORE_POPULAR"]:
        assert words(index.suggest("body", "engin", suggest_mode=mode)) == [["engine"]]
    # "engine", in 2 documents, gets "engin", in 1, only in the mode that
    # suggests words fewer documents hold.
    held = {"max_query_frequency": 3}
    assert words(index.suggest("body", "engine", suggest_mode="always", **held)) == [["engin"]]
    assert words(index.suggest("body", "engine", suggest_mode="more_popular", **held)) == [[]]
    # "search" is 2 edits from "serh".
    assert words(index.suggest("body", "serh")) == [["search"]]
    assert words(index.suggest("body", "serh", max_edits=1)) == [[]]
    # No term starts as "angine" does; with no shared prefix, "engine" is 1
    # edit away ("engin", 2 edits away, still has to share the first code
    # point).
    assert words(index.suggest("body", "angine")) == [[]]
    assert words(index.suggest("body", "angine", min_prefix=0)) == [["engine"]]
    # "engin" is 1 edit from "engim" and in 1 document; "engine" is 2 edits
    # away and in 2 documents.
    assert words(index.suggest("body", "engim")) == [["engin", "engine"]]
    assert words(index.suggest("body", "engim", num_sug=1)) == [["engin"]]
    assert words(index.suggest("body", "engim", comparator="frequency")) == [["engine", "engin"]]
    # Issue #1994: "engine" scores 0.6 by the internal distance, under an
    # accuracy of 0.7, and 0.89 by Jaro-Winkler.
    assert words(index.suggest("body", "engim", accuracy=0.7)) == [["engin"]]
    assert words(
        index.suggest("body", "engim", accuracy=0.7, string_distance="JARO_WINKLER")
    ) == [["engin", "engine"]]
    # The other settings reach it too: none of these changes the default's
    # suggestions, and each is checked by the engine below.
    assert words(
        index.suggest(
            "body",
            "engim",
            min_prefix=1,
            max_inspections=5,
            accuracy=0.5,
            threshold_frequency=0,
            min_query_length=4,
            max_query_length=10,
        )
    ) == [["engin", "engine"]]
    assert words(index.suggest("body", "engim", min_query_length=6)) == [[]]
    assert words(index.suggest("body", "engim", max_query_length=4, min_query_length=2)) == [[]]
    assert words(index.suggest("body", "engim", accuracy=0.7)) == [["engin"]]
    assert words(index.suggest("body", "engim", threshold_frequency=1)) == [["engine"]]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"num_sug": 0}, "num_sug must be 1 or more"),
        ({"max_inspections": 0}, "max_inspections must be 1 or more"),
        ({"max_edits": 3}, "max_edits"),
        ({"accuracy": float("nan")}, "accuracy must be finite"),
        ({"suggest_mode": "missing"}, 'unknown suggest mode "missing"'),
        ({"comparator": "sort"}, 'unknown comparator "sort"'),
        ({"string_distance": "hamming"}, 'unknown string distance "hamming"'),
    ],
)
def test_an_invalid_setting_is_a_value_error(index, kwargs, message):
    with pytest.raises(ValueError, match=message):
        index.suggest("body", "serch", **kwargs)


def test_a_field_that_is_not_an_indexed_text_field_is_refused(index):
    for field, message in [
        ("nope", "unknown field 'nope'"),
        ("_id", "holds the document ids"),
        ("count", "is not a Text field"),
    ]:
        with pytest.raises(ValueError, match=message):
            index.suggest(field, "serch")


def test_an_unknown_keyword_or_a_negative_count_is_refused(index):
    with pytest.raises(TypeError, match="size"):
        index.suggest("body", "serch", size=3)
    # A count is an int from 0 to 4294967295, as over the server.
    for value in [-1, 2**32]:
        with pytest.raises(OverflowError):
            index.suggest("body", "serch", num_sug=value)
    with pytest.raises(TypeError):
        index.suggest("body", "serch", num_sug=2.9)
