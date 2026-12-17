"""The spell correction of a search's query string (Issue #1960), with
several collations (Issue #1991)."""

import math

import pytest
import laurus

# The `body` of each document, as in test_suggest.py: "search" is in 2 of
# them, "engine" in 2 and the misspelling "engin" in 1.
BODIES = ["search engine", "search index", "engine room", "engin"]


@pytest.fixture
def index():
    """An in-memory index of BODIES, `body` its default field, with an
    Integer field `count`."""
    schema = laurus.Schema()
    schema.add_text_field("body")
    schema.add_integer_field("count")
    schema.set_default_fields(["body"])
    idx = laurus.Index(schema=schema)
    for i, body in enumerate(BODIES):
        idx.put_document(f"doc{i}", {"body": body})
    idx.commit()
    return idx


def words(response):
    """The suggested words of each word of the query, in order."""
    return [
        [s["word"] for s in token["suggestions"]]
        for token in response.spell_correction.suggestions
    ]


def corrected(index, query, **settings):
    """The words `query` gets with the correction's `settings`."""
    return words(index.search(query, spell_correction=settings))


def test_a_search_reports_its_correction(index):
    response = index.search("serch engne", spell_correction={}, track_total_hits=True)
    correction = response.spell_correction
    assert isinstance(correction, laurus.SpellCorrectionResult)
    # Each word as a token of `suggest`, with its field and its byte
    # offsets in the query string; one suggestion each by default.
    assert correction.suggestions == [
        {
            "field": "body",
            "token": "serch",
            "start_offset": 0,
            "end_offset": 5,
            "suggestions": [{"word": "search", "score": pytest.approx(0.8), "freq": 2}],
        },
        {
            "field": "body",
            "token": "engne",
            "start_offset": 6,
            "end_offset": 11,
            "suggestions": [{"word": "engine", "score": pytest.approx(0.8), "freq": 2}],
        },
    ]
    [collation] = correction.collations
    assert collation["query"] == "search engine"
    # The words it replaced, with their byte offsets in the query string.
    assert collation["corrections"] == [
        {"token": "serch", "start_offset": 0, "end_offset": 5, "word": "search"},
        {"token": "engne", "start_offset": 6, "end_offset": 11, "word": "engine"},
    ]
    # The collation is counted as `track_total_hits` asks, and the results
    # stay the query's: it found none.
    assert collation["total_hits"].value == 3
    assert collation["total_hits"].relation == "eq"
    assert correction.replaced is False
    assert response.results == []
    assert response.total_hits.value == 0


def test_the_result_is_none_unless_asked_for(index):
    response = index.search("serch engne")
    assert response.spell_correction is None
    # Without a total asked for, the collation has none either.
    correction = index.search("serch engne", spell_correction={}).spell_correction
    assert [c["query"] for c in correction.collations] == ["search engine"]
    assert correction.collations[0]["total_hits"] is None
    # "search" is in the index, so there is no collation.
    assert index.search("search", spell_correction={}).spell_correction.collations == []


def test_replace_below_replaces_the_results(index):
    response = index.search("serch", spell_correction={"replace_below": 1})
    assert response.spell_correction.replaced is True
    assert response.spell_correction.collations[0]["query"] == "search"
    assert sorted(r.id for r in response.results) == ["doc0", "doc1"]


def test_several_collations_come_best_first(index):
    # Issue #1991: "engim" suggests "engin" (1 edit) and "engine" (2), and
    # both find documents.
    settings = {"num_sug": 2, "max_collation_tries": 2, "max_collations": 2}
    correction = index.search("engim", spell_correction=settings).spell_correction
    assert [c["query"] for c in correction.collations] == ["engin", "engine"]
    # One collation by default.
    correction = index.search("engim", spell_correction={"num_sug": 2}).spell_correction
    assert [c["query"] for c in correction.collations] == ["engin"]
    assert "collations=1" in repr(correction)


def test_the_settings_reach_the_engine(index):
    # `suggest_below` 0 never asks; the default, 10, asks below 10
    # documents.
    assert corrected(index, "serch", suggest_below=0) == []
    assert corrected(index, "serch", suggest_below=10) == [["search"]]
    # "engin" is in the index, so by default it gets no suggestions. In
    # "always", a word the index holds is its own first suggestion, before
    # the `num_sug` the checker gives, as in Solr.
    assert corrected(index, "engin") == [[]]
    assert corrected(index, "engin", suggest_mode="ALWAYS") == [["engin", "engine"]]
    assert corrected(index, "engin", suggest_mode="more_popular") == [["engine"]]
    # "engine", in 2 documents, is checked only below `max_query_frequency`
    # documents (by default 1 of these 4).
    held = {"suggest_mode": "always", "num_sug": 2}
    assert corrected(index, "engine", **held) == [["engine"]]
    assert corrected(index, "engine", max_query_frequency=3, **held) == [["engine", "engin"]]
    # "search" is 2 edits from "serh".
    assert corrected(index, "serh") == [["search"]]
    assert corrected(index, "serh", max_edits=1) == [[]]
    # No term starts as "angine" does.
    assert corrected(index, "angine") == [[]]
    assert corrected(index, "angine", min_prefix=0) == [["engine"]]
    # "engin" is 1 edit from "engim" and in 1 document; "engine" is 2 edits
    # away and in 2 documents. A correction gets 1 suggestion per word by
    # default, not `suggest`'s 5.
    assert corrected(index, "engim") == [["engin"]]
    assert corrected(index, "engim", num_sug=2) == [["engin", "engine"]]
    assert corrected(index, "engim", num_sug=2, comparator="frequency") == [["engine", "engin"]]
    assert corrected(index, "engim", num_sug=2, accuracy=0.7) == [["engin"]]
    # Issue #1994: Jaro-Winkler scores "engine" 0.89, over the accuracy.
    assert corrected(
        index, "engim", num_sug=2, accuracy=0.7, string_distance="jaro_winkler"
    ) == [["engin", "engine"]]
    assert corrected(index, "engim", num_sug=2, threshold_frequency=1) == [["engine"]]
    assert corrected(index, "engim", min_query_length=6) == [[]]
    assert corrected(index, "engim", max_query_length=4, min_query_length=2) == [[]]
    assert corrected(index, "engim", max_inspections=5) == [["engin"]]
    # A word with no field is checked in `field`, which must be an indexed
    # Text field.
    with pytest.raises(ValueError, match="unknown field 'nope'"):
        index.search("serch", spell_correction={"field": "nope"})
    with pytest.raises(ValueError, match="is not a Text field"):
        index.search("serch", spell_correction={"field": "count"})


def index_of(*bodies):
    """An in-memory index of `bodies` in `body`, its default field."""
    schema = laurus.Schema()
    schema.add_text_field("body")
    schema.set_default_fields(["body"])
    idx = laurus.Index(schema=schema)
    for i, body in enumerate(bodies):
        idx.put_document(f"doc{i}", {"body": body})
    idx.commit()
    return idx


def collations(index, query, **settings):
    """The queries of the collations `query` gets with `settings`."""
    response = index.search(query, spell_correction=settings)
    return [c["query"] for c in response.spell_correction.collations]


def test_words_are_split_and_joined_when_asked():
    # Issue #1998: a word written as one is split, and two written apart
    # are joined, only with the switch.
    split = index_of("ice cream", "vanilla")
    assert collations(split, "icecream") == []
    assert collations(split, "icecream", break_words=True) == ['"ice cream"']
    assert collations(split, "icecream", break_words=None) == []
    join = index_of("icecream parlor")
    assert collations(join, "ice cream") == []
    assert collations(join, "ice cream", combine_words=True) == ["icecream"]
    assert collations(join, "ice cream", combine_words=False) == []
    for key in ["break_words", "combine_words"]:
        with pytest.raises(TypeError, match=rf"spell_correction\['{key}'\]"):
            join.search("ice cream", spell_correction={key: 1})


def test_a_key_set_to_none_keeps_its_default(index):
    settings = {"num_sug": None, "field": None, "comparator": None, "replace_below": None}
    response = index.search("engim", spell_correction=settings)
    assert words(response) == [["engin"]]
    assert response.spell_correction.replaced is False


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"num_sug": 0}, "num_sug must be 1 or more"),
        ({"max_inspections": 0}, "max_inspections must be 1 or more"),
        ({"max_edits": 3}, "max_edits"),
        ({"accuracy": math.nan}, "accuracy must be finite"),
        ({"suggest_mode": "missing"}, r"spell_correction\['suggest_mode'\].*unknown suggest mode"),
        ({"comparator": "sort"}, r"spell_correction\['comparator'\].*unknown comparator"),
        (
            {"string_distance": "hamming"},
            r"spell_correction\['string_distance'\].*unknown string distance",
        ),
        ({"size": 3}, "spell_correction: unknown key 'size'"),
        ({"max_collations": 0}, "max_collations must be 1 or more"),
        ({"max_collation_tries": 0}, "max_collation_tries must be 1 or more"),
        ({"max_collation_tries": 101}, r"more than the engine's max_collation_tries \(100\)"),
    ],
)
def test_an_invalid_setting_is_a_value_error(index, settings, message):
    with pytest.raises(ValueError, match=message):
        index.search("serch", spell_correction=settings)


def test_a_value_of_the_wrong_type_is_refused(index):
    with pytest.raises(TypeError, match="spell_correction must be a dict, got str"):
        index.search("serch", spell_correction="replace_below")
    with pytest.raises(TypeError, match="a key must be a str, got int"):
        index.search("serch", spell_correction={1: 2})
    with pytest.raises(TypeError, match=r"spell_correction\['num_sug'\]"):
        index.search("serch", spell_correction={"num_sug": 2.9})
    with pytest.raises(TypeError, match=r"spell_correction\['field'\]"):
        index.search("serch", spell_correction={"field": 3})
    # A count is an int from 0 to 4294967295, as for `suggest`; the
    # thresholds go up to u64::MAX.
    for key, value in [("num_sug", -1), ("max_edits", 2**32), ("replace_below", -1)]:
        with pytest.raises(OverflowError, match=rf"spell_correction\['{key}'\]"):
            index.search("serch", spell_correction={key: value})
    response = index.search("serch", spell_correction={"suggest_below": 2**64 - 1})
    assert words(response) == [["search"]]


def test_a_query_object_cannot_be_corrected(index):
    with pytest.raises(ValueError, match="must be a query string"):
        index.search(laurus.TermQuery("body", "serch"), spell_correction={})


def test_search_batch_corrects_each_query(index):
    plain = laurus.SearchRequest(query="engne")
    responses = index.search_batch(
        ["serch", "engne", plain], spell_correction={"replace_below": 1}
    )
    assert [r.spell_correction.collations[0]["query"] for r in responses[:2]] == [
        "search",
        "engine",
    ]
    assert [sorted(h.id for h in r.results) for r in responses[:2]] == [
        ["doc0", "doc1"],
        ["doc0", "doc2"],
    ]
    # A SearchRequest uses its own.
    assert responses[2].spell_correction is None
    assert responses[2].results == []
    with pytest.raises(ValueError, match="unknown key 'size'"):
        index.search_batch(["serch"], spell_correction={"size": 1})


def test_a_search_request_carries_the_correction(index):
    request = laurus.SearchRequest(query="serch", spell_correction={"replace_below": 1})
    response = index.search(request)
    assert response.spell_correction.replaced is True
    assert sorted(r.id for r in response.results) == ["doc0", "doc1"]
    # `search`'s own argument does not override the request's.
    response = index.search(request, spell_correction={"suggest_below": 0})
    assert response.spell_correction.replaced is True
    with pytest.raises(ValueError, match="unknown key 'size'"):
        laurus.SearchRequest(query="serch", spell_correction={"size": 1})


def shingle_index(*bodies):
    """An in-memory index of `bodies`, each in `body`, its default field,
    and in `body_lm`, analyzed with lowercased words and their shingles of
    up to 3 words, as in test_suggest_phrase.py."""
    schema = laurus.Schema()
    schema.add_analyzer(
        "shingles",
        {"type": "regex"},
        token_filters=[{"type": "lowercase"}, {"type": "shingle", "max_shingle_size": 3}],
    )
    schema.add_text_field("body")
    schema.add_text_field("body_lm", analyzer="shingles")
    schema.set_default_fields(["body"])
    idx = laurus.Index(schema=schema)
    for i, body in enumerate(bodies):
        idx.put_document(f"doc{i}", {"body": body, "body_lm": body})
    idx.commit()
    return idx


# Two suggestions for "bxll", and two collations, each tried.
TWO_COLLATIONS = {"num_sug": 2, "max_collations": 2, "max_collation_tries": 2}


def test_a_language_model_orders_the_collations_by_the_next_word():
    # Issue #2004: "bell" is the more frequent word, so Solr's order tries
    # "bell game" first; the field of shingles holds "ball game", so the
    # language model tries it first.
    index = shingle_index("ball game", "bell tower", "bell tower", "bell tower")
    assert collations(index, "bxll game", **TWO_COLLATIONS) == ["bell game", "ball game"]
    model = {"field": "body_lm"}
    assert collations(index, "bxll game", language_model=model, **TWO_COLLATIONS) == [
        "ball game",
        "bell game",
    ]
    assert collations(index, "bxll game", language_model=None, **TWO_COLLATIONS) == [
        "bell game",
        "ball game",
    ]
    # Each setting reaches the model: by unigrams only, or with a separator
    # the field's shingles do not have, "bell" wins again.
    for settings in [{"gram_size": 1}, {"separator": "_"}]:
        assert collations(
            index, "bxll game", language_model={**model, **settings}, **TWO_COLLATIONS
        ) == ["bell game", "ball game"], settings
    for settings in [
        {"max_errors": 1, "real_word_error_likelihood": 0.5},
        {"smoothing": {"laplace": {"alpha": 0.5}}, "gram_size": None},
        {"smoothing": {"stupid_backoff": {"discount": 0.5}}},
        {
            "smoothing": {
                "linear_interpolation": {
                    "trigram_lambda": 0.5,
                    "bigram_lambda": 0.3,
                    "unigram_lambda": 0.2,
                }
            }
        },
    ]:
        assert collations(
            index, "bxll game", language_model={**model, **settings}, **TWO_COLLATIONS
        ) == ["ball game", "bell game"], settings


@pytest.mark.parametrize(
    "model, error, message",
    [
        ("body_lm", TypeError, r"^spell_correction\['language_model'\] must be a dict, got str$"),
        ({}, ValueError, r"^spell_correction\['language_model'\]\['field'\] is required$"),
        (
            {"field": "body_lm", "size": 1},
            ValueError,
            r"^spell_correction\['language_model'\]: unknown key 'size', expected one of field, ",
        ),
        ({"field": 3}, TypeError, r"^spell_correction\['language_model'\]\['field'\]"),
        (
            {"field": "body_lm", "gram_size": -1},
            OverflowError,
            r"^spell_correction\['language_model'\]\['gram_size'\]",
        ),
        (
            {"field": "body_lm", "smoothing": {}},
            ValueError,
            r"^spell_correction\['language_model'\]\['smoothing'\] must have exactly one of",
        ),
        (
            {"field": "body_lm", "smoothing": {"laplace": {"beta": 1}}},
            ValueError,
            r"^spell_correction\['language_model'\]\['smoothing'\]\['laplace'\]: unknown key 'beta'",
        ),
        # The engine checks the values.
        ({"field": "nope"}, ValueError, r"language_model\.field: unknown field 'nope'"),
        ({"field": "body_lm", "separator": ""}, ValueError, r"language_model\.separator"),
        ({"field": "body_lm", "gram_size": 0}, ValueError, r"language_model\.gram_size"),
        ({"field": "body_lm", "max_errors": 0}, ValueError, r"language_model\.max_errors"),
        (
            {"field": "body_lm", "confidence": -1},
            ValueError,
            r"language_model\.confidence must be finite and 0 or more",
        ),
        (
            {"field": "body_lm", "real_word_error_likelihood": 0},
            ValueError,
            r"language_model\.real_word_error_likelihood",
        ),
        (
            {"field": "body_lm", "smoothing": {"laplace": {"alpha": 0}}},
            ValueError,
            r"language_model\.smoothing: alpha must be finite and above 0",
        ),
        (
            {"field": "body_lm", "smoothing": {"stupid_backoff": {"discount": 0}}},
            ValueError,
            r"language_model\.smoothing: discount must be finite and above 0",
        ),
        (
            {
                "field": "body_lm",
                "smoothing": {
                    "linear_interpolation": {
                        "trigram_lambda": 0.5,
                        "bigram_lambda": 0.5,
                        "unigram_lambda": 0.5,
                    }
                },
            },
            ValueError,
            r"language_model\.smoothing: the lambdas must sum to 1",
        ),
    ],
)
def test_a_malformed_language_model_is_refused(model, error, message):
    index = shingle_index("ball game", "bell tower")
    with pytest.raises(error, match=message):
        index.search("bxll game", spell_correction={"language_model": model, **TWO_COLLATIONS})


def test_the_models_confidence_and_readings_reach_the_engine():
    # Issue #2019: no collation scores above the query as written times a
    # huge confidence, so none is tried; readings needs a language model
    # and a field that records readings, which these do not.
    index = shingle_index("ball game", "bell tower", "bell tower", "bell tower")
    model = {"field": "body_lm"}
    assert collations(
        index, "bxll game", language_model={**model, "confidence": 0}, **TWO_COLLATIONS
    ) == ["ball game", "bell game"]
    assert (
        collations(
            index, "bxll game", language_model={**model, "confidence": 1e9}, **TWO_COLLATIONS
        )
        == []
    )
    with pytest.raises(ValueError, match="readings needs a language_model"):
        index.search("bxll game", spell_correction={"readings": True})
    with pytest.raises(ValueError, match="records no readings"):
        index.search("bxll game", spell_correction={"readings": True, "language_model": model})
    assert collations(index, "bxll game", readings=False, **TWO_COLLATIONS) == [
        "bell game",
        "ball game",
    ]


def test_a_search_request_carries_the_language_model():
    index = shingle_index("ball game", "bell tower", "bell tower", "bell tower")
    settings = {"language_model": {"field": "body_lm"}, **TWO_COLLATIONS}
    request = laurus.SearchRequest(query="bxll game", spell_correction=settings)
    response = index.search(request)
    assert [c["query"] for c in response.spell_correction.collations] == [
        "ball game",
        "bell game",
    ]
