"""Phrase suggestions through `Index.suggest_phrase` (Issue #2004)."""

import math

import pytest
import laurus

# The phrase suggester's settings that let the text as written compete:
# "noble" is in the index, so it gets candidates only in "always", and with
# a confidence of 0 the text as written is returned too.
EVERY_SUGGESTION = {"suggest_mode": "always", "confidence": 0}


def shingle_index(*bodies):
    """An in-memory index of `bodies`, each in `body`, its default field,
    and in `body_lm`, analyzed with lowercased words and their shingles of
    up to 3 words; with an Integer field `count`."""
    schema = laurus.Schema()
    schema.add_analyzer(
        "shingles",
        {"type": "regex"},
        token_filters=[{"type": "lowercase"}, {"type": "shingle", "max_shingle_size": 3}],
    )
    schema.add_text_field("body")
    schema.add_text_field("body_lm", analyzer="shingles")
    schema.add_integer_field("count")
    schema.set_default_fields(["body"])
    idx = laurus.Index(schema=schema)
    for i, body in enumerate(bodies):
        idx.put_document(f"doc{i}", {"body": body, "body_lm": body})
    idx.commit()
    return idx


@pytest.fixture
def index():
    """Elasticsearch's example: "noble warriors" and "nobel prize"."""
    return shingle_index("noble warriors", "nobel prize")


def texts(response):
    """The texts of the suggestions, best first."""
    return [s["text"] for s in response["suggestions"]]


def scores(response):
    """The score of each suggestion, by its text."""
    return {s["text"]: s["score"] for s in response["suggestions"]}


def test_a_phrase_is_corrected_by_the_next_word(index):
    # The field of shingles holds the bigram "nobel prize", so "nobel"
    # wins over "noble", which the field holds too.
    response = index.suggest_phrase(
        "body_lm", "noble prize", suggest_mode="always", pre_tag="<em>", post_tag="</em>"
    )
    [suggestion] = response["suggestions"]
    assert suggestion["text"] == "nobel prize"
    assert suggestion["highlighted"] == "<em>nobel</em> prize"
    assert suggestion["score"] > 0
    # Without the tags there is no highlight.
    [plain] = index.suggest_phrase("body_lm", "noble prize", suggest_mode="always")[
        "suggestions"
    ]
    assert plain == {"text": "nobel prize", "score": suggestion["score"], "highlighted": None}
    # In the default mode both words are in the field, so neither gets
    # candidates; "nobl" is not, and gets "nobel" and "noble".
    assert index.suggest_phrase("body_lm", "noble prize") == {"suggestions": []}
    assert texts(index.suggest_phrase("body_lm", "nobl prize")) == ["nobel prize", "noble prize"]


def test_the_settings_reach_the_engine(index):
    def suggest(**settings):
        return index.suggest_phrase("body_lm", "noble prize", **{**EVERY_SUGGESTION, **settings})

    every = suggest()
    assert texts(every) == ["nobel prize", "noble prize"]
    # `confidence`, 1.0 by default, keeps only the suggestions that score
    # above the text as written.
    assert texts(suggest(confidence=None)) == ["nobel prize"]
    assert texts(suggest(size=1)) == ["nobel prize"]
    # Without the bigram, "noble" is the more likely word: by unigrams
    # only, or with a separator the field's shingles do not have.
    assert texts(suggest(gram_size=1)) == ["noble prize", "nobel prize"]
    assert texts(suggest(separator="_")) == ["noble prize", "nobel prize"]
    # A text of `token_limit` words or more gets no suggestion.
    assert texts(suggest(token_limit=2)) == []
    # A word kept as written scores lower with a lower likelihood.
    assert scores(suggest(real_word_error_likelihood=0.5))["noble prize"] < scores(every)[
        "noble prize"
    ]
    # Each smoothing scores the n-grams the field lacks its own way;
    # stupid backoff with its default discount is the default.
    for smoothing in [
        {"stupid_backoff": {"discount": 0.3}},
        {"laplace": {"alpha": 0.7}},
        {"linear_interpolation": {"trigram_lambda": 0.5, "bigram_lambda": 0.3, "unigram_lambda": 0.2}},
    ]:
        assert scores(suggest(smoothing=smoothing)) != scores(every), smoothing
    assert scores(suggest(smoothing={"stupid_backoff": {}})) == scores(every)
    assert scores(suggest(smoothing={"laplace": {"alpha": None}})) == scores(
        suggest(smoothing={"laplace": {"alpha": 0.5}})
    )
    # Levenshtein divides the edits by the longer length.
    assert scores(suggest(string_distance="levenshtein"))["nobel prize"] < scores(every)[
        "nobel prize"
    ]
    # The candidates' checker: each of these leaves "noble" no candidate.
    for settings in [
        {"min_prefix": 4},
        {"min_query_length": 6},
        {"max_query_length": 4, "min_query_length": 2},
        {"accuracy": 0.9},
        {"threshold_frequency": 2},
    ]:
        assert texts(suggest(**settings)) == ["noble prize"], settings
    # The other settings change nothing here; the engine checks each.
    for settings, message in [
        ({"size": 0}, "size must be 1 to 100, got 0"),
        ({"gram_size": 0}, "gram_size must be 1 or more, got 0"),
        ({"real_word_error_likelihood": 0}, "real_word_error_likelihood must be finite and above 0"),
        ({"confidence": -1}, "confidence must be finite and at least 0"),
        ({"max_errors": 0}, "max_errors must be finite and above 0"),
        ({"separator": ""}, "separator must not be empty"),
        ({"token_limit": 0}, "token_limit must be 1 to 1000, got 0"),
        ({"num_sug": 0}, "num_sug must be 1 or more"),
        ({"max_edits": 3}, "max_edits"),
        ({"max_inspections": 0}, "max_inspections must be 1 or more"),
        ({"max_query_frequency": math.nan}, "max_query_frequency must be finite"),
        ({"suggest_mode": "missing"}, 'unknown suggest mode "missing"'),
        ({"comparator": "sort"}, 'unknown comparator "sort"'),
        ({"string_distance": "hamming"}, 'unknown string distance "hamming"'),
    ]:
        with pytest.raises(ValueError, match=message):
            suggest(**settings)


@pytest.mark.parametrize(
    "smoothing, error, message",
    [
        ("laplace", TypeError, r"^smoothing must be a dict, got str$"),
        ({}, ValueError, r"^smoothing must have exactly one of 'stupid_backoff', 'laplace'"),
        (
            {"laplace": {}, "stupid_backoff": {}},
            ValueError,
            r"^smoothing must have exactly one of",
        ),
        ({"laplaces": {}}, ValueError, r"^smoothing: unknown key 'laplaces', expected one of"),
        ({"laplace": 0.5}, TypeError, r"^smoothing\['laplace'\] must be a dict, got float$"),
        ({"laplace": {"beta": 1}}, ValueError, r"^smoothing\['laplace'\]: unknown key 'beta'"),
        ({"laplace": {"alpha": "0.5"}}, TypeError, r"^smoothing\['laplace'\]\['alpha'\]"),
        (
            {"stupid_backoff": {"alpha": 0.5}},
            ValueError,
            r"^smoothing\['stupid_backoff'\]: unknown key 'alpha'",
        ),
        (
            {"linear_interpolation": {"trigram_lambda": 0.5, "bigram_lambda": 0.5}},
            ValueError,
            r"^smoothing\['linear_interpolation'\]\['unigram_lambda'\] is required$",
        ),
        # The engine checks the values.
        ({"laplace": {"alpha": -1}}, ValueError, "alpha must be finite and above 0"),
        ({"stupid_backoff": {"discount": 0}}, ValueError, "discount must be finite and above 0"),
        (
            {"linear_interpolation": {"trigram_lambda": 0.5, "bigram_lambda": 0.5, "unigram_lambda": 0.5}},
            ValueError,
            "the lambdas must sum to 1",
        ),
    ],
)
def test_a_malformed_smoothing_is_refused(index, smoothing, error, message):
    with pytest.raises(error, match=message):
        index.suggest_phrase("body_lm", "noble prize", smoothing=smoothing)


def test_a_model_set_to_none_is_left_out(index):
    response = index.suggest_phrase(
        "body_lm",
        "noble prize",
        smoothing={"laplace": {"alpha": 0.7}, "stupid_backoff": None},
        **EVERY_SUGGESTION,
    )
    laplace = index.suggest_phrase(
        "body_lm", "noble prize", smoothing={"laplace": {"alpha": 0.7}}, **EVERY_SUGGESTION
    )
    assert response == laplace
    assert index.suggest_phrase("body_lm", "noble prize", smoothing=None, **EVERY_SUGGESTION) == (
        index.suggest_phrase("body_lm", "noble prize", **EVERY_SUGGESTION)
    )


def test_the_highlight_takes_both_tags(index):
    for tags in [{"pre_tag": "<em>"}, {"post_tag": "</em>"}]:
        with pytest.raises(ValueError, match="^pre_tag and post_tag must be set together$"):
            index.suggest_phrase("body_lm", "noble prize", **tags)


def test_an_unknown_keyword_or_a_negative_count_is_refused(index):
    with pytest.raises(TypeError, match="sise"):
        index.suggest_phrase("body_lm", "noble prize", sise=3)
    for key in ["size", "gram_size", "token_limit", "num_sug"]:
        with pytest.raises(OverflowError):
            index.suggest_phrase("body_lm", "noble prize", **{key: -1})
    with pytest.raises(TypeError):
        index.suggest_phrase("body_lm", "noble prize", size=2.5)


def test_readings_reach_the_engine(index):
    # Issue #2019: readings needs a field that records readings, which
    # `body_lm` does not; false is the default.
    with pytest.raises(ValueError, match="records no readings"):
        index.suggest_phrase("body_lm", "noble prize", readings=True)
    assert texts(index.suggest_phrase("body_lm", "noble prize", readings=False)) == texts(
        index.suggest_phrase("body_lm", "noble prize")
    )


def test_a_field_that_is_not_an_indexed_text_field_is_refused(index):
    for field, message in [
        ("nope", "unknown field 'nope'"),
        ("_id", "holds the document ids"),
        ("count", "is not a Text field"),
    ]:
        with pytest.raises(ValueError, match=message):
            index.suggest_phrase(field, "noble prize")
