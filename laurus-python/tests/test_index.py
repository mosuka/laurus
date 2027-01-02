"""Basic integration tests for the laurus Python binding."""

import pytest
import laurus


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def index():
    """Return a fresh in-memory index with two indexed documents."""
    idx = laurus.Index()
    idx.put_document("doc1", {"title": "Introduction to Rust", "body": "Systems programming language."})
    idx.put_document("doc2", {"title": "Python for Data Science", "body": "Data analysis with Python."})
    idx.commit()
    return idx


@pytest.fixture
def vector_index():
    """Return an in-memory HNSW index with two indexed documents."""
    schema = laurus.Schema()
    schema.add_text_field("title")
    schema.add_hnsw_field("embedding", dimension=4)
    idx = laurus.Index(schema=schema)
    idx.put_document("doc1", {"title": "Rust", "embedding": [0.1, 0.2, 0.3, 0.4]})
    idx.put_document("doc2", {"title": "Python", "embedding": [0.9, 0.8, 0.7, 0.6]})
    idx.commit()
    return idx


# ---------------------------------------------------------------------------
# Index creation
# ---------------------------------------------------------------------------


def test_index_memory():
    idx = laurus.Index()
    assert repr(idx) == "Index()"


def test_index_with_schema():
    schema = laurus.Schema()
    schema.add_text_field("title")
    idx = laurus.Index(schema=schema)
    assert idx is not None


# ---------------------------------------------------------------------------
# Document CRUD
# ---------------------------------------------------------------------------


def test_put_and_get_document():
    idx = laurus.Index()
    idx.put_document("doc1", {"title": "Hello"})
    idx.commit()
    docs = idx.get_documents("doc1")
    assert len(docs) == 1


def test_decimals_come_back_exactly():
    """Issue #2156: a number of 16 or 17 digits came back as its neighbor."""
    prices = [12.968354728526421, 19.070108114860318, -13.953523991325989]
    idx = laurus.Index()
    for i, price in enumerate(prices):
        idx.put_document(str(i), {"price": price})
    idx.commit()
    assert [idx.get_documents(str(i))[0]["price"] for i in range(3)] == prices


def test_put_replaces_existing(index):
    index.put_document("doc1", {"title": "Updated"})
    index.commit()
    docs = index.get_documents("doc1")
    assert len(docs) == 1


def test_add_document_appends():
    idx = laurus.Index()
    idx.add_document("doc1", {"title": "Chunk 1"})
    idx.add_document("doc1", {"title": "Chunk 2"})
    docs = idx.get_documents("doc1")
    assert len(docs) == 2


def test_delete_documents(index):
    index.delete_documents("doc1")
    index.commit()
    docs = index.get_documents("doc1")
    assert len(docs) == 0


def test_get_documents_unknown_id(index):
    docs = index.get_documents("does_not_exist")
    assert docs == []


# ---------------------------------------------------------------------------
# WAL sync policy
# ---------------------------------------------------------------------------


def test_wal_sync_policy_constructors():
    """All WalSyncPolicy constructors build without error."""
    assert laurus.WalSyncPolicy.per_record() is not None
    assert laurus.WalSyncPolicy.group() is not None
    assert (
        laurus.WalSyncPolicy.group(
            max_records=4096, max_bytes=2 * 1024 * 1024, max_interval_ms=1000
        )
        is not None
    )


def test_index_accepts_wal_sync_policies():
    """Index construction accepts every WalSyncPolicy variant."""
    assert laurus.Index(wal_sync_policy=laurus.WalSyncPolicy.per_record()) is not None
    assert laurus.Index(wal_sync_policy=laurus.WalSyncPolicy.group()) is not None
    assert (
        laurus.Index(
            wal_sync_policy=laurus.WalSyncPolicy.group(
                max_records=8, max_bytes=4096, max_interval_ms=500
            )
        )
        is not None
    )


def test_index_group_commit_flush_wal_then_commit():
    """A document written under group commit is retrievable after flush+commit."""
    idx = laurus.Index(wal_sync_policy=laurus.WalSyncPolicy.group())
    idx.put_document("doc1", {"title": "Group Commit"})
    idx.flush_wal()
    idx.commit()
    docs = idx.get_documents("doc1")
    assert len(docs) == 1


def test_flush_wal_per_record_is_noop():
    """flush_wal() is a harmless no-op under the default per-record policy."""
    idx = laurus.Index()
    idx.put_document("doc1", {"title": "Per Record"})
    idx.flush_wal()
    idx.commit()
    docs = idx.get_documents("doc1")
    assert len(docs) == 1


def test_commit_policy_constructors():
    """All CommitPolicy constructors build without error."""
    assert laurus.CommitPolicy.manual() is not None
    assert laurus.CommitPolicy.every_docs(100) is not None
    # every_docs(0) is valid — it disables auto-commit (equivalent to manual).
    assert laurus.CommitPolicy.every_docs(0) is not None
    assert "every_docs(100)" in repr(laurus.CommitPolicy.every_docs(100))
    assert laurus.CommitPolicy.interval_ms(1000) is not None
    assert "interval_ms(1000)" in repr(laurus.CommitPolicy.interval_ms(1000))


def test_index_accepts_commit_policies():
    """Index construction accepts every CommitPolicy variant, and the default."""
    assert laurus.Index(commit_policy=laurus.CommitPolicy.manual()) is not None
    assert laurus.Index(commit_policy=laurus.CommitPolicy.every_docs(100)) is not None
    assert laurus.Index(commit_policy=laurus.CommitPolicy.every_docs(0)) is not None
    assert laurus.Index(commit_policy=laurus.CommitPolicy.interval_ms(1000)) is not None
    # Omitting commit_policy keeps the default (manual).
    assert laurus.Index() is not None


def test_index_auto_commit_end_to_end():
    """An index built with EveryDocs is usable; a doc is retrievable with no
    explicit commit (the binding path is wired end-to-end)."""
    idx = laurus.Index(commit_policy=laurus.CommitPolicy.every_docs(1))
    idx.put_document("d1", {"title": "Auto"})
    # No explicit idx.commit() here.
    assert len(idx.get_documents("d1")) == 1


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------


def test_stats(index):
    stats = index.stats()
    assert stats["document_count"] == 2


def test_stats_vector_fields(vector_index):
    stats = vector_index.stats()
    assert "embedding" in stats["vector_fields"]
    assert stats["vector_fields"]["embedding"]["count"] == 2
    assert stats["vector_fields"]["embedding"]["dimension"] == 4


# ---------------------------------------------------------------------------
# Lexical search
# ---------------------------------------------------------------------------


def test_search_dsl(index):
    results = index.search("title:rust", limit=5).results
    assert len(results) >= 1
    assert results[0].id == "doc1"


def test_search_term_query(index):
    results = index.search(laurus.TermQuery("body", "python"), limit=5).results
    assert len(results) >= 1
    assert results[0].id == "doc2"


def test_search_result_has_id_and_score(index):
    results = index.search("title:rust", limit=1).results
    r = results[0]
    assert r.id == "doc1"
    assert r.score > 0


def test_search_limit(index):
    results = index.search("body:programming OR body:python", limit=1).results
    assert len(results) <= 1


def test_search_offset(index):
    all_results = index.search("body:programming OR body:data", limit=10).results
    offset_results = index.search("body:programming OR body:data", limit=10, offset=1).results
    if len(all_results) > 1:
        assert offset_results[0].id == all_results[1].id


def test_search_no_results(index):
    results = index.search("title:nonexistent_xyz", limit=5).results
    assert results == []


def test_search_unknown_field_raises_value_error(index):
    # Issue #1253: a typo'd field name is the caller's mistake.
    with pytest.raises(ValueError, match="unknown field"):
        index.search("nope:rust", limit=5)


# ---------------------------------------------------------------------------
# Vector search
# ---------------------------------------------------------------------------


def test_vector_query(vector_index):
    results = vector_index.search(
        laurus.VectorQuery("embedding", [0.1, 0.2, 0.3, 0.4]), limit=2
    ).results
    assert len(results) >= 1
    assert results[0].id == "doc1"


def test_vector_query_repr():
    q = laurus.VectorQuery("embedding", [0.1, 0.2, 0.3, 0.4])
    assert "embedding" in repr(q)


# ---------------------------------------------------------------------------
# Hybrid search
# ---------------------------------------------------------------------------


def test_search_request_lexical_only(index):
    req = laurus.SearchRequest(lexical_query=laurus.TermQuery("title", "rust"), limit=5)
    results = index.search(req).results
    assert len(results) >= 1


def test_search_request_hybrid(vector_index):
    req = laurus.SearchRequest(
        lexical_query=laurus.TermQuery("title", "rust"),
        vector_query=laurus.VectorQuery("embedding", [0.1, 0.2, 0.3, 0.4]),
        fusion=laurus.RRF(k=60.0),
        limit=5,
    )
    results = vector_index.search(req).results
    assert len(results) >= 1


def test_search_request_dsl_with_vector_query():
    """Issue #1372: a DSL `query` given with `vector_query` keeps the DSL."""
    schema = laurus.Schema()
    schema.add_text_field("title")
    schema.add_hnsw_field("embedding", dimension=4)
    idx = laurus.Index(schema=schema)
    # Reachable only through the DSL: it has no vector.
    idx.put_document("lexical", {"title": "rust"})
    # Reachable only through the vector: its title does not match.
    idx.put_document("vector", {"title": "python", "embedding": [0.1, 0.2, 0.3, 0.4]})
    idx.commit()
    req = laurus.SearchRequest(
        query="title:rust",
        vector_query=laurus.VectorQuery("embedding", [0.1, 0.2, 0.3, 0.4]),
        limit=5,
    )
    assert sorted(r.id for r in idx.search(req).results) == ["lexical", "vector"]


def test_search_request_rejects_query_that_would_be_dropped(vector_index):
    """Issue #1372: a `query` that cannot be combined is rejected, not dropped."""
    lexical = laurus.TermQuery("title", "rust")
    vector = laurus.VectorQuery("embedding", [0.1, 0.2, 0.3, 0.4])
    cases = [
        (dict(query="title:rust", lexical_query=lexical), "DSL"),
        (dict(query="title:rust", lexical_query=lexical, vector_query=vector), "DSL"),
        (dict(query=lexical, vector_query=vector), "as `lexical_query`"),
        (dict(query=lexical, lexical_query=lexical), "as `lexical_query`"),
        (dict(query=vector, lexical_query=lexical), "as `vector_query`"),
        (dict(query=vector, vector_query=vector), "as `vector_query`"),
    ]
    for kwargs, hint in cases:
        with pytest.raises(ValueError, match=hint):
            vector_index.search(laurus.SearchRequest(**kwargs))


def test_search_request_rejects_empty_dsl_with_vector_query(vector_index):
    """Issue #1372: an empty DSL is rejected with vectors as it is alone."""
    req = laurus.SearchRequest(
        query="",
        vector_query=laurus.VectorQuery("embedding", [0.1, 0.2, 0.3, 0.4]),
    )
    with pytest.raises(ValueError):
        vector_index.search(req)


# ---------------------------------------------------------------------------
# Query types
# ---------------------------------------------------------------------------


def test_phrase_query(index):
    results = index.search(laurus.PhraseQuery("title", ["introduction", "rust"]), limit=5).results
    assert any(r.id == "doc1" for r in results)


def test_fuzzy_query(index):
    results = index.search(laurus.FuzzyQuery("title", "pythn", max_edits=1), limit=5).results
    assert any(r.id == "doc2" for r in results)


def test_numeric_range_query():
    schema = laurus.Schema()
    schema.add_integer_field("year")
    idx = laurus.Index(schema=schema)
    idx.put_document("doc1", {"year": 2020})
    idx.put_document("doc2", {"year": 2023})
    idx.commit()
    results = idx.search(laurus.NumericRangeQuery("year", min=2022, max=2024), limit=5).results
    assert len(results) == 1
    assert results[0].id == "doc2"


def _price_index():
    schema = laurus.Schema()
    schema.add_float_field("price")
    idx = laurus.Index(schema=schema)
    idx.put_document("neg", {"price": -1.5})
    idx.put_document("small", {"price": 3.0})
    idx.put_document("big", {"price": 10.0})
    idx.commit()
    return idx


@pytest.mark.parametrize("kwargs", [{"min": float("nan"), "max": 5.0}, {"max": float("nan")}])
def test_numeric_range_query_rejects_a_nan_bound(kwargs):
    """Issue #1601: a NaN bound used to match nothing without an error."""
    idx = _price_index()
    with pytest.raises(ValueError, match="has a NaN bound"):
        idx.search(laurus.NumericRangeQuery("price", **kwargs), limit=5)


def test_numeric_range_query_infinite_bound_is_an_open_side():
    """Issue #1601: an infinite bound compares as a number."""
    idx = _price_index()
    unbounded = idx.search(
        laurus.NumericRangeQuery("price", min=0.0, max=float("inf")), limit=5
    ).results
    assert _ids(unbounded) == ["big", "small"]


@pytest.mark.parametrize(
    "kwargs, bound",
    [
        ({"min": 1, "max": "x"}, "max"),
        ({"min": "x", "max": 1}, "min"),
        ({"min": 1.0, "max": "x"}, "max"),
        ({"min": [1], "max": 2.0}, "min"),
        ({"max": 2**63}, "max"),
        ({"min": -(2**63) - 1, "max": 0}, "min"),
        ({"min": 0.0, "max": 10**400}, "max"),
    ],
)
def test_numeric_range_query_rejects_a_bound_it_cannot_read(kwargs, bound):
    """Issue #1605: such a bound used to become an open side without an error."""
    with pytest.raises(ValueError, match=f"NumericRangeQuery: {bound} must be"):
        laurus.NumericRangeQuery("price", **kwargs)


def test_numeric_range_query_still_reads_numbers():
    """Issue #1605: valid bounds search as before, an int in a float range
    included, and the largest and smallest 64-bit integers are bounds."""
    idx = _price_index()
    found = idx.search(laurus.NumericRangeQuery("price", min=0, max=5.0), limit=5).results
    assert _ids(found) == ["small"]
    widest = idx.search(
        laurus.NumericRangeQuery("price", min=-(2**63), max=2**63 - 1), limit=5
    ).results
    assert _ids(widest) == ["big", "neg", "small"]


def _datetime_index():
    schema = laurus.Schema()
    schema.add_datetime_field("created_at")
    idx = laurus.Index(schema=schema)
    idx.put_document("jan", {"created_at": "2024-01-01T00:00:00Z"})
    idx.put_document("jun", {"created_at": "2024-06-15T12:00:00Z"})
    idx.put_document("next", {"created_at": "2025-01-01T00:00:00Z"})
    idx.commit()
    return idx


def _ids(results):
    return sorted(r.id for r in results)


def test_datetime_range_query_with_date_only_bounds():
    """Issue #1179: date-only bounds are midnight UTC, inclusive on both ends."""
    idx = _datetime_index()
    q = laurus.DateTimeRangeQuery("created_at", min="2024-01-01", max="2024-12-31")
    assert _ids(idx.search(q, limit=5).results) == ["jan", "jun"]
    assert "DateTimeRangeQuery" in repr(q)


def test_datetime_range_query_accepts_datetime_objects_and_open_bounds():
    from datetime import datetime, timedelta, timezone

    idx = _datetime_index()
    # A timezone-aware datetime is normalized to UTC: 21:00+09:00 == 12:00Z.
    tokyo = timezone(timedelta(hours=9))
    lower = datetime(2024, 6, 15, 21, 0, 0, tzinfo=tokyo)
    q = laurus.DateTimeRangeQuery("created_at", min=lower)
    assert _ids(idx.search(q, limit=5).results) == ["jun", "next"]
    # A naive datetime is interpreted as UTC.
    q = laurus.DateTimeRangeQuery("created_at", max=datetime(2024, 6, 15, 12, 0, 0))
    assert _ids(idx.search(q, limit=5).results) == ["jan", "jun"]


def test_datetime_range_query_dsl_form_reaches_the_index():
    idx = _datetime_index()
    # The documented DSL form (exclusive braces).
    assert _ids(idx.search("created_at:{2024-01-01 TO 2024-12-31}", limit=5).results) == ["jun"]


def test_datetime_range_query_rejects_malformed_bound():
    import pytest

    with pytest.raises(ValueError):
        laurus.DateTimeRangeQuery("created_at", min="yesterday")
    with pytest.raises(ValueError):
        laurus.DateTimeRangeQuery("created_at", min=42)


def test_boolean_query(index):
    q = laurus.BooleanQuery()
    q.must(laurus.TermQuery("body", "programming"))
    q.must_not(laurus.TermQuery("title", "python"))
    results = index.search(q, limit=5).results
    assert all(r.id != "doc2" for r in results)


def test_wildcard_query(index):
    results = index.search(laurus.WildcardQuery("title", "py*"), limit=5).results
    assert any(r.id == "doc2" for r in results)


# ---------------------------------------------------------------------------
# Fusion algorithms
# ---------------------------------------------------------------------------


def test_rrf_repr():
    rrf = laurus.RRF(k=60.0)
    assert "60" in repr(rrf)


def test_weighted_sum_repr():
    ws = laurus.WeightedSum(lexical_weight=0.3, vector_weight=0.7)
    assert "0.3" in repr(ws)


# ---------------------------------------------------------------------------
# Text analysis
# ---------------------------------------------------------------------------


def test_synonym_dictionary():
    syn = laurus.SynonymDictionary()
    syn.add_synonym_group(["ml", "machine learning"])


def test_whitespace_tokenizer():
    tokenizer = laurus.WhitespaceTokenizer()
    tokens = tokenizer.tokenize("hello world")
    assert len(tokens) == 2
    assert tokens[0].text == "hello"
    assert tokens[1].text == "world"


def test_synonym_graph_filter():
    syn = laurus.SynonymDictionary()
    syn.add_synonym_group(["ml", "machine learning"])
    tokenizer = laurus.WhitespaceTokenizer()
    filt = laurus.SynonymGraphFilter(syn, keep_original=True, boost=0.8)

    tokens = tokenizer.tokenize("ml tutorial")
    result = filt.apply(tokens)
    texts = [t.text for t in result]
    assert "ml" in texts
    assert "machine" in texts or "machine learning" in texts


def test_synonym_graph_filter_weighs_each_synonym_on_its_first_word():
    # Issue #1780: a synonym carries `boost` on its first word only, and the
    # default of 1.0 weighs nothing, as `with_boost` does in Rust.
    syn = laurus.SynonymDictionary()
    syn.add_synonym_group(["ml", "machine learning"])
    tokenizer = laurus.WhitespaceTokenizer()

    def boosts(filt):
        return [(t.text, round(t.boost, 6)) for t in filt.apply(tokenizer.tokenize("ml tutorial"))]

    assert boosts(laurus.SynonymGraphFilter(syn, boost=0.8)) == [
        ("ml", 1.0),
        ("machine", 0.8),
        ("learning", 1.0),
        ("tutorial", 1.0),
    ]
    assert boosts(laurus.SynonymGraphFilter(syn)) == [
        ("ml", 1.0),
        ("machine", 1.0),
        ("learning", 1.0),
        ("tutorial", 1.0),
    ]


def test_token_fields():
    tokenizer = laurus.WhitespaceTokenizer()
    tokens = tokenizer.tokenize("hello")
    tok = tokens[0]
    assert tok.text == "hello"
    assert isinstance(tok.position, int)
    assert isinstance(tok.position_increment, int)
    assert isinstance(tok.position_length, int)
    assert isinstance(tok.boost, float)
    assert (tok.start_offset, tok.end_offset) == (0, 5)
    assert tok.token_type == "alphanum"


def test_synonym_graph_filter_keeps_offsets_and_token_types():
    syn = laurus.SynonymDictionary()
    syn.add_synonym_group(["ml", "machine learning"])
    filt = laurus.SynonymGraphFilter(syn)

    tokens = laurus.WhitespaceTokenizer().tokenize("ml tutorial")
    by_text = {t.text: t for t in filt.apply(tokens)}

    # Each synonym token carries the offsets of the word it replaces.
    for text in ("ml", "machine", "learning"):
        assert (by_text[text].start_offset, by_text[text].end_offset) == (0, 2)
    assert (by_text["tutorial"].start_offset, by_text["tutorial"].end_offset) == (3, 11)
    assert by_text["ml"].token_type == "alphanum"
    assert by_text["tutorial"].token_type == "alphanum"
    assert by_text["machine"].token_type == "synonym"
    assert by_text["learning"].token_type == "synonym"


def test_synonym_graph_filter_does_not_match_across_a_gap():
    syn = laurus.SynonymDictionary()
    syn.add_synonym_group(["東京大学", "東大"])
    filt = laurus.SynonymGraphFilter(syn)

    # CJK words must touch to form one word, and a space separates these.
    tokens = laurus.WhitespaceTokenizer().tokenize("東京 大学")
    assert [t.text for t in filt.apply(tokens)] == ["東京", "大学"]


def test_synonym_graph_filter_matches_alphanumeric_words_across_a_space():
    syn = laurus.SynonymDictionary()
    syn.add_synonym_group(["ml", "machine learning"])
    filt = laurus.SynonymGraphFilter(syn)

    tokens = laurus.WhitespaceTokenizer().tokenize("machine learning")
    assert "ml" in [t.text for t in filt.apply(tokens)]
