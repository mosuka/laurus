"""The limits of the memory that the query caches take (Issue #2105).

What the caches take is not visible from Python, so these tests cover the
value object and that an index opens, searches and reloads with it.
"""

import pytest

import laurus

MIB = 1024 * 1024


def test_an_omitted_limit_keeps_its_default():
    default = laurus.QueryCacheLimits()
    assert default.max_cache_memory == 512 * MIB
    assert default.max_filter_cache_memory == 128 * MIB

    limits = laurus.QueryCacheLimits(max_cache_memory=8 * 1024 * MIB)
    assert limits.max_cache_memory == 8 * 1024 * MIB
    assert limits.max_filter_cache_memory == 128 * MIB

    limits = laurus.QueryCacheLimits(max_cache_memory=None, max_filter_cache_memory=0)
    assert limits.max_cache_memory == 512 * MIB
    assert limits.max_filter_cache_memory == 0
    assert repr(limits) == (
        "QueryCacheLimits(max_cache_memory=536870912, max_filter_cache_memory=0)"
    )


@pytest.mark.parametrize("name", ["max_cache_memory", "max_filter_cache_memory"])
@pytest.mark.parametrize(("value", "error"), [(-1, OverflowError), (1.5, TypeError), ("1GB", TypeError)])
def test_a_limit_that_is_not_a_number_of_bytes_is_refused(name, value, error):
    with pytest.raises(error):
        laurus.QueryCacheLimits(**{name: value})


@pytest.mark.parametrize(
    "limits",
    [None, laurus.QueryCacheLimits(), laurus.QueryCacheLimits(4096, 4096), laurus.QueryCacheLimits(0, 0)],
    ids=["omitted", "default", "small", "off"],
)
def test_searches_match_the_same_documents_whatever_the_limits(tmp_path, limits):
    schema = laurus.Schema()
    schema.add_text_field("title")
    schema.add_text_field("kind")
    index = laurus.Index(path=str(tmp_path), schema=schema, query_cache_limits=limits)
    for i in range(6):
        kind = "even" if i % 2 == 0 else "odd"
        index.put_document(f"doc{i}", {"title": f"rust {i}", "kind": kind})
        index.commit()

    request = laurus.SearchRequest(
        lexical_query=laurus.TermQuery("title", "rust"),
        filter_query=laurus.TermQuery("kind", "even"),
    )

    def ids():
        return sorted(r.id for r in index.search(request).results)

    # The second search is the one that the caches may answer.
    assert [ids(), ids()] == [["doc0", "doc2", "doc4"]] * 2
    index.reload()
    assert [ids(), ids()] == [["doc0", "doc2", "doc4"]] * 2
