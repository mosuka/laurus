# frozen_string_literal: true

require "set"
require_relative "test_helper"

# Integration tests for `GeoNearestQuery` (Issue #2142).
#
# Covers the hits, their order and their scores, the same hits from the DSL,
# what the clauses of a `BooleanQuery` and the filter of a `SearchRequest` do
# to the `k` documents, the largest distance, and the centers rejected when
# the query is built.
#
# The two places nearest to the center are bars, so that the nearest cafes
# are found only among the cafes. "mirror" is at the center with its latitude
# and longitude swapped.
class TestGeoNearest < Minitest::Test
  # How far each place is from (10, 30) is in the comment, in meters.
  PLACES = {
    "bar_near" => ["bar", 10.001, 30.0], # 111
    "bar_next" => ["bar", 10.0, 30.002], # 219
    "cafe_closed" => ["cafe closed", 10.003, 30.0], # 334
    "cafe_near" => ["cafe", 10.0, 30.004], # 438
    "cafe_next" => ["cafe", 10.005, 30.0], # 556
    "cafe_far" => ["cafe", 10.1, 30.0], # 11,119
    "mirror" => ["cafe", 30.0, 10.0]
  }.freeze

  def setup
    schema = Laurus::Schema.new
    schema.add_text_field("kind")
    schema.add_geo_field("location")
    @index = Laurus::Index.new(schema: schema)
    PLACES.each do |id, (kind, lat, lon)|
      @index.put_document(id, { "kind" => kind, "location" => { "lat" => lat, "lon" => lon } })
    end
    @index.commit
  end

  def nearest(k, **kwargs)
    Laurus::GeoNearestQuery.k_nearest("location", 10.0, 30.0, k, **kwargs)
  end

  def kind(term)
    Laurus::TermQuery.new("kind", term)
  end

  def ranked(query)
    @index.search(query, limit: 20).results.map(&:id)
  end

  def test_the_nearest_come_first
    results = @index.search(nearest(3), limit: 20).results
    assert_equal %w[bar_near bar_next cafe_closed], results.map(&:id)
    { 0 => 0.001, 2 => 0.003 }.each do |rank, degrees|
      km = 6371.0 * degrees * Math::PI / 180
      assert_in_delta 1 / (1 + km), results[rank].score, 1e-6
    end
  end

  def test_the_dsl_gives_the_same_hits
    dsl = ranked("location:geo_nearest(10, 30, 4)")
    assert_equal %w[bar_near bar_next cafe_closed cafe_near], dsl
    assert_equal dsl, ranked(nearest(4))
  end

  def test_must_and_must_not_narrow_the_documents
    query = Laurus::BooleanQuery.new
    query.must(kind("cafe"))
    query.must_not(kind("closed"))
    query.must(nearest(2))
    assert_equal %w[cafe_near cafe_next], ranked(query)
  end

  def test_should_does_not_narrow_the_documents
    query = Laurus::BooleanQuery.new
    query.should(kind("cafe"))
    query.must(nearest(2))
    assert_equal %w[bar_near bar_next], ranked(query)
  end

  def test_the_nearest_are_left_out_by_must_not
    query = Laurus::BooleanQuery.new
    query.must(kind("cafe"))
    query.must_not(nearest(1))
    assert_equal Set["cafe_near", "cafe_next", "cafe_far", "mirror"], ranked(query).to_set
  end

  def test_the_filter_of_a_request_narrows_the_documents
    request = Laurus::SearchRequest.new(lexical_query: nearest(2), filter_query: kind("cafe"), limit: 20)
    assert_equal %w[cafe_closed cafe_near], @index.search(request).results.map(&:id)
  end

  def test_the_nearest_as_a_filter
    # The filter picks its 3 documents on its own: 2 bars and a cafe.
    request = Laurus::SearchRequest.new(lexical_query: kind("cafe"), filter_query: nearest(3), limit: 20)
    assert_equal %w[cafe_closed], @index.search(request).results.map(&:id)
  end

  def test_max_radius_leaves_out_what_is_farther
    assert_equal %w[bar_near bar_next], ranked(nearest(10, max_radius_m: 300.0))
    assert_equal PLACES.keys, ranked(nearest(10, max_radius_m: nil))
    assert_equal PLACES.keys, ranked(nearest(10))
  end

  def test_an_invalid_center_is_rejected_when_built
    [
      [95.0, 0.0, "latitude: 95"], [0.0, -181.0, "longitude: -181"], [Float::NAN, 0.0, "latitude: NaN"]
    ].each do |lat, lon, message|
      error = assert_raises(ArgumentError) { Laurus::GeoNearestQuery.k_nearest("location", lat, lon, 10) }
      assert_includes error.message, message
    end
  end

  def test_the_inspect
    expected = "GeoNearestQuery.k_nearest(field='location', lat=10, lon=30, k=5)"
    assert_equal expected, nearest(5).inspect
    assert_equal expected, nearest(5).to_s
  end
end
