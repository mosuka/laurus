# frozen_string_literal: true

require_relative "test_helper"

# Integration tests for `SortBy` and `DistanceFrom` (Issue #2143).
#
# Covers the order and the distances for a Geo and a Geo3d field, the order by
# the value of a field, the distance returned without an order (beside a
# vector query and in the hits of a group too), the methods that take both,
# and the values they refuse.
#
# The places are added in none of the orders the tests expect. "twin" has two
# points, and "nowhere" has none.
class TestSortByDistance < Minitest::Test
  CENTER = { "lat" => 10.0, "lon" => 30.0 }.freeze
  ORIGIN = { "x" => 0.0, "y" => 0.0, "z" => 0.0 }.freeze

  # The points this many degrees north of the center.
  def self.north(*degrees)
    degrees.map { |d| { "lat" => 10.0 + d, "lon" => 30.0 } }
  end

  def self.meters(degrees)
    6_371_000.0 * degrees * Math::PI / 180
  end

  # The kind, the year, the points, the position (5, 50, 300 or 2,000 m from
  # the origin) and the vector of each place.
  PLACES = {
    "far" => ["cafe", 2002, north(0.1), { "x" => 0.0, "y" => 0.0, "z" => 300.0 }, [1.0, 0.0]],
    "near" => ["cafe", 2003, north(0.001), { "x" => 3.0, "y" => 4.0, "z" => 0.0 }, [0.0, 1.0]],
    "nowhere" => ["cafe", 2000, nil, nil, [0.9, 0.1]],
    "twin" => ["cafe", 2004, north(1.0, 0.05), { "x" => 2000.0, "y" => 0.0, "z" => 0.0 }, [0.5, 0.5]],
    "mid" => ["cafe", 2001, north(0.01), { "x" => 0.0, "y" => 30.0, "z" => 40.0 }, [0.6, 0.4]],
    "bar" => ["bar", 1999, north(0.0), ORIGIN, [0.1, 0.9]]
  }.freeze
  # The distance of each cafe, the nearest first.
  DISTANCES = {
    "near" => meters(0.001),
    "mid" => meters(0.01),
    "twin" => meters(0.05),
    "far" => meters(0.1),
    "nowhere" => nil
  }.freeze
  POSITIONS = { "near" => 5.0, "mid" => 50.0, "far" => 300.0, "twin" => 2000.0, "nowhere" => nil }.freeze
  FARTHEST_FIRST = %w[far twin mid near nowhere].freeze
  BY_YEAR = %w[nowhere mid far near twin].freeze

  def setup
    schema = Laurus::Schema.new
    schema.add_text_field("kind")
    schema.add_integer_field("year")
    schema.add_geo_field("location", multi_valued: true)
    schema.add_geo_field("unstored", stored: false)
    schema.add_geo3d_field("position")
    schema.add_flat_field("vec", 2)
    @index = Laurus::Index.new(schema: schema)
    PLACES.each do |id, (kind, year, location, position, vec)|
      doc = { "kind" => kind, "year" => year, "vec" => vec }
      doc.merge!("location" => location, "unstored" => location[0], "position" => position) if location
      @index.put_document(id, doc)
      # Two segments, so that the order is merged from both.
      @index.commit if id == "nowhere"
    end
    @index.commit
  end

  def near(**kwargs)
    Laurus::SortBy.new("location", center: CENTER, **kwargs)
  end

  def from_center
    Laurus::DistanceFrom.new("location", CENTER)
  end

  def cafes(**kwargs)
    @index.search("kind:cafe", **kwargs).results
  end

  # The results are `expected`, ids with their distances, in this order.
  def assert_distances(expected, results)
    assert_equal expected.keys, results.map(&:id)
    results.each do |result|
      distance = expected[result.id]
      if distance.nil?
        assert_nil result.distance
      else
        assert_in_delta distance, result.distance, 1e-6
      end
    end
  end

  def test_the_nearest_come_first_with_their_distances
    assert_distances DISTANCES, cafes(sort_by: near)
  end

  def test_the_farthest_come_first_when_descending
    # "twin" counts with its closest point, and "nowhere" is still last.
    expected = FARTHEST_FIRST.to_h { |id| [id, DISTANCES[id]] }
    assert_distances expected, cafes(sort_by: near(order: "desc"))
  end

  def test_a_geo3d_field_is_measured_in_a_straight_line
    assert_distances POSITIONS, cafes(sort_by: Laurus::SortBy.new("position", center: ORIGIN))
  end

  def test_the_pages_follow_the_order
    assert_distances DISTANCES.slice("mid", "twin"), cafes(limit: 2, offset: 1, sort_by: near)
  end

  def test_a_field_orders_by_its_value
    { {} => BY_YEAR, { order: "ASC" } => BY_YEAR, { order: "desc" } => BY_YEAR.reverse }.each do |kwargs, expected|
      results = cafes(sort_by: Laurus::SortBy.new("year", **kwargs))
      assert_equal expected, results.map(&:id), kwargs.inspect
      assert_equal [nil], results.map(&:distance).uniq
    end
  end

  def test_a_distance_does_not_order_the_results
    plain = cafes
    assert_equal [nil], plain.map(&:distance).uniq
    order = plain.map(&:id)
    refute_equal DISTANCES.keys, order
    assert_distances order.to_h { |id| [id, DISTANCES[id]] }, cafes(distance: from_center)
  end

  def test_a_distance_beside_a_vector_query
    query = Laurus::VectorQuery.new("vec", [1.0, 0.0])
    results = @index.search(query, limit: 3, distance: from_center).results
    assert_distances %w[far nowhere mid].to_h { |id| [id, DISTANCES[id]] }, results
  end

  def test_the_hits_of_a_group_have_their_distances
    results = cafes(group_by: Laurus::GroupBy.new("kind", group_size: 5), distance: from_center)
    assert_equal 1, results.size
    hits = [results[0], *results[0].inner_hits]
    assert_equal DISTANCES.keys.sort, hits.map(&:id).sort
    assert_distances hits.to_h { |hit| [hit.id, DISTANCES[hit.id]] }, hits
  end

  def test_a_distance_wins_over_the_center_of_the_order
    results = cafes(sort_by: near, distance: Laurus::DistanceFrom.new("position", ORIGIN))
    assert_distances DISTANCES.keys.to_h { |id| [id, POSITIONS[id]] }, results
  end

  def test_a_request_and_a_batch_take_both
    request = Laurus::SearchRequest.new(
      lexical_query: Laurus::TermQuery.new("kind", "cafe"),
      sort_by: near(order: "desc"),
      distance: Laurus::DistanceFrom.new("position", ORIGIN)
    )
    expected = FARTHEST_FIRST.to_h { |id| [id, POSITIONS[id]] }
    assert_distances expected, @index.search(request).results

    # The request in the batch keeps its own.
    batch = @index.search_batch(
      ["kind:cafe", request], sort_by: Laurus::SortBy.new("year"), distance: from_center
    )
    assert_distances BY_YEAR.to_h { |id| [id, DISTANCES[id]] }, batch[0].results
    assert_distances expected, batch[1].results
  end

  def test_the_accessors_and_inspect
    sort_by = Laurus::SortBy.new("location", order: "DESC", center: CENTER)
    assert_equal ["location", "desc", CENTER], [sort_by.field, sort_by.order, sort_by.center]
    assert_equal "SortBy(field='location', order='desc', center=#{CENTER.inspect})", sort_by.inspect
    assert_equal sort_by.inspect, sort_by.to_s
    by_year = Laurus::SortBy.new("year")
    assert_equal "asc", by_year.order
    assert_nil by_year.center
    assert_equal "SortBy(field='year', order='asc', center=nil)", by_year.inspect

    distance = Laurus::DistanceFrom.new("position", ORIGIN)
    assert_equal ["position", ORIGIN], [distance.field, distance.center]
    assert_equal "DistanceFrom(field='position', center=#{ORIGIN.inspect})", distance.inspect
    assert_equal distance.inspect, distance.to_s
  end

  def test_an_invalid_center_is_rejected_when_built
    [
      [[10.0, 30.0], TypeError, 'center must be a Hash with the keys "lat" and "lon"'],
      [nil, TypeError, "got NilClass"],
      [[{ "lat" => 95.0, "lon" => 0.0 }], TypeError, "got Array"],
      [{ "lat" => 10.0 }, ArgumentError, "center: Hash must have 'lat' and 'lon' keys"],
      [{ "lat" => 95.0, "lon" => 0.0 }, ArgumentError, "latitude: 95"],
      [{ "lat" => "x", "lon" => 0.0 }, TypeError, "center: "]
    ].each do |center, error, message|
      raised = assert_raises(error) { Laurus::DistanceFrom.new("location", center) }
      assert_includes raised.message, message
      # A `center: nil` is the same as leaving it out.
      next if center.nil?

      raised = assert_raises(error) { Laurus::SortBy.new("location", center: center) }
      assert_includes raised.message, message
    end
  end

  def test_an_unknown_order_is_rejected_when_built
    error = assert_raises(ArgumentError) { Laurus::SortBy.new("year", order: "down") }
    assert_includes error.message, 'unknown sort order "down"'
  end

  def test_a_value_of_another_class_is_rejected
    request = ->(**kwargs) { Laurus::SearchRequest.new(query: "kind:cafe", **kwargs) }
    batch = ->(**kwargs) { @index.search_batch(["kind:cafe"], **kwargs) }
    [method(:cafes), request, batch].each do |call|
      error = assert_raises(TypeError) { call.call(sort_by: "year") }
      assert_equal "sort_by must be a Laurus::SortBy", error.message
      error = assert_raises(TypeError) { call.call(distance: near) }
      assert_equal "distance must be a Laurus::DistanceFrom", error.message
    end
  end

  def test_the_engine_refuses_a_field_it_cannot_use
    sort = ->(*args, **kwargs) { { sort_by: Laurus::SortBy.new(*args, **kwargs) } }
    distance = ->(*args) { { distance: Laurus::DistanceFrom.new(*args) } }
    [
      [sort.call("yaer"), "unknown field 'yaer'"],
      [sort.call("location"), "give a center"],
      [sort.call("unstored", center: CENTER), "is not stored"],
      [sort.call("position", center: CENTER), "is a Geo3d field"],
      [distance.call("year", CENTER), "holds no points"],
      [distance.call("location", ORIGIN), "is a Geo field"]
    ].each do |kwargs, message|
      error = assert_raises(ArgumentError) { cafes(**kwargs) }
      assert_includes error.message, message
    end
  end

  def test_a_vector_query_cannot_be_sorted
    error = assert_raises(ArgumentError) do
      @index.search(Laurus::VectorQuery.new("vec", [1.0, 0.0]), sort_by: near)
    end
    assert_includes error.message, "cannot be combined with a vector query"
  end
end
