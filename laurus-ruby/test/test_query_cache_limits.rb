# frozen_string_literal: true

require_relative "test_helper"

# The limits of the memory that the query caches take (Issue #2105).
#
# What the caches take is not visible from Ruby, so these tests cover the
# value object and that an index opens and searches with it.
class TestQueryCacheLimits < Minitest::Test
  MIB = 1024 * 1024

  def read(limits)
    [limits.max_cache_memory, limits.max_filter_cache_memory]
  end

  def test_an_omitted_limit_keeps_its_default
    assert_equal [512 * MIB, 128 * MIB], read(Laurus::QueryCacheLimits.new)
    assert_equal [8192 * MIB, 128 * MIB], read(Laurus::QueryCacheLimits.new(max_cache_memory: 8192 * MIB))
    limits = Laurus::QueryCacheLimits.new(max_filter_cache_memory: 0)
    assert_equal [512 * MIB, 0], read(limits)
    assert_equal "QueryCacheLimits(max_cache_memory=536870912, max_filter_cache_memory=0)", limits.inspect
  end

  def test_a_limit_that_is_not_a_number_of_bytes_is_refused
    %i[max_cache_memory max_filter_cache_memory].each do |name|
      [-1, 2**64].each do |value|
        error = assert_raises(RangeError, "#{name}: #{value}") { Laurus::QueryCacheLimits.new(name => value) }
        assert_equal "QueryCacheLimits: #{name} must be an Integer from 0 to 18446744073709551615, got #{value}", error.message
      end
      # A Float is not cut down to an integer: 0.5 would turn the caches off.
      [0.5, -0.5, 2.0, "1GB", true].each do |value|
        assert_raises(TypeError, "#{name}: #{value}") { Laurus::QueryCacheLimits.new(name => value) }
      end
    end
    assert_raises(ArgumentError) { Laurus::QueryCacheLimits.new(max_memory: 0) }
  end

  def test_searches_match_the_same_documents_whatever_the_limits
    {
      "default" => Laurus::QueryCacheLimits.new,
      "small" => Laurus::QueryCacheLimits.new(max_cache_memory: 4096, max_filter_cache_memory: 4096),
      "off" => Laurus::QueryCacheLimits.new(max_cache_memory: 0, max_filter_cache_memory: 0)
    }.each do |label, limits|
      schema = Laurus::Schema.new
      schema.add_text_field("title")
      index = Laurus::Index.new(schema: schema, query_cache_limits: limits)
      %w[a b c].each do |id|
        index.put_document(id, { "title" => "rust #{id}" })
        index.commit
      end
      # The second search is the one that the caches may answer.
      2.times do
        ids = index.search("title:rust", limit: 10).results.map(&:id)
        assert_equal %w[a b c], ids.sort, label
      end
    end
  end
end
