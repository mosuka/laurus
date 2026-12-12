# frozen_string_literal: true

require_relative "test_helper"

# Spelling suggestions through Index#suggest (Issue #1945).
class TestSuggest < Minitest::Test
  # The body of each document: "search" is in 2 of them, "engine" in 2 and
  # the misspelling "engin" in 1.
  BODIES = ["search engine", "search index", "engine room", "engin"].freeze

  def setup
    schema = Laurus::Schema.new
    schema.add_text_field("body")
    schema.add_integer_field("count")
    @index = Laurus::Index.new(schema: schema)
    BODIES.each_with_index do |body, i|
      @index.put_document("doc#{i}", { "body" => body })
    end
    @index.commit
  end

  # The suggested words of each token, in order.
  def words(response)
    response["tokens"].map { |token| token["suggestions"].map { |s| s["word"] } }
  end

  def test_each_token_gets_its_suggestions
    response = @index.suggest("body", "serch engne")
    tokens = response["tokens"]
    assert_equal [["serch", 0, 5], ["engne", 6, 11]],
                 tokens.map { |t| [t["token"], t["start_offset"], t["end_offset"]] }
    assert_equal [["search"], %w[engine engin]], words(response)
    search = tokens[0]["suggestions"][0]
    # "search" is 1 edit from "serch", whose length is 5, and is in 2
    # documents.
    assert_in_delta 0.8, search["score"], 1e-6
    assert_equal 2, search["freq"]
  end

  def test_a_token_without_suggestions_is_listed
    # Each token names its field, as a search's spell correction does
    # (Issue #1960).
    expected = {
      "tokens" => [
        { "field" => "body", "token" => "search", "start_offset" => 0, "end_offset" => 6, "suggestions" => [] }
      ]
    }
    assert_equal expected, @index.suggest("body", "search")
    assert_equal({ "tokens" => [] }, @index.suggest("body", ""))
  end

  def test_the_settings_reach_the_engine
    # "engin" is in the index, so by default it gets no suggestions.
    assert_equal [[]], words(@index.suggest("body", "engin"))
    %w[always MORE_POPULAR].each do |mode|
      assert_equal [["engine"]], words(@index.suggest("body", "engin", suggest_mode: mode)), mode
    end
    # "engine", in 2 documents, gets "engin", in 1, only in the mode that
    # suggests words fewer documents hold.
    assert_equal [["engin"]],
                 words(@index.suggest("body", "engine", suggest_mode: "always", max_query_frequency: 3))
    assert_equal [[]],
                 words(@index.suggest("body", "engine", suggest_mode: "more_popular", max_query_frequency: 3))
    # "search" is 2 edits from "serh".
    assert_equal [["search"]], words(@index.suggest("body", "serh"))
    assert_equal [[]], words(@index.suggest("body", "serh", max_edits: 1))
    # No term starts as "angine" does; with no shared prefix, "engine" is 1
    # edit away ("engin", 2 edits away, still has to share the first code
    # point).
    assert_equal [[]], words(@index.suggest("body", "angine"))
    assert_equal [["engine"]], words(@index.suggest("body", "angine", min_prefix: 0))
    # "engin" is 1 edit from "engim" and in 1 document; "engine" is 2 edits
    # away and in 2 documents.
    assert_equal [%w[engin engine]], words(@index.suggest("body", "engim"))
    assert_equal [["engin"]], words(@index.suggest("body", "engim", num_sug: 1))
    assert_equal [%w[engine engin]], words(@index.suggest("body", "engim", comparator: "frequency"))
    assert_equal [[]], words(@index.suggest("body", "engim", min_query_length: 6))
    assert_equal [[]], words(@index.suggest("body", "engim", min_query_length: 2, max_query_length: 4))
    assert_equal [["engin"]], words(@index.suggest("body", "engim", accuracy: 0.7))
    # Issue #1994: "engine" scores 0.6 by the internal distance, under an
    # accuracy of 0.7, and 0.89 by Jaro-Winkler.
    assert_equal [%w[engin engine]],
                 words(@index.suggest("body", "engim", accuracy: 0.7, string_distance: "JARO_WINKLER"))
    assert_equal [["engine"]], words(@index.suggest("body", "engim", threshold_frequency: 1))
    # The other settings at their defaults change nothing, and nil is the
    # same as leaving a keyword out.
    assert_equal [%w[engin engine]],
                 words(@index.suggest("body", "engim", min_prefix: 1, max_inspections: 5, num_sug: nil))
  end

  def test_an_invalid_setting_is_an_argument_error
    {
      { num_sug: 0 } => "num_sug must be 1 or more",
      { max_inspections: 0 } => "max_inspections must be 1 or more",
      { max_edits: 3 } => "max_edits",
      { accuracy: Float::NAN } => "accuracy must be finite",
      { suggest_mode: "missing" } => 'unknown suggest mode "missing"',
      { comparator: "sort" } => 'unknown comparator "sort"',
      { string_distance: "hamming" } => 'unknown string distance "hamming"'
    }.each do |keywords, message|
      error = assert_raises(ArgumentError) { @index.suggest("body", "serch", **keywords) }
      assert_includes error.message, message, keywords.inspect
    end
  end

  def test_a_field_that_is_not_an_indexed_text_field_is_refused
    {
      "nope" => "unknown field 'nope'",
      "_id" => "holds the document ids",
      "count" => "is not a Text field"
    }.each do |field, message|
      error = assert_raises(ArgumentError) { @index.suggest(field, "serch") }
      assert_includes error.message, message, field
    end
  end

  def test_an_unknown_keyword_or_a_value_of_the_wrong_type_is_refused
    error = assert_raises(ArgumentError) { @index.suggest("body", "serch", size: 3) }
    assert_equal "unknown keyword: :size", error.message
    error = assert_raises(ArgumentError) { @index.suggest("body", "serch", size: 3, sort: "score") }
    assert_equal "unknown keywords: :size, :sort", error.message
    error = assert_raises(ArgumentError) { @index.suggest("body", "serch", "num_sug" => 3) }
    assert_equal 'unknown keyword: "num_sug"', error.message
    # A count is an Integer from 0 to 4294967295, as over the server: a
    # Float is not truncated.
    {
      -1 => [ArgumentError, "num_sug must be an Integer from 0 to 4294967295, got -1"],
      2**32 => [ArgumentError, "num_sug must be an Integer from 0 to 4294967295, got 4294967296"],
      2.9 => [TypeError, "num_sug must be an Integer from 0 to 4294967295, got 2.9"],
      "3" => [TypeError, 'num_sug must be an Integer from 0 to 4294967295, got "3"']
    }.each do |value, (klass, message)|
      error = assert_raises(klass) { @index.suggest("body", "serch", num_sug: value) }
      assert_equal message, error.message, value.inspect
    end
    assert_raises(TypeError) { @index.suggest("body", "serch", suggest_mode: 1) }
  end
end
