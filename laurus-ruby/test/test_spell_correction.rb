# frozen_string_literal: true

require_relative "test_helper"

# The spell correction of a search's query string (Issue #1960), with several
# collations (Issue #1991).
class TestSpellCorrection < Minitest::Test
  # The body of each document, as in test_suggest.rb: "search" is in 2 of
  # them, "engine" in 2 and the misspelling "engin" in 1.
  BODIES = ["search engine", "search index", "engine room", "engin"].freeze

  def setup
    schema = Laurus::Schema.new
    schema.add_text_field("body")
    schema.add_integer_field("count")
    schema.set_default_fields(["body"])
    @index = Laurus::Index.new(schema: schema)
    BODIES.each_with_index do |body, i|
      @index.put_document("doc#{i}", { "body" => body })
    end
    @index.commit
  end

  # The suggested words of each word of the query, in order.
  def words(response)
    response.spell_correction.suggestions.map { |token| token["suggestions"].map { |s| s["word"] } }
  end

  # The words `query` gets with the correction's `settings`.
  def corrected(query, **settings)
    words(@index.search(query, spell_correction: settings))
  end

  def ids(response)
    response.results.map(&:id).sort
  end

  def test_a_search_reports_its_correction
    response = @index.search("serch engne", spell_correction: {}, track_total_hits: true)
    correction = response.spell_correction
    assert_instance_of Laurus::SpellCorrectionResult, correction
    # Each word as a token of `suggest`, with its field and its byte offsets
    # in the query string; one suggestion each by default.
    tokens = correction.suggestions
    assert_equal [["body", "serch", 0, 5], ["body", "engne", 6, 11]],
                 tokens.map { |t| [t["field"], t["token"], t["start_offset"], t["end_offset"]] }
    assert_equal [["search"], ["engine"]], words(response)
    search = tokens[0]["suggestions"][0]
    assert_in_delta 0.8, search["score"], 1e-6
    assert_equal 2, search["freq"]
    assert_equal 1, correction.collations.length
    collation = correction.collations[0]
    assert_equal "search engine", collation["query"]
    # The words it replaced, with their byte offsets in the query string.
    assert_equal [
      { "token" => "serch", "start_offset" => 0, "end_offset" => 5, "word" => "search" },
      { "token" => "engne", "start_offset" => 6, "end_offset" => 11, "word" => "engine" }
    ], collation["corrections"]
    # The collation is counted as `track_total_hits:` asks, and the results
    # stay the query's: it found none.
    assert_equal 3, collation["total_hits"].value
    assert_equal "eq", collation["total_hits"].relation
    assert_equal false, correction.replaced
    assert_empty response.results
    assert_equal 0, response.total_hits.value
  end

  def test_the_result_is_nil_unless_asked_for
    assert_nil @index.search("serch engne").spell_correction
    # Without a total asked for, the collation has none either.
    correction = @index.search("serch engne", spell_correction: {}).spell_correction
    assert_equal ["search engine"], correction.collations.map { |c| c["query"] }
    assert_nil correction.collations[0]["total_hits"]
    # "search" is in the index, so there is no collation.
    assert_empty @index.search("search", spell_correction: {}).spell_correction.collations
  end

  def test_replace_below_replaces_the_results
    response = @index.search("serch", spell_correction: { replace_below: 1 })
    assert_equal true, response.spell_correction.replaced
    assert_equal "search", response.spell_correction.collations[0]["query"]
    assert_equal %w[doc0 doc1], ids(response)
  end

  def test_several_collations_come_best_first
    # Issue #1991: "engim" suggests "engin" (1 edit) and "engine" (2), and
    # both find documents.
    settings = { num_sug: 2, max_collation_tries: 2, "max_collations" => 2 }
    correction = @index.search("engim", spell_correction: settings).spell_correction
    assert_equal %w[engin engine], correction.collations.map { |c| c["query"] }
    # One collation by default.
    correction = @index.search("engim", spell_correction: { num_sug: 2 }).spell_correction
    assert_equal %w[engin], correction.collations.map { |c| c["query"] }
    assert_includes correction.inspect, "collations=1"
  end

  def test_the_settings_reach_the_engine
    # `suggest_below` 0 never asks; the default, 10, asks below 10 documents.
    assert_equal [], corrected("serch", suggest_below: 0)
    assert_equal [["search"]], corrected("serch", suggest_below: 10)
    # "engin" is in the index, so by default it gets no suggestions. In
    # "always", a word the index holds is its own first suggestion, before
    # the `num_sug` the checker gives, as in Solr.
    assert_equal [[]], corrected("engin")
    assert_equal [%w[engin engine]], corrected("engin", suggest_mode: "ALWAYS")
    assert_equal [["engine"]], corrected("engin", suggest_mode: "more_popular")
    # "engine", in 2 documents, is checked only below `max_query_frequency`
    # documents (by default 1 of these 4).
    held = { suggest_mode: "always", num_sug: 2 }
    assert_equal [["engine"]], corrected("engine", **held)
    assert_equal [%w[engine engin]], corrected("engine", max_query_frequency: 3, **held)
    # "search" is 2 edits from "serh".
    assert_equal [["search"]], corrected("serh")
    assert_equal [[]], corrected("serh", max_edits: 1)
    # No term starts as "angine" does.
    assert_equal [[]], corrected("angine")
    assert_equal [["engine"]], corrected("angine", min_prefix: 0)
    # "engin" is 1 edit from "engim" and in 1 document; "engine" is 2 edits
    # away and in 2 documents. A correction gets 1 suggestion per word by
    # default, not `suggest`'s 5.
    assert_equal [["engin"]], corrected("engim")
    assert_equal [%w[engin engine]], corrected("engim", num_sug: 2)
    assert_equal [%w[engine engin]], corrected("engim", num_sug: 2, comparator: "frequency")
    assert_equal [["engin"]], corrected("engim", num_sug: 2, accuracy: 0.7)
    # Issue #1994: Jaro-Winkler scores "engine" 0.89, over the accuracy.
    assert_equal [%w[engin engine]],
                 corrected("engim", num_sug: 2, accuracy: 0.7, string_distance: "jaro_winkler")
    assert_equal [["engine"]], corrected("engim", num_sug: 2, threshold_frequency: 1)
    assert_equal [[]], corrected("engim", min_query_length: 6)
    assert_equal [[]], corrected("engim", max_query_length: 4, min_query_length: 2)
    assert_equal [["engin"]], corrected("engim", max_inspections: 5)
    # A word with no field is checked in `field`, which must be an indexed
    # Text field. String keys are read as Symbols are.
    error = assert_raises(ArgumentError) { @index.search("serch", spell_correction: { field: "nope" }) }
    assert_includes error.message, "unknown field 'nope'"
    error = assert_raises(ArgumentError) { @index.search("serch", spell_correction: { "field" => "count" }) }
    assert_includes error.message, "is not a Text field"
  end

  def test_a_key_set_to_nil_keeps_its_default
    settings = { num_sug: nil, field: nil, comparator: nil, replace_below: nil }
    response = @index.search("engim", spell_correction: settings)
    assert_equal [["engin"]], words(response)
    assert_equal false, response.spell_correction.replaced
  end

  def test_an_invalid_setting_is_an_argument_error
    {
      { num_sug: 0 } => "num_sug must be 1 or more",
      { max_inspections: 0 } => "max_inspections must be 1 or more",
      { max_edits: 3 } => "max_edits",
      { accuracy: Float::NAN } => "accuracy must be finite",
      { suggest_mode: "missing" } => 'spell_correction[:suggest_mode]: Invalid argument: unknown suggest mode "missing"',
      { comparator: "sort" } => 'spell_correction[:comparator]: Invalid argument: unknown comparator "sort"',
      { string_distance: "hamming" } =>
        'spell_correction[:string_distance]: Invalid argument: unknown string distance "hamming"',
      { size: 3 } => "spell_correction: unknown key: :size",
      { size: 3, "sort" => 1 } => 'spell_correction: unknown keys: :size, "sort"',
      { num_sug: -1 } => "spell_correction[:num_sug] must be an Integer from 0 to 4294967295, got -1",
      { max_collations: 0 } => "max_collations must be 1 or more",
      { max_collation_tries: 0 } => "max_collation_tries must be 1 or more",
      { max_collation_tries: 101 } => "more than the engine's max_collation_tries (100)",
      { max_collations: -1 } =>
        "spell_correction[:max_collations] must be an Integer from 0 to 4294967295, got -1",
      { replace_below: -1 } =>
        "spell_correction[:replace_below] must be an Integer from 0 to 18446744073709551615, got -1"
    }.each do |settings, message|
      error = assert_raises(ArgumentError) { @index.search("serch", spell_correction: settings) }
      assert_includes error.message, message, settings.inspect
    end
  end

  def test_a_value_of_the_wrong_type_is_refused
    {
      "replace_below" => "spell_correction must be a Hash, got \"replace_below\"",
      { num_sug: 2.9 } => "spell_correction[:num_sug] must be an Integer from 0 to 4294967295, got 2.9",
      { suggest_below: "1" } =>
        "spell_correction[:suggest_below] must be an Integer from 0 to 18446744073709551615, got \"1\"",
      { field: 3 } => "spell_correction[:field] must be a String, got 3",
      { accuracy: "high" } => "spell_correction[:accuracy] must be a Numeric, got \"high\"",
      { comparator: :frequency } => "spell_correction[:comparator] must be a String, got :frequency",
      { max_collation_tries: 2.5 } =>
        "spell_correction[:max_collation_tries] must be an Integer from 0 to 4294967295, got 2.5"
    }.each do |settings, message|
      error = assert_raises(TypeError) { @index.search("serch", spell_correction: settings) }
      assert_equal message, error.message, settings.inspect
    end
    # The thresholds go up to u64::MAX.
    assert_equal [["search"]], corrected("serch", suggest_below: 2**64 - 1)
  end

  # An in-memory index of `bodies` in `body`, its default field.
  def index_of(*bodies)
    schema = Laurus::Schema.new
    schema.add_text_field("body")
    schema.set_default_fields(["body"])
    index = Laurus::Index.new(schema: schema)
    bodies.each_with_index { |body, i| index.put_document("doc#{i}", { "body" => body }) }
    index.commit
    index
  end

  # The queries of the collations `query` gets in `index` with `settings`.
  def collations(index, query, **settings)
    index.search(query, spell_correction: settings).spell_correction.collations.map { |c| c["query"] }
  end

  # Issue #1998: a word written as one is split, and two written apart are
  # joined, only with the switch.
  def test_words_are_split_and_joined_when_asked
    split = index_of("ice cream", "vanilla")
    assert_equal [], collations(split, "icecream")
    assert_equal ['"ice cream"'], collations(split, "icecream", break_words: true)
    assert_equal [], collations(split, "icecream", break_words: nil)
    join = index_of("icecream parlor")
    assert_equal [], collations(join, "ice cream")
    assert_equal ["icecream"], collations(join, "ice cream", "combine_words" => true)
    assert_equal [], collations(join, "ice cream", combine_words: false)
    %w[break_words combine_words].each do |key|
      error = assert_raises(TypeError) { join.search("ice cream", spell_correction: { key.to_sym => 1 }) }
      assert_equal "spell_correction[:#{key}] must be true or false, got 1", error.message
    end
  end

  def test_a_query_object_cannot_be_corrected
    error = assert_raises(ArgumentError) do
      @index.search(Laurus::TermQuery.new("body", "serch"), spell_correction: {})
    end
    assert_includes error.message, "must be a query string"
  end

  def test_search_batch_corrects_each_query
    plain = Laurus::SearchRequest.new(query: "engne")
    responses = @index.search_batch(["serch", "engne", plain], spell_correction: { replace_below: 1 })
    assert_equal %w[search engine], responses[0, 2].map { |r| r.spell_correction.collations[0]["query"] }
    assert_equal [%w[doc0 doc1], %w[doc0 doc2]], responses[0, 2].map { |r| ids(r) }
    # A SearchRequest uses its own.
    assert_nil responses[2].spell_correction
    assert_empty responses[2].results
    error = assert_raises(ArgumentError) { @index.search_batch(["serch"], spell_correction: { size: 1 }) }
    assert_includes error.message, "unknown key: :size"
  end

  def test_a_search_request_carries_the_correction
    request = Laurus::SearchRequest.new(query: "serch", spell_correction: { replace_below: 1 })
    response = @index.search(request)
    assert_equal true, response.spell_correction.replaced
    assert_equal %w[doc0 doc1], ids(response)
    # `search`'s own keyword does not override the request's.
    response = @index.search(request, spell_correction: { suggest_below: 0 })
    assert_equal true, response.spell_correction.replaced
    error = assert_raises(ArgumentError) do
      Laurus::SearchRequest.new(query: "serch", spell_correction: { size: 1 })
    end
    assert_includes error.message, "unknown key: :size"
  end

  # An in-memory index of `bodies`, each in `body`, its default field, and in
  # `body_lm`, analyzed with lowercased words and their shingles of up to 3
  # words, as in test_suggest_phrase.rb.
  def shingle_index(*bodies)
    schema = Laurus::Schema.new
    schema.add_analyzer(
      "shingles",
      { type: "regex" },
      token_filters: [{ type: "lowercase" }, { type: "shingle", max_shingle_size: 3 }]
    )
    schema.add_text_field("body")
    schema.add_text_field("body_lm", analyzer: "shingles")
    schema.set_default_fields(["body"])
    index = Laurus::Index.new(schema: schema)
    bodies.each_with_index { |body, i| index.put_document("doc#{i}", { "body" => body, "body_lm" => body }) }
    index.commit
    index
  end

  # Two suggestions for "bxll", and two collations, each tried.
  TWO_COLLATIONS = { num_sug: 2, max_collations: 2, max_collation_tries: 2 }.freeze

  # Issue #2004: "bell" is the more frequent word, so Solr's order tries
  # "bell game" first; the field of shingles holds "ball game", so the
  # language model tries it first.
  def test_a_language_model_orders_the_collations_by_the_next_word
    index = shingle_index("ball game", "bell tower", "bell tower", "bell tower")
    assert_equal ["bell game", "ball game"], collations(index, "bxll game", **TWO_COLLATIONS)
    model = { field: "body_lm" }
    assert_equal ["ball game", "bell game"],
                 collations(index, "bxll game", language_model: model, **TWO_COLLATIONS)
    assert_equal ["ball game", "bell game"],
                 collations(index, "bxll game", "language_model" => { "field" => "body_lm" }, **TWO_COLLATIONS)
    assert_equal ["bell game", "ball game"],
                 collations(index, "bxll game", language_model: nil, **TWO_COLLATIONS)
    # Each setting reaches the model: by unigrams only, or with a separator
    # the field's shingles do not have, "bell" wins again.
    [{ gram_size: 1 }, { separator: "_" }].each do |settings|
      assert_equal ["bell game", "ball game"],
                   collations(index, "bxll game", language_model: model.merge(settings), **TWO_COLLATIONS),
                   settings.inspect
    end
    [
      { max_errors: 1, real_word_error_likelihood: 0.5 },
      { smoothing: { laplace: { alpha: 0.5 } }, gram_size: nil },
      { smoothing: { stupid_backoff: { discount: 0.5 } } },
      { smoothing: { linear_interpolation: { trigram_lambda: 0.5, bigram_lambda: 0.3, unigram_lambda: 0.2 } } }
    ].each do |settings|
      assert_equal ["ball game", "bell game"],
                   collations(index, "bxll game", language_model: model.merge(settings), **TWO_COLLATIONS),
                   settings.inspect
    end
    # A SearchRequest carries it.
    request = Laurus::SearchRequest.new(query: "bxll game",
                                        spell_correction: { language_model: model, **TWO_COLLATIONS })
    assert_equal ["ball game", "bell game"],
                 index.search(request).spell_correction.collations.map { |c| c["query"] }
  end

  # Issue #2019: no collation scores above the query as written times a
  # huge confidence, so none is tried; readings needs a language model and
  # a field that records readings, which these do not.
  def test_the_models_confidence_and_readings_reach_the_engine
    index = shingle_index("ball game", "bell tower", "bell tower", "bell tower")
    model = { field: "body_lm" }
    assert_equal ["ball game", "bell game"],
                 collations(index, "bxll game", language_model: model.merge(confidence: 0), **TWO_COLLATIONS)
    assert_equal [],
                 collations(index, "bxll game", language_model: model.merge(confidence: 1e9), **TWO_COLLATIONS)
    error = assert_raises(ArgumentError) { index.search("bxll game", spell_correction: { readings: true }) }
    assert_includes error.message, "readings needs a language_model"
    error = assert_raises(ArgumentError) do
      index.search("bxll game", spell_correction: { readings: true, language_model: model })
    end
    assert_includes error.message, "records no readings"
    error = assert_raises(TypeError) { index.search("bxll game", spell_correction: { readings: 1 }) }
    assert_equal "spell_correction[:readings] must be true or false, got 1", error.message
    assert_equal ["bell game", "ball game"],
                 collations(index, "bxll game", readings: false, **TWO_COLLATIONS)
  end

  def test_a_malformed_language_model_is_refused
    index = shingle_index("ball game", "bell tower")
    {
      "body_lm" => [TypeError, 'spell_correction[:language_model] must be a Hash, got "body_lm"'],
      {} => [ArgumentError, "spell_correction[:language_model][:field] is required"],
      { field: "body_lm", size: 1 } => [ArgumentError, "spell_correction[:language_model]: unknown key: :size"],
      { field: 3 } => [TypeError, "spell_correction[:language_model][:field] must be a String, got 3"],
      { field: "body_lm", gram_size: -1 } =>
        [ArgumentError, "spell_correction[:language_model][:gram_size] must be an Integer from 0 to 4294967295, got -1"],
      { field: "body_lm", max_errors: "1" } =>
        [TypeError, 'spell_correction[:language_model][:max_errors] must be a Numeric, got "1"'],
      { field: "body_lm", smoothing: {} } =>
        [ArgumentError, "spell_correction[:language_model][:smoothing] must have exactly one of"],
      { field: "body_lm", smoothing: { laplace: { beta: 1 } } } =>
        [ArgumentError, "spell_correction[:language_model][:smoothing][:laplace]: unknown key: :beta"],
      # The engine checks the values.
      { field: "nope" } => [ArgumentError, "language_model.field: unknown field 'nope'"],
      { field: "body_lm", separator: "" } => [ArgumentError, "language_model.separator"],
      { field: "body_lm", gram_size: 0 } => [ArgumentError, "language_model.gram_size"],
      { field: "body_lm", max_errors: 0 } => [ArgumentError, "language_model.max_errors"],
      { field: "body_lm", confidence: "1" } =>
        [TypeError, 'spell_correction[:language_model][:confidence] must be a Numeric, got "1"'],
      { field: "body_lm", confidence: -1 } =>
        [ArgumentError, "language_model.confidence must be finite and 0 or more"],
      { field: "body_lm", real_word_error_likelihood: 0 } =>
        [ArgumentError, "language_model.real_word_error_likelihood"],
      { field: "body_lm", smoothing: { laplace: { alpha: 0 } } } =>
        [ArgumentError, "language_model.smoothing: alpha must be finite and above 0"],
      { field: "body_lm", smoothing: { stupid_backoff: { discount: 0 } } } =>
        [ArgumentError, "language_model.smoothing: discount must be finite and above 0"],
      { field: "body_lm",
        smoothing: { linear_interpolation: { trigram_lambda: 0.5, bigram_lambda: 0.5, unigram_lambda: 0.5 } } } =>
        [ArgumentError, "language_model.smoothing: the lambdas must sum to 1"]
    }.each do |model, (klass, message)|
      error = assert_raises(klass) do
        index.search("bxll game", spell_correction: { language_model: model, **TWO_COLLATIONS })
      end
      assert_includes error.message, message, model.inspect
    end
  end
end
