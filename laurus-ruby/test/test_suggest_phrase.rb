# frozen_string_literal: true

require_relative "test_helper"

# Phrase suggestions through Index#suggest_phrase (Issue #2004).
class TestSuggestPhrase < Minitest::Test
  # The settings that let the text as written compete: "noble" is in the
  # index, so it gets candidates only in "always", and with a confidence of
  # 0 the text as written is returned too.
  EVERY_SUGGESTION = { suggest_mode: "always", confidence: 0 }.freeze

  # Elasticsearch's example: "noble warriors" and "nobel prize", each in
  # `body` and in `body_lm`, analyzed with lowercased words and their
  # shingles of up to 3 words; with an Integer field `count`.
  def setup
    schema = Laurus::Schema.new
    schema.add_analyzer(
      "shingles",
      { type: "regex" },
      token_filters: [{ type: "lowercase" }, { type: "shingle", max_shingle_size: 3 }]
    )
    schema.add_text_field("body")
    schema.add_text_field("body_lm", analyzer: "shingles")
    schema.add_integer_field("count")
    schema.set_default_fields(["body"])
    @index = Laurus::Index.new(schema: schema)
    ["noble warriors", "nobel prize"].each_with_index do |body, i|
      @index.put_document("doc#{i}", { "body" => body, "body_lm" => body })
    end
    @index.commit
  end

  # The texts of the suggestions, best first.
  def texts(response)
    response["suggestions"].map { |s| s["text"] }
  end

  # The score of each suggestion, by its text.
  def scores(response)
    response["suggestions"].to_h { |s| [s["text"], s["score"]] }
  end

  # The suggestions of "noble prize" with EVERY_SUGGESTION and `settings`.
  def suggest(**settings)
    @index.suggest_phrase("body_lm", "noble prize", **EVERY_SUGGESTION, **settings)
  end

  def test_a_phrase_is_corrected_by_the_next_word
    # The field of shingles holds the bigram "nobel prize", so "nobel" wins
    # over "noble", which the field holds too.
    response = @index.suggest_phrase("body_lm", "noble prize", suggest_mode: "always",
                                                               pre_tag: "<em>", post_tag: "</em>")
    assert_equal 1, response["suggestions"].length
    suggestion = response["suggestions"][0]
    assert_equal "nobel prize", suggestion["text"]
    assert_equal "<em>nobel</em> prize", suggestion["highlighted"]
    assert_operator suggestion["score"], :>, 0
    # Without the tags there is no highlight.
    plain = @index.suggest_phrase("body_lm", "noble prize", suggest_mode: "always")
    assert_equal [{ "text" => "nobel prize", "score" => suggestion["score"], "highlighted" => nil }],
                 plain["suggestions"]
    # In the default mode both words are in the field, so neither gets
    # candidates; "nobl" is not, and gets "nobel" and "noble".
    assert_equal({ "suggestions" => [] }, @index.suggest_phrase("body_lm", "noble prize"))
    assert_equal ["nobel prize", "noble prize"], texts(@index.suggest_phrase("body_lm", "nobl prize"))
  end

  def test_the_settings_reach_the_engine
    every = suggest
    assert_equal ["nobel prize", "noble prize"], texts(every)
    # `confidence:`, 1.0 by default, keeps only the suggestions that score
    # above the text as written.
    assert_equal ["nobel prize"], texts(suggest(confidence: nil))
    assert_equal ["nobel prize"], texts(suggest(size: 1))
    # Without the bigram, "noble" is the more likely word: by unigrams only,
    # or with a separator the field's shingles do not have.
    assert_equal ["noble prize", "nobel prize"], texts(suggest(gram_size: 1))
    assert_equal ["noble prize", "nobel prize"], texts(suggest(separator: "_"))
    # A text of `token_limit:` words or more gets no suggestion.
    assert_equal [], texts(suggest(token_limit: 2))
    # A word kept as written scores lower with a lower likelihood.
    assert_operator scores(suggest(real_word_error_likelihood: 0.5))["noble prize"], :<,
                    scores(every)["noble prize"]
    # Each smoothing scores the n-grams the field lacks its own way; stupid
    # backoff with its default discount is the default. String keys are
    # read as Symbols are.
    [
      { stupid_backoff: { discount: 0.3 } },
      { "laplace" => { "alpha" => 0.7 } },
      { linear_interpolation: { trigram_lambda: 0.5, bigram_lambda: 0.3, unigram_lambda: 0.2 } }
    ].each do |smoothing|
      refute_equal scores(every), scores(suggest(smoothing: smoothing)), smoothing.inspect
    end
    assert_equal scores(every), scores(suggest(smoothing: { stupid_backoff: {} }))
    assert_equal scores(suggest(smoothing: { laplace: { alpha: 0.5 } })),
                 scores(suggest(smoothing: { laplace: { alpha: nil } }))
    # Levenshtein divides the edits by the longer length.
    assert_operator scores(suggest(string_distance: "levenshtein"))["nobel prize"], :<,
                    scores(every)["nobel prize"]
    # The candidates' checker: each of these leaves "noble" no candidate.
    [
      { min_prefix: 4 },
      { min_query_length: 6 },
      { max_query_length: 4, min_query_length: 2 },
      { accuracy: 0.9 },
      { threshold_frequency: 2 }
    ].each do |settings|
      assert_equal ["noble prize"], texts(suggest(**settings)), settings.inspect
    end
    # The other settings change nothing here; the engine checks each.
    {
      { size: 0 } => "size must be 1 to 100, got 0",
      { gram_size: 0 } => "gram_size must be 1 or more, got 0",
      { real_word_error_likelihood: 0 } => "real_word_error_likelihood must be finite and above 0",
      { confidence: -1 } => "confidence must be finite and at least 0",
      { max_errors: 0 } => "max_errors must be finite and above 0",
      { separator: "" } => "separator must not be empty",
      { token_limit: 0 } => "token_limit must be 1 to 1000, got 0",
      { num_sug: 0 } => "num_sug must be 1 or more",
      { max_edits: 3 } => "max_edits",
      { max_inspections: 0 } => "max_inspections must be 1 or more",
      { max_query_frequency: Float::NAN } => "max_query_frequency must be finite",
      { suggest_mode: "missing" } => 'unknown suggest mode "missing"',
      { comparator: "sort" } => 'unknown comparator "sort"',
      { string_distance: "hamming" } => 'unknown string distance "hamming"'
    }.each do |settings, message|
      error = assert_raises(ArgumentError) { suggest(**settings) }
      assert_includes error.message, message, settings.inspect
    end
  end

  def test_a_malformed_smoothing_is_refused
    {
      "laplace" => [TypeError, 'smoothing must be a Hash, got "laplace"'],
      {} => [ArgumentError,
             "smoothing must have exactly one of :stupid_backoff, :laplace and :linear_interpolation"],
      { laplace: {}, stupid_backoff: {} } => [ArgumentError, "smoothing must have exactly one of"],
      { laplaces: {} } => [ArgumentError, "smoothing: unknown key: :laplaces"],
      { laplace: 0.5 } => [TypeError, "smoothing[:laplace] must be a Hash, got 0.5"],
      { laplace: { beta: 1 } } => [ArgumentError, "smoothing[:laplace]: unknown key: :beta"],
      { laplace: { alpha: "0.5" } } => [TypeError, 'smoothing[:laplace][:alpha] must be a Numeric, got "0.5"'],
      { stupid_backoff: { alpha: 0.5 } } => [ArgumentError, "smoothing[:stupid_backoff]: unknown key: :alpha"],
      { linear_interpolation: { trigram_lambda: 0.5, bigram_lambda: 0.5 } } =>
        [ArgumentError, "smoothing[:linear_interpolation][:unigram_lambda] is required"],
      # The engine checks the values.
      { laplace: { alpha: -1 } } => [ArgumentError, "alpha must be finite and above 0"],
      { stupid_backoff: { discount: 0 } } => [ArgumentError, "discount must be finite and above 0"],
      { linear_interpolation: { trigram_lambda: 0.5, bigram_lambda: 0.5, unigram_lambda: 0.5 } } =>
        [ArgumentError, "the lambdas must sum to 1"]
    }.each do |smoothing, (klass, message)|
      error = assert_raises(klass) { @index.suggest_phrase("body_lm", "noble prize", smoothing: smoothing) }
      assert_includes error.message, message, smoothing.inspect
    end
  end

  def test_a_model_set_to_nil_is_left_out
    laplace = suggest(smoothing: { laplace: { alpha: 0.7 } })
    assert_equal laplace, suggest(smoothing: { laplace: { alpha: 0.7 }, stupid_backoff: nil })
    assert_equal suggest, suggest(smoothing: nil)
  end

  def test_the_highlight_takes_both_tags
    [{ pre_tag: "<em>" }, { post_tag: "</em>" }].each do |tags|
      error = assert_raises(ArgumentError) { @index.suggest_phrase("body_lm", "noble prize", **tags) }
      assert_equal "pre_tag and post_tag must be set together", error.message
    end
  end

  def test_an_unknown_keyword_or_a_value_of_the_wrong_type_is_refused
    error = assert_raises(ArgumentError) { @index.suggest_phrase("body_lm", "noble prize", sise: 3) }
    assert_equal "unknown keyword: :sise", error.message
    error = assert_raises(ArgumentError) { @index.suggest_phrase("body_lm", "noble prize", size: -1) }
    assert_equal "size must be an Integer from 0 to 4294967295, got -1", error.message
    error = assert_raises(TypeError) { @index.suggest_phrase("body_lm", "noble prize", token_limit: 2.5) }
    assert_equal "token_limit must be an Integer from 0 to 4294967295, got 2.5", error.message
    error = assert_raises(TypeError) { @index.suggest_phrase("body_lm", "noble prize", confidence: "0") }
    assert_equal 'confidence must be a Numeric, got "0"', error.message
    error = assert_raises(TypeError) { @index.suggest_phrase("body_lm", "noble prize", pre_tag: 1, post_tag: "") }
    assert_equal "pre_tag must be a String, got 1", error.message
  end

  # Issue #2019: readings needs a field that records readings, which
  # `body_lm` does not; false is the default.
  def test_readings_reach_the_engine
    error = assert_raises(ArgumentError) { @index.suggest_phrase("body_lm", "noble prize", readings: true) }
    assert_includes error.message, "records no readings"
    error = assert_raises(TypeError) { @index.suggest_phrase("body_lm", "noble prize", readings: 1) }
    assert_equal "readings must be true or false, got 1", error.message
    assert_equal @index.suggest_phrase("body_lm", "noble prize"),
                 @index.suggest_phrase("body_lm", "noble prize", readings: false)
  end

  def test_a_field_that_is_not_an_indexed_text_field_is_refused
    {
      "nope" => "unknown field 'nope'",
      "_id" => "holds the document ids",
      "count" => "is not a Text field"
    }.each do |field, message|
      error = assert_raises(ArgumentError) { @index.suggest_phrase(field, "noble prize") }
      assert_includes error.message, message, field
    end
  end
end
