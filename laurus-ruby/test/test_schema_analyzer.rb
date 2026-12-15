# frozen_string_literal: true

require_relative "test_helper"
require "tmpdir"

# Tests for `Schema#add_analyzer` and TOML schema loading/saving (Issue #1062),
# adapted from `laurus-python`'s `test_schema_analyzer.py` (#1058).
#
# These deliberately avoid the Lindera tokenizer: this repository ships no
# Lindera dictionary. `whitespace`/`ngram`/`regex` tokenizers exercise the
# same code paths (`add_analyzer`'s Hash-to-core-enum conversion, and the
# TOML serialize/deserialize round trip) without that dependency.
#
# Each behavioural test proves the analyzer actually reached the query
# engine (a deterministic search-result difference), not just that
# `add_analyzer`/`from_toml` didn't raise.
class TestSchemaAnalyzer < Minitest::Test
  # ---------------------------------------------------------------------
  # add_analyzer: behavioural — the analyzer actually takes effect
  # ---------------------------------------------------------------------

  def test_ngram_tokenizer_enables_substring_match
    schema = Laurus::Schema.new
    schema.add_analyzer("ngram3", { type: "ngram", min_gram: 3, max_gram: 3 })
    schema.add_text_field("title", analyzer: "ngram3")
    schema.add_text_field("plain") # default "standard" analyzer: whole-word tokens

    idx = Laurus::Index.new(schema: schema)
    idx.put_document("doc1", { "title" => "hello", "plain" => "hello" })
    idx.commit

    # "ell" is a substring of "hello", only reachable via 3-grams (hel/ell/llo).
    assert_equal 1, idx.search("title:ell", limit: 5).results.length
    assert_equal 0, idx.search("plain:ell", limit: 5).results.length
  end

  def test_token_filters_apply_lowercase
    schema = Laurus::Schema.new
    schema.add_analyzer("ws", { type: "whitespace" })
    schema.add_analyzer("ws_lower", { type: "whitespace" }, token_filters: [{ type: "lowercase" }])
    schema.add_text_field("raw", analyzer: "ws")
    schema.add_text_field("lower", analyzer: "ws_lower")

    idx = Laurus::Index.new(schema: schema)
    idx.put_document("doc1", { "raw" => "HELLO World", "lower" => "HELLO World" })
    idx.commit

    assert_equal 0, idx.search("raw:hello", limit: 5).results.length
    assert_equal 1, idx.search("lower:hello", limit: 5).results.length
  end

  def test_char_filters_apply_pattern_replace
    schema = Laurus::Schema.new
    schema.add_analyzer("dash", { type: "whitespace" })
    schema.add_analyzer(
      "dash_split",
      { type: "whitespace" },
      char_filters: [{ type: "pattern_replace", pattern: "-", replacement: " " }],
    )
    schema.add_text_field("raw", analyzer: "dash")
    schema.add_text_field("split", analyzer: "dash_split")

    idx = Laurus::Index.new(schema: schema)
    idx.put_document("doc1", { "raw" => "state-of-the-art", "split" => "state-of-the-art" })
    idx.commit

    assert_equal 0, idx.search("raw:art", limit: 5).results.length
    assert_equal 1, idx.search("split:art", limit: 5).results.length
  end

  def test_add_analyzer_defaults_to_no_filters
    schema = Laurus::Schema.new
    schema.add_analyzer("ws", { type: "whitespace" })
    assert_equal ["ws"], schema.analyzer_names
  end

  # ---------------------------------------------------------------------
  # add_analyzer: error surface
  # ---------------------------------------------------------------------

  def test_unknown_tokenizer_type_rejected
    schema = Laurus::Schema.new
    err = assert_raises(ArgumentError) do
      schema.add_analyzer("bad", { type: "kuromoji" })
    end
    assert_match(/tokenizer/, err.message)
  end

  def test_missing_required_tokenizer_field_rejected
    schema = Laurus::Schema.new
    err = assert_raises(ArgumentError) do
      schema.add_analyzer("bad", { type: "ngram", min_gram: 2 }) # missing max_gram
    end
    assert_match(/tokenizer/, err.message)
  end

  def test_unknown_char_filter_type_rejected
    schema = Laurus::Schema.new
    err = assert_raises(ArgumentError) do
      schema.add_analyzer("bad", { type: "whitespace" }, char_filters: [{ type: "unknown_filter" }])
    end
    assert_match(/char_filters\[0\]/, err.message)
  end

  def test_negative_limit_rejected
    schema = Laurus::Schema.new
    err = assert_raises(ArgumentError) do
      schema.add_analyzer("bad", { type: "whitespace" }, token_filters: [{ type: "limit", limit: -1 }])
    end
    assert_match(/token_filters\[0\]/, err.message)
  end

  def test_bool_not_coerced_to_int
    schema = Laurus::Schema.new
    # gaps is bool in the core; must accept a Ruby true/false.
    schema.add_analyzer("r", { type: "regex", pattern: '\w+', gaps: true })
    assert_equal ["r"], schema.analyzer_names
  end

  def test_tokenizer_must_be_hash_not_string
    schema = Laurus::Schema.new
    err = assert_raises(ArgumentError) do
      schema.add_analyzer("bad", "whitespace")
    end
    assert_match(/tokenizer/, err.message)
  end

  def test_string_keyed_hash_also_accepted
    schema = Laurus::Schema.new
    schema.add_analyzer("ngram3", { "type" => "ngram", "min_gram" => 3, "max_gram" => 3 })
    assert_equal ["ngram3"], schema.analyzer_names
  end

  # ---------------------------------------------------------------------
  # Names reserved for built-in analyzers (Issue #1310)
  # ---------------------------------------------------------------------

  RESERVED_NAMES = %w[standard keyword english simple noop].freeze

  # The entry tokenizes on whitespace without lowercasing, so a lowercase
  # query matches "Hello" only when the built-in `standard` analyzer is used.
  RESERVED_SCHEMA_TOML = <<~TOML
    [analyzers.standard]
    tokenizer = { type = "whitespace" }

    [fields.body.Text]
    analyzer = "standard"
  TOML

  def test_add_analyzer_rejects_reserved_names
    RESERVED_NAMES.each do |name|
      schema = Laurus::Schema.new
      err = assert_raises(ArgumentError) do
        schema.add_analyzer(name, { type: "whitespace" })
      end
      assert_includes err.message, "Analyzer name '#{name}' is reserved for a built-in analyzer"
      assert_equal [], schema.analyzer_names
    end
  end

  def test_add_analyzer_accepts_japanese_name
    schema = Laurus::Schema.new
    schema.add_analyzer("japanese", { type: "whitespace" })
    assert_equal ["japanese"], schema.analyzer_names
  end

  def test_in_memory_index_rejects_reserved_analyzer_name
    schema = Laurus::Schema.from_toml(RESERVED_SCHEMA_TOML)
    err = assert_raises(ArgumentError) { Laurus::Index.new(schema: schema) }
    assert_match(/reserved for a built-in analyzer/, err.message)
  end

  def test_path_index_rejects_reserved_analyzer_name_and_writes_nothing
    Dir.mktmpdir do |dir|
      index_dir = File.join(dir, "idx")
      schema = Laurus::Schema.from_toml(RESERVED_SCHEMA_TOML)
      err = assert_raises(ArgumentError) { Laurus::Index.new(path: index_dir, schema: schema) }
      assert_match(/reserved for a built-in analyzer/, err.message)
      refute File.exist?(index_dir), "a rejected create must write nothing"
    end
  end

  def test_existing_index_with_reserved_analyzer_name_still_opens
    Dir.mktmpdir do |dir|
      File.write(File.join(dir, "schema.toml"), RESERVED_SCHEMA_TOML)
      idx = Laurus::Index.new(path: dir)
      idx.put_document("doc1", { "body" => "Hello World" })
      idx.commit
      assert_equal 1, idx.search("body:hello", limit: 5).results.length
    end
  end

  # ---------------------------------------------------------------------
  # Field names reserved for the engine (Issue #1329)
  # ---------------------------------------------------------------------

  RESERVED_FIELD_SCHEMA_TOML = <<~TOML
    default_fields = ["body"]

    [fields.body.Text]
    indexed = true
    stored = true

    [fields._secret.Text]
    indexed = true
    stored = true
  TOML

  # Every add_*_field method, mapped to the positional arguments it needs
  # after the field name (vector fields take a dimension).
  FIELD_ADDERS = {
    add_text_field: [],
    add_integer_field: [],
    add_float_field: [],
    add_boolean_field: [],
    add_datetime_field: [],
    add_geo_field: [],
    add_geo3d_field: [],
    add_bytes_field: [],
    add_hnsw_field: [4],
    add_flat_field: [4],
    add_ivf_field: [4],
    add_multi_vector_field: [4]
  }.freeze

  def test_add_field_methods_reject_reserved_name
    FIELD_ADDERS.each do |method, extra_args|
      schema = Laurus::Schema.new
      err = assert_raises(ArgumentError, "#{method} must reject '_secret'") do
        schema.public_send(method, "_secret", *extra_args)
      end
      assert_includes err.message, "Field name '_secret' is reserved"
      assert_equal [], schema.field_names, "#{method} must add nothing"
    end
  end

  def test_in_memory_index_rejects_reserved_field_name
    schema = Laurus::Schema.from_toml(RESERVED_FIELD_SCHEMA_TOML)
    err = assert_raises(ArgumentError) { Laurus::Index.new(schema: schema) }
    assert_match(/Field name '_secret' is reserved/, err.message)
  end

  def test_path_index_rejects_reserved_field_name_and_writes_nothing
    Dir.mktmpdir do |dir|
      index_dir = File.join(dir, "idx")
      schema = Laurus::Schema.from_toml(RESERVED_FIELD_SCHEMA_TOML)
      err = assert_raises(ArgumentError) { Laurus::Index.new(path: index_dir, schema: schema) }
      assert_match(/Field name '_secret' is reserved/, err.message)
      refute File.exist?(index_dir), "a rejected create must write nothing"
    end
  end

  def test_existing_index_with_reserved_field_name_still_opens
    Dir.mktmpdir do |dir|
      File.write(File.join(dir, "schema.toml"), RESERVED_FIELD_SCHEMA_TOML)
      idx = Laurus::Index.new(path: dir)
      idx.put_document("doc1", { "body" => "Hello World" })
      idx.commit
      assert_equal 1, idx.search("body:hello", limit: 5).results.length
    end
  end

  # ---------------------------------------------------------------------
  # Field names holding `:` (Issue #2007)
  # ---------------------------------------------------------------------

  COLON_FIELD_SCHEMA_TOML = <<~TOML
    [fields.a.Text]
    [fields."a:b".Text]
  TOML

  COLON_FIELD_ERROR =
    "Field name 'a:b' is invalid: ':' separates a field from its terms in the index"

  def test_add_field_methods_reject_a_name_holding_a_colon
    FIELD_ADDERS.each do |method, extra_args|
      schema = Laurus::Schema.new
      err = assert_raises(ArgumentError, "#{method} must reject 'a:b'") do
        schema.public_send(method, "a:b", *extra_args)
      end
      assert_includes err.message, COLON_FIELD_ERROR
      assert_equal [], schema.field_names, "#{method} must add nothing"
    end
  end

  def test_in_memory_index_rejects_a_field_name_holding_a_colon
    schema = Laurus::Schema.from_toml(COLON_FIELD_SCHEMA_TOML)
    err = assert_raises(ArgumentError) { Laurus::Index.new(schema: schema) }
    assert_includes err.message, COLON_FIELD_ERROR
    # Refused by the schema check, not by the engine's check on open.
    refute_includes err.message, "rebuild"
  end

  def test_path_index_rejects_a_field_name_holding_a_colon_and_writes_nothing
    Dir.mktmpdir do |dir|
      index_dir = File.join(dir, "idx")
      schema = Laurus::Schema.from_toml(COLON_FIELD_SCHEMA_TOML)
      err = assert_raises(ArgumentError) { Laurus::Index.new(path: index_dir, schema: schema) }
      assert_includes err.message, COLON_FIELD_ERROR
      refute_includes err.message, "rebuild"
      refute File.exist?(index_dir), "a rejected create must write nothing"
    end
  end

  def test_existing_index_with_a_field_name_holding_a_colon_fails_to_open
    Dir.mktmpdir do |dir|
      File.write(File.join(dir, "schema.toml"), COLON_FIELD_SCHEMA_TOML)
      err = assert_raises(ArgumentError) { Laurus::Index.new(path: dir) }
      assert_match(/'a:b'.*rebuild/, err.message)
    end
  end

  # ---------------------------------------------------------------------
  # from_toml / from_toml_file
  # ---------------------------------------------------------------------

  SCHEMA_TOML = <<~TOML
    default_fields = ["title"]

    [analyzers.ngram3]
    tokenizer = { type = "ngram", min_gram = 3, max_gram = 3 }

    [fields.title.Text]
    indexed = true
    stored = true
    term_vectors = false
    analyzer = "ngram3"
  TOML

  def test_from_toml_then_search
    schema = Laurus::Schema.from_toml(SCHEMA_TOML)
    assert_equal ["title"], schema.field_names
    assert_equal ["ngram3"], schema.analyzer_names

    idx = Laurus::Index.new(schema: schema)
    idx.put_document("doc1", { "title" => "hello" })
    idx.commit
    assert_equal 1, idx.search("title:ell", limit: 5).results.length
  end

  def test_from_toml_file_round_trip
    Dir.mktmpdir do |dir|
      path = File.join(dir, "schema.toml")
      File.write(path, SCHEMA_TOML)

      from_path = Laurus::Schema.from_toml_file(path)
      assert_equal ["title"], from_path.field_names
      assert_equal ["ngram3"], from_path.analyzer_names
    end
  end

  def test_from_toml_file_missing_raises_io_error
    Dir.mktmpdir do |dir|
      assert_raises(IOError) do
        Laurus::Schema.from_toml_file(File.join(dir, "does_not_exist.toml"))
      end
    end
  end

  def test_from_toml_parse_error_raises_argument_error
    err = assert_raises(ArgumentError) do
      Laurus::Schema.from_toml("not = [valid")
    end
    assert_match(/TOML/, err.message)
  end

  # ---------------------------------------------------------------------
  # to_toml / to_toml_file: round trip
  # ---------------------------------------------------------------------

  def test_to_toml_then_from_toml_round_trip
    schema = Laurus::Schema.new
    schema.add_analyzer(
      "ngram3",
      { type: "ngram", min_gram: 3, max_gram: 3 },
      char_filters: [{ type: "unicode_normalization", form: "nfkc" }],
      token_filters: [{ type: "lowercase" }],
    )
    schema.add_text_field("title", analyzer: "ngram3")
    schema.set_default_fields(["title"])

    toml_str = schema.to_toml
    restored = Laurus::Schema.from_toml(toml_str)

    assert_equal schema.field_names, restored.field_names
    assert_equal schema.analyzer_names, restored.analyzer_names

    idx = Laurus::Index.new(schema: restored)
    idx.put_document("doc1", { "title" => "hello" })
    idx.commit
    assert_equal 1, idx.search("title:ell", limit: 5).results.length
  end

  def test_to_toml_file_then_from_toml_file_round_trip
    Dir.mktmpdir do |dir|
      schema = Laurus::Schema.new
      schema.add_analyzer("ws", { type: "whitespace" })
      schema.add_text_field("title", analyzer: "ws")

      path = File.join(dir, "schema.toml")
      schema.to_toml_file(path)
      restored = Laurus::Schema.from_toml_file(path)

      assert_equal schema.field_names, restored.field_names
      assert_equal schema.analyzer_names, restored.analyzer_names
    end
  end

  # ---------------------------------------------------------------------
  # Unknown keys (Issue #1700): an error naming the key, not a setting that
  # silently keeps its default
  # ---------------------------------------------------------------------

  def test_add_analyzer_rejects_an_unknown_key
    cases = [
      [{ type: "regex", gap: true }, {}, /invalid tokenizer: unknown field `gap`/],
      [{ type: "whitespace", pattern: "x" }, {}, /invalid tokenizer: unknown field `pattern`/],
      [
        { type: "whitespace" },
        { char_filters: [{ type: "unicode_normalization", form: "nfkc", from: "x" }] },
        /invalid char_filters\[0\]: unknown field `from`/
      ],
      [
        { type: "whitespace" },
        { token_filters: [{ type: "lowercase", words: ["the"] }] },
        /invalid token_filters\[0\]: unknown field `words`/
      ]
    ]
    cases.each do |tokenizer, filters, message|
      err = assert_raises(ArgumentError, tokenizer.inspect) do
        Laurus::Schema.new.add_analyzer("a", tokenizer, **filters)
      end
      assert_match(message, err.message)
    end
  end

  def test_add_embedder_rejects_an_unknown_key
    [
      [{ type: "precomputed", model: "x" }, /unknown field `model`/],
      [{ type: "candle_bert", model: "m", modle: "x" }, /unknown field `modle`/]
    ].each do |config, message|
      err = assert_raises(ArgumentError, config.inspect) do
        Laurus::Schema.new.add_embedder("e", config)
      end
      assert_match(message, err.message)
    end
  end

  def test_from_toml_rejects_an_unknown_key
    err = assert_raises(ArgumentError) do
      Laurus::Schema.from_toml("[fields.body.Text]\nindexd = false\n")
    end
    assert_match(/unknown field `indexd`/, err.message)
  end

  # `add_hnsw_field` collects the keywords it does not name in a splat (for
  # `base_weight:`), so it rejects any other one itself, as Ruby does for
  # the other builders, whose rejection this also pins.
  def test_field_builders_reject_an_unknown_keyword
    schema = Laurus::Schema.new
    err = assert_raises(ArgumentError) { schema.add_hnsw_field("v", 4, dimesion: 8) }
    assert_equal "unknown keyword: :dimesion", err.message
    err = assert_raises(ArgumentError) do
      schema.add_hnsw_field("v", 4, base_weight: 2.0, mm: 1, ef: 2)
    end
    assert_equal "unknown keywords: :mm, :ef", err.message
    err = assert_raises(ArgumentError) { schema.add_text_field("body", stord: true) }
    assert_match(/unknown keyword: :stord/, err.message)
    assert_empty schema.field_names
  end
end
