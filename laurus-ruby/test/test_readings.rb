# frozen_string_literal: true

require_relative "test_helper"
require "tmpdir"

# Tests for `Schema#add_text_field`'s `readings:` (Issue #2019).
#
# The option records how a text field's terms are read, so that spell
# correction can suggest the terms that read as a typed word does. It used
# to be fixed to false in the binding; the persisted `schema.toml` shows
# what reached the index.
class TestReadings < Minitest::Test
  def schema_toml(**options)
    Dir.mktmpdir do |dir|
      schema = Laurus::Schema.new
      schema.add_text_field("body", **options)
      Laurus::Index.new(path: dir, schema: schema)
      File.read(File.join(dir, "schema.toml"))
    end
  end

  def test_readings_reaches_the_index_schema
    assert_includes schema_toml(readings: true), "readings = true"
    assert_includes schema_toml(readings: false), "readings = false"
  end

  def test_readings_defaults_to_false
    toml = schema_toml
    assert_includes toml, "readings = false"
    refute_includes toml, "readings = true"
  end
end
