# frozen_string_literal: true

require_relative "test_helper"
require "tmpdir"

# Tests for `Schema#add_text_field`'s `highlight_offsets:` (Issue #1879).
#
# The option stores a text field's tokens for highlighting (Issue #596). It
# used to be fixed to false in the binding; the persisted `schema.toml`
# shows what reached the index.
class TestHighlightOffsets < Minitest::Test
  def schema_toml(**options)
    Dir.mktmpdir do |dir|
      schema = Laurus::Schema.new
      schema.add_text_field("body", **options)
      Laurus::Index.new(path: dir, schema: schema)
      File.read(File.join(dir, "schema.toml"))
    end
  end

  def test_highlight_offsets_reaches_the_index_schema
    assert_includes schema_toml(highlight_offsets: true), "highlight_offsets = true"
    assert_includes schema_toml(highlight_offsets: false), "highlight_offsets = false"
  end

  def test_highlight_offsets_defaults_to_false
    toml = schema_toml
    assert_includes toml, "highlight_offsets = false"
    refute_includes toml, "highlight_offsets = true"
  end
end
