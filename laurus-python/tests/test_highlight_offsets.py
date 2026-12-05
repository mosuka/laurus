"""Tests for ``Schema.add_text_field``'s ``highlight_offsets`` (Issue #1879).

The option stores a text field's tokens for highlighting (Issue #596). It
used to be fixed to ``False`` in the binding; the persisted ``schema.toml``
shows what reached the index.
"""

import laurus


def _schema_toml(path, **options):
    schema = laurus.Schema()
    schema.add_text_field("body", **options)
    laurus.Index(path=str(path), schema=schema)
    return (path / "schema.toml").read_text()


def test_highlight_offsets_reaches_the_index_schema(tmp_path):
    on = _schema_toml(tmp_path / "on", highlight_offsets=True)
    assert "highlight_offsets = true" in on

    off = _schema_toml(tmp_path / "off", highlight_offsets=False)
    assert "highlight_offsets = false" in off


def test_highlight_offsets_defaults_to_false(tmp_path):
    toml = _schema_toml(tmp_path)
    assert "highlight_offsets = false" in toml
    assert "highlight_offsets = true" not in toml
