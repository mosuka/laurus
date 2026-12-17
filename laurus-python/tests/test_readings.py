"""Tests for ``Schema.add_text_field``'s ``readings`` (Issue #2019).

The option records how a text field's terms are read, so that spell
correction can suggest the terms that read as a typed word does. It used to
be fixed to ``False`` in the binding; the persisted ``schema.toml`` shows
what reached the index.
"""

import laurus


def _schema_toml(path, **options):
    schema = laurus.Schema()
    schema.add_text_field("body", **options)
    laurus.Index(path=str(path), schema=schema)
    return (path / "schema.toml").read_text()


def test_readings_reaches_the_index_schema(tmp_path):
    on = _schema_toml(tmp_path / "on", readings=True)
    assert "readings = true" in on

    off = _schema_toml(tmp_path / "off", readings=False)
    assert "readings = false" in off


def test_readings_defaults_to_false(tmp_path):
    toml = _schema_toml(tmp_path)
    assert "readings = false" in toml
    assert "readings = true" not in toml
