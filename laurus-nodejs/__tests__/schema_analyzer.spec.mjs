/**
 * Tests for `Schema#addAnalyzer` and TOML schema loading/saving (Issue #1062),
 * adapted from `laurus-python`'s `test_schema_analyzer.py` (#1058).
 *
 * These deliberately avoid the Lindera tokenizer: this repository ships no
 * Lindera dictionary. `whitespace`/`ngram`/`regex` tokenizers exercise the
 * same code paths (`addAnalyzer`'s object-to-core-enum conversion, and the
 * TOML serialize/deserialize round trip) without that dependency.
 *
 * Each behavioural test proves the analyzer actually reached the query
 * engine (a deterministic search-result difference), not just that
 * `addAnalyzer`/`fromToml` didn't throw.
 */

import { describe, it, expect } from "vitest";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { Index, Schema } from "../index.js";

// ---------------------------------------------------------------------------
// addAnalyzer: behavioural — the analyzer actually takes effect
// ---------------------------------------------------------------------------

describe("Schema#addAnalyzer behaviour", () => {
  it("ngram tokenizer enables substring match", async () => {
    const schema = new Schema();
    schema.addAnalyzer("ngram3", { type: "ngram", min_gram: 3, max_gram: 3 });
    schema.addTextField("title", true, true, true, true, "ngram3");
    schema.addTextField("plain"); // default "standard" analyzer: whole-word tokens

    const index = await Index.create(null, schema);
    await index.putDocument("doc1", { title: "hello", plain: "hello" });
    await index.commit();

    // "ell" is a substring of "hello", only reachable via 3-grams (hel/ell/llo).
    expect((await index.search("title:ell", 5)).results.length).toBe(1);
    expect((await index.search("plain:ell", 5)).results.length).toBe(0);
  });

  it("token filters apply lowercase", async () => {
    const schema = new Schema();
    schema.addAnalyzer("ws", { type: "whitespace" });
    schema.addAnalyzer("wsLower", { type: "whitespace" }, undefined, [{ type: "lowercase" }]);
    schema.addTextField("raw", true, true, true, true, "ws");
    schema.addTextField("lower", true, true, true, true, "wsLower");

    const index = await Index.create(null, schema);
    await index.putDocument("doc1", { raw: "HELLO World", lower: "HELLO World" });
    await index.commit();

    expect((await index.search("raw:hello", 5)).results.length).toBe(0);
    expect((await index.search("lower:hello", 5)).results.length).toBe(1);
  });

  it("char filters apply pattern replace", async () => {
    const schema = new Schema();
    schema.addAnalyzer("dash", { type: "whitespace" });
    schema.addAnalyzer(
      "dashSplit",
      { type: "whitespace" },
      [{ type: "pattern_replace", pattern: "-", replacement: " " }],
    );
    schema.addTextField("raw", true, true, true, true, "dash");
    schema.addTextField("split", true, true, true, true, "dashSplit");

    const index = await Index.create(null, schema);
    await index.putDocument("doc1", { raw: "state-of-the-art", split: "state-of-the-art" });
    await index.commit();

    expect((await index.search("raw:art", 5)).results.length).toBe(0);
    expect((await index.search("split:art", 5)).results.length).toBe(1);
  });

  it("defaults to no filters", () => {
    const schema = new Schema();
    schema.addAnalyzer("ws", { type: "whitespace" });
    expect(schema.analyzerNames()).toEqual(["ws"]);
  });
});

// ---------------------------------------------------------------------------
// addAnalyzer: error surface
// ---------------------------------------------------------------------------

describe("Schema#addAnalyzer errors", () => {
  it("rejects unknown tokenizer type", () => {
    const schema = new Schema();
    expect(() => schema.addAnalyzer("bad", { type: "kuromoji" })).toThrow(/tokenizer/);
  });

  it("rejects a tokenizer missing a required field", () => {
    const schema = new Schema();
    expect(() =>
      schema.addAnalyzer("bad", { type: "ngram", min_gram: 2 }), // missing max_gram
    ).toThrow(/tokenizer/);
  });

  it("rejects an unknown char filter type with an indexed message", () => {
    const schema = new Schema();
    expect(() =>
      schema.addAnalyzer("bad", { type: "whitespace" }, [{ type: "unknown_filter" }]),
    ).toThrow(/charFilters\[0\]/);
  });

  it("rejects an invalid token filter with an indexed message", () => {
    const schema = new Schema();
    expect(() =>
      schema.addAnalyzer("bad", { type: "whitespace" }, undefined, [
        { type: "limit", limit: -1 },
      ]),
    ).toThrow(/tokenFilters\[0\]/);
  });

  it("accepts a boolean gaps value on the regex tokenizer", () => {
    const schema = new Schema();
    schema.addAnalyzer("r", { type: "regex", pattern: "\\w+", gaps: true });
    expect(schema.analyzerNames()).toEqual(["r"]);
  });
});

// ---------------------------------------------------------------------------
// Names reserved for built-in analyzers (Issue #1310)
// ---------------------------------------------------------------------------

// The entry tokenizes on whitespace without lowercasing, so a lowercase query
// matches "Hello" only when the built-in `standard` analyzer is used.
const RESERVED_SCHEMA_TOML = `
[analyzers.standard]
tokenizer = { type = "whitespace" }

[fields.body.Text]
analyzer = "standard"
`;

describe("names reserved for built-in analyzers", () => {
  it.each(["standard", "keyword", "english", "simple", "noop"])(
    "addAnalyzer rejects %s",
    (name) => {
      const schema = new Schema();
      expect(() => schema.addAnalyzer(name, { type: "whitespace" })).toThrow(
        `Analyzer name '${name}' is reserved for a built-in analyzer`,
      );
      expect(schema.analyzerNames()).toEqual([]);
    },
  );

  it("addAnalyzer accepts japanese", () => {
    const schema = new Schema();
    schema.addAnalyzer("japanese", { type: "whitespace" });
    expect(schema.analyzerNames()).toEqual(["japanese"]);
  });

  it("rejects an in-memory index", async () => {
    const schema = Schema.fromToml(RESERVED_SCHEMA_TOML);
    await expect(Index.create(null, schema)).rejects.toThrow(
      /reserved for a built-in analyzer/,
    );
  });

  it("rejects a file-backed index and writes nothing", async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "laurus-reserved-"));
    try {
      const indexDir = path.join(dir, "idx");
      const schema = Schema.fromToml(RESERVED_SCHEMA_TOML);
      await expect(Index.create(indexDir, schema)).rejects.toThrow(
        /reserved for a built-in analyzer/,
      );
      expect(fs.existsSync(indexDir)).toBe(false);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it("still opens an existing index that holds such an entry", async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "laurus-reserved-"));
    try {
      fs.writeFileSync(path.join(dir, "schema.toml"), RESERVED_SCHEMA_TOML);
      const index = await Index.create(dir);
      await index.putDocument("doc1", { body: "Hello World" });
      await index.commit();
      expect((await index.search("body:hello", 5)).results.length).toBe(1);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });
});

// ---------------------------------------------------------------------------
// Field names reserved for the engine (Issue #1329)
// ---------------------------------------------------------------------------

const RESERVED_FIELD_SCHEMA_TOML = `
default_fields = ["body"]

[fields.body.Text]
indexed = true
stored = true

[fields._secret.Text]
indexed = true
stored = true
`;

describe("field names reserved for the engine", () => {
  it.each([
    ["addTextField", (s, n) => s.addTextField(n)],
    ["addIntegerField", (s, n) => s.addIntegerField(n)],
    ["addFloatField", (s, n) => s.addFloatField(n)],
    ["addBooleanField", (s, n) => s.addBooleanField(n)],
    ["addDatetimeField", (s, n) => s.addDatetimeField(n)],
    ["addGeoField", (s, n) => s.addGeoField(n)],
    ["addGeo3dField", (s, n) => s.addGeo3dField(n)],
    ["addBytesField", (s, n) => s.addBytesField(n)],
    ["addHnswField", (s, n) => s.addHnswField(n, 4)],
    ["addFlatField", (s, n) => s.addFlatField(n, 4)],
    ["addIvfField", (s, n) => s.addIvfField(n, 4)],
    ["addMultiVectorField", (s, n) => s.addMultiVectorField(n, 4)],
  ])("%s rejects a reserved name and adds nothing", (_method, addField) => {
    const schema = new Schema();
    expect(() => addField(schema, "_secret")).toThrow(
      expect.objectContaining({
        code: "InvalidArg",
        message: expect.stringContaining("Field name '_secret' is reserved"),
      }),
    );
    expect(schema.fieldNames()).toEqual([]);
  });

  it("rejects an in-memory index", async () => {
    const schema = Schema.fromToml(RESERVED_FIELD_SCHEMA_TOML);
    await expect(Index.create(null, schema)).rejects.toThrow(
      /Field name '_secret' is reserved/,
    );
  });

  it("rejects a file-backed index and writes nothing", async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "laurus-reserved-field-"));
    try {
      const indexDir = path.join(dir, "idx");
      const schema = Schema.fromToml(RESERVED_FIELD_SCHEMA_TOML);
      await expect(Index.create(indexDir, schema)).rejects.toThrow(
        /Field name '_secret' is reserved/,
      );
      expect(fs.existsSync(indexDir)).toBe(false);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it("still opens an existing index that holds such a field", async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "laurus-reserved-field-"));
    try {
      fs.writeFileSync(path.join(dir, "schema.toml"), RESERVED_FIELD_SCHEMA_TOML);
      const index = await Index.create(dir);
      await index.putDocument("doc1", { body: "Hello World" });
      await index.commit();
      expect((await index.search("body:hello", 5)).results.length).toBe(1);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });
});

// Issue #2007: `:` separates a field from its terms in the index.
const COLON_FIELD_SCHEMA_TOML = `
[fields.a.Text]
[fields."a:b".Text]
`;

const COLON_FIELD_ERROR =
  "Field name 'a:b' is invalid: ':' separates a field from its terms in the index";

describe("field names holding a colon", () => {
  it.each([
    ["addTextField", (s, n) => s.addTextField(n)],
    ["addIntegerField", (s, n) => s.addIntegerField(n)],
    ["addFloatField", (s, n) => s.addFloatField(n)],
    ["addBooleanField", (s, n) => s.addBooleanField(n)],
    ["addDatetimeField", (s, n) => s.addDatetimeField(n)],
    ["addGeoField", (s, n) => s.addGeoField(n)],
    ["addGeo3dField", (s, n) => s.addGeo3dField(n)],
    ["addBytesField", (s, n) => s.addBytesField(n)],
    ["addHnswField", (s, n) => s.addHnswField(n, 4)],
    ["addFlatField", (s, n) => s.addFlatField(n, 4)],
    ["addIvfField", (s, n) => s.addIvfField(n, 4)],
    ["addMultiVectorField", (s, n) => s.addMultiVectorField(n, 4)],
  ])("%s rejects a name holding a colon and adds nothing", (_method, addField) => {
    const schema = new Schema();
    expect(() => addField(schema, "a:b")).toThrow(
      expect.objectContaining({
        code: "InvalidArg",
        message: expect.stringContaining(COLON_FIELD_ERROR),
      }),
    );
    expect(schema.fieldNames()).toEqual([]);
  });

  it("rejects an in-memory index", async () => {
    const schema = Schema.fromToml(COLON_FIELD_SCHEMA_TOML);
    const err = await Index.create(null, schema).then(
      () => null,
      (e) => e,
    );
    expect(err?.message).toContain(COLON_FIELD_ERROR);
    // Refused by the schema check, not by the engine's check on open.
    expect(err.message).not.toContain("rebuild");
  });

  it("rejects a file-backed index and writes nothing", async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "laurus-colon-field-"));
    try {
      const indexDir = path.join(dir, "idx");
      const schema = Schema.fromToml(COLON_FIELD_SCHEMA_TOML);
      const err = await Index.create(indexDir, schema).then(
        () => null,
        (e) => e,
      );
      expect(err?.message).toContain(COLON_FIELD_ERROR);
      expect(err.message).not.toContain("rebuild");
      expect(fs.existsSync(indexDir)).toBe(false);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it("fails to open an existing index that holds such a field", async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "laurus-colon-field-"));
    try {
      fs.writeFileSync(path.join(dir, "schema.toml"), COLON_FIELD_SCHEMA_TOML);
      await expect(Index.create(dir)).rejects.toThrow(/'a:b'.*rebuild/);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });
});

// ---------------------------------------------------------------------------
// fromToml / fromTomlFile
// ---------------------------------------------------------------------------

const SCHEMA_TOML = `
default_fields = ["title"]

[analyzers.ngram3]
tokenizer = { type = "ngram", min_gram = 3, max_gram = 3 }

[fields.title.Text]
indexed = true
stored = true
term_vectors = false
analyzer = "ngram3"
`;

describe("Schema.fromToml / fromTomlFile", () => {
  it("loads a schema from TOML and searches with it", async () => {
    const schema = Schema.fromToml(SCHEMA_TOML);
    expect(schema.fieldNames()).toEqual(["title"]);
    expect(schema.analyzerNames()).toEqual(["ngram3"]);

    const index = await Index.create(null, schema);
    await index.putDocument("doc1", { title: "hello" });
    await index.commit();
    expect((await index.search("title:ell", 5)).results.length).toBe(1);
  });

  it("loads a schema from a TOML file", () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "laurus-schema-"));
    try {
      const file = path.join(dir, "schema.toml");
      fs.writeFileSync(file, SCHEMA_TOML);

      const schema = Schema.fromTomlFile(file);
      expect(schema.fieldNames()).toEqual(["title"]);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it("throws when the TOML file does not exist", () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "laurus-schema-"));
    try {
      expect(() => Schema.fromTomlFile(path.join(dir, "does_not_exist.toml"))).toThrow();
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it("throws with a helpful message on malformed TOML", () => {
    expect(() => Schema.fromToml("not = [valid")).toThrow(/TOML/);
  });
});

// ---------------------------------------------------------------------------
// toToml / toTomlFile: round trip
// ---------------------------------------------------------------------------

describe("Schema#toToml / toTomlFile round trip", () => {
  it("round-trips through a TOML string", async () => {
    const schema = new Schema();
    schema.addAnalyzer(
      "ngram3",
      { type: "ngram", min_gram: 3, max_gram: 3 },
      [{ type: "unicode_normalization", form: "nfkc" }],
      [{ type: "lowercase" }],
    );
    schema.addTextField("title", true, true, true, true, "ngram3");
    schema.setDefaultFields(["title"]);

    const tomlStr = schema.toToml();
    const restored = Schema.fromToml(tomlStr);

    expect(restored.fieldNames()).toEqual(schema.fieldNames());
    expect(restored.analyzerNames()).toEqual(schema.analyzerNames());

    const index = await Index.create(null, restored);
    await index.putDocument("doc1", { title: "hello" });
    await index.commit();
    expect((await index.search("title:ell", 5)).results.length).toBe(1);
  });

  it("round-trips through a TOML file", () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "laurus-schema-"));
    try {
      const schema = new Schema();
      schema.addAnalyzer("ws", { type: "whitespace" });
      schema.addTextField("title", true, true, true, true, "ws");

      const file = path.join(dir, "schema.toml");
      schema.toTomlFile(file);
      const restored = Schema.fromTomlFile(file);

      expect(restored.fieldNames()).toEqual(schema.fieldNames());
      expect(restored.analyzerNames()).toEqual(schema.analyzerNames());
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });
});

// ---------------------------------------------------------------------------
// Unknown keys (Issue #1700): an error naming the key, not a setting that
// silently keeps its default
// ---------------------------------------------------------------------------

describe("unknown keys", () => {
  it.each([
    [
      "a misspelled regex gaps",
      { type: "regex", gap: true },
      undefined,
      undefined,
      /invalid tokenizer: unknown field `gap`/,
    ],
    [
      "a key on a tokenizer that takes none",
      { type: "whitespace", pattern: "x" },
      undefined,
      undefined,
      /invalid tokenizer: unknown field `pattern`/,
    ],
    [
      "a key a char filter does not take",
      { type: "whitespace" },
      [{ type: "unicode_normalization", form: "nfkc", from: "x" }],
      undefined,
      /invalid charFilters\[0\]: unknown field `from`/,
    ],
    [
      "a key on a filter that takes none",
      { type: "whitespace" },
      undefined,
      [{ type: "lowercase", words: ["the"] }],
      /invalid tokenFilters\[0\]: unknown field `words`/,
    ],
  ])("addAnalyzer rejects %s", (_label, tokenizer, charFilters, tokenFilters, message) => {
    const schema = new Schema();
    expect(() => schema.addAnalyzer("a", tokenizer, charFilters, tokenFilters)).toThrow(message);
  });

  it.each([
    [{ type: "precomputed", model: "x" }, /unknown field `model`/],
    [{ type: "candle_bert", model: "m", modle: "x" }, /unknown field `modle`/],
  ])("addEmbedder rejects %j", (config, message) => {
    expect(() => new Schema().addEmbedder("e", config)).toThrow(message);
  });

  it("fromToml rejects an unknown key", () => {
    expect(() => Schema.fromToml("[fields.body.Text]\nindexd = false\n")).toThrow(
      /unknown field `indexd`/,
    );
  });

  it("does not open an index whose schema.toml has an unknown key", async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "laurus-unknown-key-"));
    try {
      const schemaPath = path.join(dir, "schema.toml");
      fs.writeFileSync(schemaPath, "[fields.body.Text]\nindexd = false\n");
      const error = await Index.create(dir).then(
        () => null,
        (e) => e,
      );
      expect(error).not.toBeNull();
      expect(error.message).toContain(`${schemaPath}: invalid schema TOML:`);
      expect(error.message).toContain("unknown field `indexd`");
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });
});
