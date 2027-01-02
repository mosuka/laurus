/**
 * Every object passed to the binding is read as JSON: its own enumerable
 * keys, at every depth (Issue #2014). Before, the objects read as
 * `serde_json::Value` (the options of `suggest` and `suggestPhrase`, a
 * search's `spellCorrection`, `addAnalyzer`'s components, `addEmbedder`'s
 * config and documents) were read with the keys of their prototype too:
 * an unknown key the object only inherited was refused, a key added to
 * `Object.prototype` broke every call, and a document kept a key it only
 * inherited as a field.
 */

import { describe, it, expect, beforeAll } from "vitest";
import { Index, Schema, SearchRequest } from "../index.js";

// What a call gave: its value, or the message it was refused with.
async function outcome(call) {
  return (async () => call())().then(
    (value) => ({ value }),
    (e) => ({ error: e.message }),
  );
}

// `own`, with `inherited` as its prototype.
function inheriting(inherited, own) {
  return Object.assign(Object.create(inherited), own);
}

// A key holding a lone UTF-16 surrogate, and its name as Rust reads it,
// with U+FFFD in place of the surrogate.
const LONE = "a" + String.fromCharCode(0xd800);
const LONE_NAME = "a" + String.fromCharCode(0xfffd);

// `own`, with `extra` set on it as an own key that is not enumerable.
function withHiddenExtra(own) {
  return Object.defineProperty({ ...own }, "extra", { value: 1, enumerable: false });
}

// Run `call` with `extra` added to `Object.prototype` as an enumerable key.
async function withPollutedPrototype(call) {
  Object.prototype.extra = 1;
  try {
    return await outcome(call);
  } finally {
    delete Object.prototype.extra;
  }
}

describe("objects read as JSON", () => {
  let index;
  beforeAll(async () => {
    const schema = new Schema();
    schema.addAnalyzer("shingles", { type: "regex" }, undefined, [
      { type: "lowercase" },
      { type: "shingle", max_shingle_size: 3 },
    ]);
    schema.addTextField("body");
    schema.addTextField("body_lm", true, true, true, true, "shingles");
    schema.addGeoField("location");
    index = await Index.create(null, schema);
    for (const [i, body] of ["search engine", "search index", "nobel prize"].entries()) {
      await index.putDocument(`doc${i}`, { body, body_lm: body });
    }
    await index.commit();
  });

  const search = (spellCorrection) =>
    index.search("body:serch", 10, 0, undefined, undefined, undefined, undefined, spellCorrection);

  const sorted = (sortBy, distance) =>
    index.search("body:search", 10, 0, null, null, null, null, null, sortBy, distance);

  // Each object: how it is passed, an object it takes (own keys only), and
  // a declared key that is refused for its type if it is read, which the
  // object only inherits (`null` where none fits).
  const CASES = [
    ["suggest's options", (o) => index.suggest("body", "serch", o), { numSug: 1 }, { maxEdits: "x" }],
    [
      "suggestPhrase's options",
      (o) => index.suggestPhrase("body_lm", "serch engine", o),
      { size: 1 },
      { gramSize: "x" },
    ],
    [
      "suggestPhrase's smoothing",
      (o) => index.suggestPhrase("body_lm", "serch engine", { smoothing: o }),
      { stupidBackoff: {} },
      { laplace: "x" },
    ],
    [
      "suggestPhrase's smoothing.laplace",
      (o) => index.suggestPhrase("body_lm", "serch engine", { smoothing: { laplace: o } }),
      {},
      { alpha: "x" },
    ],
    ["Index.search's spellCorrection", search, { field: "body" }, { numSug: "x" }],
    [
      "spellCorrection.languageModel",
      (o) => search({ languageModel: o }),
      { field: "body_lm" },
      { gramSize: "x" },
    ],
    [
      "spellCorrection.languageModel.smoothing",
      (o) => search({ languageModel: { field: "body_lm", smoothing: o } }),
      { stupidBackoff: {} },
      { laplace: "x" },
    ],
    [
      "Index.searchBatch's spellCorrection",
      (o) => index.searchBatch(["body:serch"], 10, 0, undefined, undefined, undefined, o),
      { field: "body" },
      { numSug: "x" },
    ],
    [
      "SearchRequest's spellCorrection",
      (o) => new SearchRequest({ queryDsl: "body:serch", spellCorrection: o }),
      { field: "body" },
      { numSug: "x" },
    ],
    // Issue #2143. Each center takes a 2D point's keys, its own.
    [
      "Index.search's sortBy",
      (o) => sorted(o),
      { field: "_id" },
      { order: 1 },
    ],
    [
      "sortBy.center",
      (o) => sorted({ field: "location", center: o }),
      { lat: 1, lon: 2 },
      { x: "x" },
    ],
    [
      "Index.search's distance",
      (o) => sorted(null, o),
      { field: "location", center: { lat: 1, lon: 2 } },
      null,
    ],
    [
      "distance.center",
      (o) => sorted(null, { field: "location", center: o }),
      { lat: 1, lon: 2 },
      { x: "x" },
    ],
    ["addAnalyzer's tokenizer", (o) => new Schema().addAnalyzer("a", o), { type: "regex" }, { gaps: "x" }],
    [
      "addAnalyzer's char filter",
      (o) => new Schema().addAnalyzer("a", { type: "regex" }, [o]),
      { type: "japanese_iteration_mark" },
      { kanji: "x" },
    ],
    [
      "addAnalyzer's token filter",
      (o) => new Schema().addAnalyzer("a", { type: "regex" }, undefined, [o]),
      { type: "stop" },
      { words: "x" },
    ],
    ["addEmbedder's config", (o) => new Schema().addEmbedder("e", o), { type: "precomputed" }, null],
  ];

  it.each(CASES)("%s takes the object with only its own keys", async (_label, call, own) => {
    expect(await outcome(() => call({ ...own }))).not.toHaveProperty("error");
  });

  it.each(CASES)("%s takes an unknown key it only inherits", async (_label, call, own) => {
    expect(await outcome(() => call(inheriting({ extra: 1 }, own)))).not.toHaveProperty("error");
  });

  it.each(CASES)("%s still refuses an unknown key of its own", async (_label, call, own) => {
    const { error } = await outcome(() => call({ ...own, extra: 1 }));
    expect(error).toMatch(/unknown field `extra`/);
  });

  it.each(CASES)("%s takes the object with a key added to Object.prototype", async (_label, call, own) => {
    expect(await withPollutedPrototype(() => call({ ...own }))).not.toHaveProperty("error");
  });

  it.each(CASES.filter(([, , , declared]) => declared !== null))(
    "%s does not read a declared key it only inherits",
    async (_label, call, own, declared) => {
      // Set on the object itself, the key is refused: for its type, or as a
      // second smoothing.
      expect(await outcome(() => call({ ...own, ...declared }))).toHaveProperty("error");
      expect(await outcome(() => call(inheriting(declared, own)))).not.toHaveProperty("error");
    },
  );

  it.each(CASES)("%s takes an own key that is not enumerable", async (_label, call, own) => {
    // JSON.stringify does not write it either.
    expect(await outcome(() => call(withHiddenExtra(own)))).not.toHaveProperty("error");
  });

  it.each([
    ["suggest's options (Json)", () => index.suggest("body", "serch", { numSug: 1, [LONE]: 1 })],
    ["highlight (Checked)", () => index.search("body:search", 10, 0, { fields: ["body"], [LONE]: 1 })],
  ])("%s refuses an unknown key holding a lone UTF-16 surrogate", async (_label, call) => {
    // The key's value is read with the key itself, not with its name.
    expect((await outcome(call)).error).toContain(`unknown field \`${LONE_NAME}\``);
  });

  it("takes an object without a prototype", async () => {
    const options = Object.assign(Object.create(null), { numSug: 1 });
    expect(await outcome(() => index.suggest("body", "serch", options))).not.toHaveProperty("error");
  });
});

describe("documents read as JSON", () => {
  let index;
  beforeAll(async () => {
    const schema = new Schema();
    schema.addTextField("body");
    schema.addTextField("extra");
    index = await Index.create(null, schema);
  });

  // The keys of the document stored under `id`.
  async function storedKeys(id) {
    await index.commit();
    const docs = await index.getDocuments(id);
    expect(docs).toHaveLength(1);
    return Object.keys(docs[0]).sort();
  }

  const PUTS = [
    ["putDocument", (id, doc) => index.putDocument(id, doc)],
    ["addDocument", (id, doc) => index.addDocument(id, doc)],
    ["putDocuments", (id, doc) => index.putDocuments([[id, doc]])],
    ["addDocuments", (id, doc) => index.addDocuments([[id, doc]])],
  ];

  it.each(PUTS)("%s does not store a key the document only inherits", async (name, put) => {
    const id = `${name}-inherited`;
    await put(id, inheriting({ extra: "inherited" }, { body: "hello" }));
    expect(await storedKeys(id)).toEqual(["_id", "body"]);
  });

  it.each(PUTS)("%s does not store a key added to Object.prototype", async (name, put) => {
    const id = `${name}-polluted`;
    expect(await withPollutedPrototype(() => put(id, { body: "hello" }))).not.toHaveProperty("error");
    expect(await storedKeys(id)).toEqual(["_id", "body"]);
  });

  it("still stores a key of the document's own", async () => {
    await index.putDocument("own", { body: "hello", extra: "own" });
    expect(await storedKeys("own")).toEqual(["_id", "body", "extra"]);
  });

  it("does not store an own key that is not enumerable", async () => {
    await index.putDocument("hidden", withHiddenExtra({ body: "hello" }));
    expect(await storedKeys("hidden")).toEqual(["_id", "body"]);
  });

  it("stores a key holding a lone UTF-16 surrogate", async () => {
    // Its value is read with the key itself, as napi-rs reads it.
    await index.putDocument("lone", { body: "hello", [LONE]: "x" });
    expect(await storedKeys("lone")).toEqual(["_id", LONE_NAME, "body"]);
  });
});
