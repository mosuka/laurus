/**
 * The search options refuse a key they do not take (Issue #1969): before,
 * a misspelled key such as `tagg` for `tag` was dropped without an error.
 * They take a declared key set to `null` as omitted, and refuse a value
 * that is not an object (Issue #1971): before, `tag: null` was refused as
 * a value of the wrong type, and a number passed as `SearchRequest`'s
 * options was taken as empty options.
 */

import { describe, it, expect, beforeAll } from "vitest";
import { readFileSync } from "node:fs";
import { Index, Schema, SearchRequest } from "../index.js";

// Each options object with every key it takes. Only the keys are checked
// when a SearchRequest is made, so `rescore` may set both `vectors` and
// `text` here, and `sortBy` and `distance` may name a field of another kind.
const HIGHLIGHT = {
  fields: ["body"],
  fragmentSize: 100,
  maxFragments: 2,
  tag: "em",
  cssClass: "hit",
  requireFieldMatch: true,
};
const RESCORE = { field: "tokens", vectors: [[1, 0]], text: "hello", windowSize: 10 };
const GROUP_BY = { field: "_id", groupSize: 2 };
// Issue #1960.
const SPELL_CORRECTION = {
  field: "body",
  suggestBelow: 10,
  replaceBelow: 0,
  numSug: 1,
  suggestMode: "always",
  maxEdits: 2,
  minPrefix: 1,
  maxInspections: 5,
  accuracy: 0.5,
  thresholdFrequency: 0,
  minQueryLength: 4,
  maxQueryLength: 10,
  maxQueryFrequency: 0.01,
  comparator: "score",
  maxCollations: 1,
  maxCollationTries: 1,
  // Issue #1994.
  stringDistance: "internal",
  // Issue #1998.
  breakWords: false,
  combineWords: false,
  // Issue #2004.
  languageModel: { field: "body" },
  // Issue #2019.
  readings: false,
};
// Issue #2143. A center has the keys of a 2D point or those of a 3D one, so
// that no object that is taken has every key.
const CENTER = { lat: 1, lon: 2, x: undefined, y: undefined, z: undefined };
const SORT_BY = { field: "location", order: "asc", center: CENTER };
const DISTANCE = { field: "location", center: CENTER };
const OPTIONS = {
  queryDsl: "body:hello",
  limit: 5,
  offset: 0,
  highlight: HIGHLIGHT,
  rescore: RESCORE,
  groupBy: GROUP_BY,
  trackTotalHits: true,
  spellCorrection: SPELL_CORRECTION,
  sortBy: SORT_BY,
  distance: DISTANCE,
};

// The fields of the TypeScript interface `name`, which napi-rs writes from
// the Rust struct, so that the objects above cannot fall behind it.
function declaredKeys(name, pattern = /^ {2}(\w+)\??:/gm) {
  const dts = readFileSync(new URL("../index.d.ts", import.meta.url), "utf8");
  const body = dts.match(new RegExp(`export interface ${name} \\{([\\s\\S]*?)\\n\\}`))[1];
  return [...body.matchAll(pattern)].map((m) => m[1]).sort();
}

// The fields the interface `name` marks optional (`key?:`).
function optionalKeys(name) {
  return declaredKeys(name, /^ {2}(\w+)\?:/gm);
}

// The TypeScript type of each optional field of the interface `name`.
function optionalTypes(name) {
  const dts = readFileSync(new URL("../index.d.ts", import.meta.url), "utf8");
  const body = dts.match(new RegExp(`export interface ${name} \\{([\\s\\S]*?)\\n\\}`))[1];
  return Object.fromEntries([...body.matchAll(/^ {2}(\w+)\?: (.+)$/gm)].map((m) => [m[1], m[2]]));
}

// What a call gave: its value, or the message it was refused with.
async function outcome(call) {
  return (async () => call())().then(
    (value) => ({ value }),
    (e) => ({ error: e.message }),
  );
}

const SORT_BY_KEYS = "`field`, `order`, `center`";
const CENTER_KEYS = "`lat`, `lon`, `x`, `y`, `z`";
const HIGHLIGHT_KEYS =
  "`fields`, `fragmentSize`, `maxFragments`, `tag`, `cssClass`, `requireFieldMatch`";

describe("search options", () => {
  let index;
  beforeAll(async () => {
    const schema = new Schema();
    schema.addTextField("body");
    schema.addGeoField("location");
    index = await Index.create(null, schema);
    await index.putDocument("a", { body: "hello world", location: { lat: 1, lon: 2 } });
    await index.commit();
  });

  const search = (sortBy, distance) =>
    index.search("body:hello", 10, 0, null, null, null, null, null, sortBy, distance);
  const searchBatch = (sortBy, distance) =>
    index.searchBatch([], 10, 0, null, null, null, null, sortBy, distance);

  it.each([
    ["JsHighlightOptions", HIGHLIGHT],
    ["JsRescoreOptions", RESCORE],
    ["JsGroupByOptions", GROUP_BY],
    ["SpellCorrectionOptions", SPELL_CORRECTION],
    ["JsSortByOptions", SORT_BY],
    ["JsDistanceFromOptions", DISTANCE],
    ["JsDistanceCenter", CENTER],
    ["JsSearchRequestOptions", OPTIONS],
  ])("covers every field of %s", (name, object) => {
    expect(Object.keys(object).sort()).toEqual(declaredKeys(name));
  });

  it("takes every key each options object declares", async () => {
    expect(() => new SearchRequest(OPTIONS)).not.toThrow();
    const { results } = await index.search(
      "body:hello", 10, 0, HIGHLIGHT, null, GROUP_BY, null, null, SORT_BY, DISTANCE,
    );
    expect(results[0].highlights.body[0]).toContain('<em class="hit">hello</em>');
    expect(results[0].distance).toBe(0);
  });

  it.each([
    [
      "Index.search's highlight",
      () => index.search("body:hello", 10, 0, { fields: ["body"], tagg: "b" }),
      `Index.search: unknown field \`tagg\` in highlight, expected one of ${HIGHLIGHT_KEYS}`,
    ],
    [
      "Index.search's rescore",
      () => index.search("body:hello", 10, 0, null, { field: "x", text: "t", windowsize: 3 }),
      "Index.search: unknown field `windowsize` in rescore, expected one of `field`, `vectors`, `text`, `windowSize`",
    ],
    [
      "Index.search's groupBy",
      () => index.search("body:hello", 10, 0, null, null, { field: "_id", groupsize: 2 }),
      "Index.search: unknown field `groupsize` in groupBy, expected `field` or `groupSize`",
    ],
    [
      "Index.searchTerm's highlight",
      () => index.searchTerm("body", "hello", 10, 0, { fields: ["body"], tagg: "b" }),
      `Index.searchTerm: unknown field \`tagg\` in highlight, expected one of ${HIGHLIGHT_KEYS}`,
    ],
    [
      "Index.searchBatch's highlight",
      () => index.searchBatch(["body:hello"], 10, 0, { fields: ["body"], tagg: "b" }),
      `Index.searchBatch: unknown field \`tagg\` in highlight, expected one of ${HIGHLIGHT_KEYS}`,
    ],
    [
      "Index.searchBatch's groupBy, with no queries",
      () => index.searchBatch([], 10, 0, null, { field: "_id", size: 2 }),
      "Index.searchBatch: unknown field `size` in groupBy, expected `field` or `groupSize`",
    ],
    [
      "Index.search's sortBy",
      () => search({ field: "_id", ordr: "desc" }),
      `Index.search: unknown field \`ordr\` in sortBy, expected one of ${SORT_BY_KEYS}`,
    ],
    [
      "Index.search's sortBy.center",
      () => search({ field: "location", center: { lat: 1, lng: 2 } }),
      `Index.search: unknown field \`lng\` in center, expected one of ${CENTER_KEYS}`,
    ],
    [
      "Index.search's distance",
      () => search(null, { ...DISTANCE, unit: "km" }),
      "Index.search: unknown field `unit` in distance, expected `field` or `center`",
    ],
    [
      "Index.search's distance.center",
      () => search(null, { field: "location", center: { lat: 1, lng: 2 } }),
      `Index.search: unknown field \`lng\` in center, expected one of ${CENTER_KEYS}`,
    ],
    [
      "Index.searchBatch's sortBy, with no queries",
      () => searchBatch({ field: "_id", ordr: "desc" }),
      `Index.searchBatch: unknown field \`ordr\` in sortBy, expected one of ${SORT_BY_KEYS}`,
    ],
    [
      "Index.searchBatch's distance, with no queries",
      () => searchBatch(null, { ...DISTANCE, unit: "km" }),
      "Index.searchBatch: unknown field `unit` in distance, expected `field` or `center`",
    ],
    [
      "SearchRequest's options",
      () => new SearchRequest({ limt: 3 }),
      "SearchRequest: unknown field `limt`, expected one of `queryDsl`, `limit`, `offset`, `highlight`, `rescore`, `groupBy`, `trackTotalHits`, `spellCorrection`, `sortBy`, `distance`",
    ],
    [
      "SearchRequest's highlight",
      () => new SearchRequest({ highlight: { fields: ["body"], tagg: "b" } }),
      `SearchRequest: unknown field \`tagg\` in highlight, expected one of ${HIGHLIGHT_KEYS}`,
    ],
    [
      "SearchRequest's rescore",
      () => new SearchRequest({ rescore: { field: "x", text: "t", window: 3 } }),
      "SearchRequest: unknown field `window` in rescore, expected one of `field`, `vectors`, `text`, `windowSize`",
    ],
    [
      "SearchRequest's groupBy",
      () => new SearchRequest({ groupBy: { field: "_id", size: 2 } }),
      "SearchRequest: unknown field `size` in groupBy, expected `field` or `groupSize`",
    ],
    [
      "SearchRequest's sortBy",
      () => new SearchRequest({ sortBy: { field: "_id", ordr: "desc" } }),
      `SearchRequest: unknown field \`ordr\` in sortBy, expected one of ${SORT_BY_KEYS}`,
    ],
    [
      "SearchRequest's distance",
      () => new SearchRequest({ distance: { ...DISTANCE, unit: "km" } }),
      "SearchRequest: unknown field `unit` in distance, expected `field` or `center`",
    ],
  ])("refuses an unknown key in %s", async (_label, call, message) => {
    // `async` turns the constructor's throw into a rejection.
    const error = await (async () => call())().then(
      () => null,
      (e) => e,
    );
    expect(error?.message).toBe(message);
    expect(error?.code).toBe("InvalidArg");
  });

  it.each([
    ["JsHighlightOptions", () => new SearchRequest({ highlight: { fields: [], zzz: 1 } })],
    ["JsRescoreOptions", () => new SearchRequest({ rescore: { field: "x", zzz: 1 } })],
    ["JsGroupByOptions", () => new SearchRequest({ groupBy: { field: "x", zzz: 1 } })],
    ["JsSortByOptions", () => new SearchRequest({ sortBy: { field: "x", zzz: 1 } })],
    ["JsDistanceFromOptions", () => new SearchRequest({ distance: { ...DISTANCE, zzz: 1 } })],
    ["JsDistanceCenter", () => new SearchRequest({ sortBy: { field: "x", center: { zzz: 1 } } })],
    ["JsSearchRequestOptions", () => new SearchRequest({ zzz: 1 })],
  ])("lists every field of %s, and only those, in the error", (name, call) => {
    expect(call).toThrow("unknown field `zzz`");
    let message = "";
    try {
      call();
    } catch (e) {
      message = e.message;
    }
    const expected = message.split(", expected ")[1];
    const listed = [...expected.matchAll(/`(\w+)`/g)].map((m) => m[1]).sort();
    expect(listed).toEqual(declaredKeys(name));
  });

  it("checks only the object's own keys", async () => {
    // A key on the prototype, as on a polluted `Object.prototype`, is not
    // the caller's, as JSON and the WASM binding read an object.
    const highlight = Object.assign(Object.create({ tagg: "b" }), { fields: ["body"] });
    const { results } = await index.search("body:hello", 10, 0, highlight);
    expect(results[0].highlights.body[0]).toContain("<mark>hello</mark>");
    expect(() => new SearchRequest(Object.create({ limt: 3 }))).not.toThrow();
  });

  it("leaves out an unknown key set to undefined or null", async () => {
    const highlight = { fields: ["body"], tagg: null, other: undefined };
    const { results } = await index.search("body:hello", 10, 0, highlight);
    expect(results[0].highlights.body[0]).toContain("<mark>hello</mark>");
    expect(
      () =>
        new SearchRequest({
          limt: null,
          highlight: { fields: ["body"], tagg: undefined },
          groupBy: { field: "_id", size: null },
          sortBy: { field: "location", ordr: null, center: { lat: 1, lon: 2, lng: null } },
          distance: { ...DISTANCE, unit: undefined },
        }),
    ).not.toThrow();
  });

  it("refuses an unknown key before checking the values", async () => {
    await expect(
      index.search("body:hello", 10, 0, { fields: ["body"], maxFragments: NaN, tagg: "b" }),
    ).rejects.toThrow("Index.search: unknown field `tagg` in highlight");
    await expect(
      index.search("body:hello", 10, 0, { fields: ["body"], maxFragments: NaN }),
    ).rejects.toThrow("Index.search: highlight.maxFragments must be an integer from 0 to 4294967295, got NaN");
  });

  // ── A declared key set to null, and values that are not objects (#1971) ──

  it("reads the optional keys from the interfaces", () => {
    expect(optionalKeys("JsHighlightOptions")).toEqual([
      "cssClass",
      "fragmentSize",
      "maxFragments",
      "requireFieldMatch",
      "tag",
    ]);
    expect(optionalKeys("JsRescoreOptions")).toEqual(["text", "vectors", "windowSize"]);
    expect(optionalKeys("JsGroupByOptions")).toEqual(["groupSize"]);
    expect(optionalKeys("JsSortByOptions")).toEqual(["center", "order"]);
    expect(optionalKeys("JsDistanceFromOptions")).toEqual([]);
    expect(optionalKeys("JsDistanceCenter")).toEqual(declaredKeys("JsDistanceCenter"));
    expect(optionalKeys("JsSearchRequestOptions")).toEqual(declaredKeys("JsSearchRequestOptions"));
  });

  // So that TypeScript lets a caller pass the `null` the binding takes.
  it.each([
    "JsHighlightOptions",
    "JsRescoreOptions",
    "JsGroupByOptions",
    "JsSortByOptions",
    "JsDistanceCenter",
    "JsSearchRequestOptions",
  ])("types each optional key of %s as nullable", (name) => {
    const types = optionalTypes(name);
    expect(Object.keys(types).sort()).toEqual(optionalKeys(name));
    for (const [key, type] of Object.entries(types)) {
      expect(`${key}: ${type}`).toMatch(/ \| null$/);
    }
  });

  // Each optional key set to `null` gives what leaving it out gives. A
  // `null` passed on to the field's type would be refused as a value of the
  // wrong type instead.
  it.each(optionalKeys("JsHighlightOptions").map((key) => [key]))(
    "takes highlight.%s set to null as omitted",
    async (key) => {
      const search = (highlight) => outcome(() => index.search("body:hello", 10, 0, highlight));
      const omitted = await search({ fields: ["body"] });
      expect(omitted.value.results).toHaveLength(1);
      expect(await search({ fields: ["body"], [key]: null })).toEqual(omitted);
    },
  );

  it.each(optionalKeys("JsRescoreOptions").map((key) => [key]))(
    "takes rescore.%s set to null as omitted",
    async (key) => {
      // The field is not a multi-vector field, so the engine refuses both;
      // without `vectors` or `text`, the binding refuses both first.
      const search = (rescore) => outcome(() => index.search("body:hello", 10, 0, null, rescore));
      for (const rescore of [{ field: "x" }, { field: "x", text: "hello" }]) {
        if (key in rescore) continue;
        const omitted = await search(rescore);
        expect(omitted.error).toBeDefined();
        expect(await search({ ...rescore, [key]: null })).toEqual(omitted);
      }
    },
  );

  it.each(optionalKeys("JsGroupByOptions").map((key) => [key]))(
    "takes groupBy.%s set to null as omitted",
    async (key) => {
      const search = (groupBy) => outcome(() => index.search("body:hello", 10, 0, null, null, groupBy));
      const omitted = await search({ field: "_id" });
      expect(omitted.value.results).toHaveLength(1);
      expect(await search({ field: "_id", [key]: null })).toEqual(omitted);
    },
  );

  it.each(optionalKeys("JsSortByOptions").map((key) => [key]))(
    "takes sortBy.%s set to null as omitted",
    async (key) => {
      const omitted = await outcome(() => search({ field: "_id" }));
      expect(omitted.value.results).toHaveLength(1);
      expect(await outcome(() => search({ field: "_id", [key]: null }))).toEqual(omitted);
    },
  );

  it.each(optionalKeys("JsDistanceCenter").map((key) => [key]))(
    "takes center.%s set to null as omitted",
    async (key) => {
      for (const center of [{ lat: 1, lon: 2 }, { x: 1, y: 2, z: 3 }]) {
        const measured = (point) => outcome(() => search(null, { field: "location", center: point }));
        const { [key]: _left_out, ...rest } = center;
        const omitted = await measured(rest);
        expect(await measured({ ...rest, [key]: null })).toEqual(omitted);
      }
    },
  );

  it.each(optionalKeys("JsSearchRequestOptions").map((key) => [key]))(
    "takes SearchRequest's %s set to null as omitted",
    async (key) => {
      const search = (options) =>
        outcome(() => {
          const request = new SearchRequest(options);
          request.setQueryDsl("body:hello");
          return index.searchWithRequest(request);
        });
      const omitted = await search({});
      expect(omitted.value.results).toHaveLength(1);
      expect(await search({ [key]: null })).toEqual(omitted);
    },
  );

  const NOT_OBJECTS = [
    [5, "a number"],
    [true, "a boolean"],
    ["body", "a string"],
    [["body"], "an array"],
    [() => ({ fields: ["body"] }), "a function"],
  ];
  const TAKERS = [
    ["Index.search: highlight", (v) => index.search("body:hello", 10, 0, v)],
    ["Index.search: rescore", (v) => index.search("body:hello", 10, 0, null, v)],
    ["Index.search: groupBy", (v) => index.search("body:hello", 10, 0, null, null, v)],
    ["Index.searchTerm: highlight", (v) => index.searchTerm("body", "hello", 10, 0, v)],
    ["Index.searchBatch: highlight", (v) => index.searchBatch(["body:hello"], 10, 0, v)],
    ["Index.searchBatch: groupBy", (v) => index.searchBatch(["body:hello"], 10, 0, null, v)],
    ["Index.search: sortBy", (v) => search(v)],
    ["Index.search: distance", (v) => search(null, v)],
    // The `center` of each is named alone.
    ["Index.search: center", (v) => search({ field: "location", center: v })],
    ["Index.searchBatch: center", (v) => searchBatch(null, { field: "location", center: v })],
    ["Index.searchBatch: sortBy", (v) => searchBatch(v)],
    ["Index.searchBatch: distance", (v) => searchBatch(null, v)],
    ["SearchRequest: options", (v) => new SearchRequest(v)],
    ["SearchRequest: highlight", (v) => new SearchRequest({ highlight: v })],
    ["SearchRequest: rescore", (v) => new SearchRequest({ rescore: v })],
    ["SearchRequest: groupBy", (v) => new SearchRequest({ groupBy: v })],
    ["SearchRequest: sortBy", (v) => new SearchRequest({ sortBy: v })],
    ["SearchRequest: distance", (v) => new SearchRequest({ distance: v })],
  ];

  it.each(
    TAKERS.flatMap(([taker, call]) =>
      NOT_OBJECTS.map(([value, kind]) => [`${taker}, ${kind}`, () => call(value), `${taker} must be an object, got ${kind}`]),
    ),
  )("refuses a value that is not an object: %s", async (_label, call, message) => {
    const error = await (async () => call())().then(
      () => null,
      (e) => e,
    );
    expect(error?.message).toBe(message);
    expect(error?.code).toBe("ObjectExpected");
  });

  it("reads a declared key of the object's own, each getter once", async () => {
    let reads = 0;
    const highlight = {
      fields: ["body"],
      get tag() {
        reads += 1;
        return "em";
      },
    };
    const { results } = await index.search("body:hello", 10, 0, highlight);
    expect(results[0].highlights.body[0]).toContain("<em>hello</em>");
    expect(reads).toBe(1);
  });

  it("does not read a declared key the object only inherits", async () => {
    // As JSON.stringify writes an object (Issue #2014): a getter of a
    // class is on its prototype, a class field is the object's own.
    let reads = 0;
    class Highlight {
      fields = ["body"];
      get tag() {
        reads += 1;
        return "em";
      }
    }
    const { results } = await index.search("body:hello", 10, 0, new Highlight());
    expect(results[0].highlights.body[0]).toContain("<mark>hello</mark>");
    expect(reads).toBe(0);
    // `fields`, which highlight requires, is left out.
    const inherited = await outcome(() =>
      index.search("body:hello", 10, 0, Object.create({ fields: ["body"] })),
    );
    expect(inherited).toHaveProperty("error");
    expect(() => new SearchRequest(Object.create({ limit: "x" }))).not.toThrow();
  });

  it("is not swayed by a key added to Object.prototype", async () => {
    // The copy the declared keys are read from inherits from
    // Object.prototype, so its keys are defined on it, not assigned, and
    // a key the caller leaves out is an own `undefined` on it.
    const search = (highlight) => index.search("body:hello", 10, 0, highlight);
    let bare;
    let shadowed;
    Object.prototype.tag = "b";
    try {
      bare = await search(Object.assign(Object.create(null), { fields: ["body"] }));
    } finally {
      delete Object.prototype.tag;
    }
    Object.defineProperty(Object.prototype, "tag", {
      configurable: true,
      get: () => "b",
      set: () => {},
    });
    try {
      shadowed = await search({ fields: ["body"], tag: "em" });
    } finally {
      delete Object.prototype.tag;
    }
    expect(bare.results[0].highlights.body[0]).toContain("<mark>hello</mark>");
    expect(shadowed.results[0].highlights.body[0]).toContain("<em>hello</em>");
  });
});
