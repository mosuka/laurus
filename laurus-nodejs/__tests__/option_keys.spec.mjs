/**
 * The search options refuse a key they do not take (Issue #1969): before,
 * a misspelled key such as `tagg` for `tag` was dropped without an error.
 */

import { describe, it, expect, beforeAll } from "vitest";
import { readFileSync } from "node:fs";
import { Index, Schema, SearchRequest } from "../index.js";

// Each options object with every key it takes. Only the keys are checked
// when a SearchRequest is made, so `rescore` may set both `vectors` and
// `text` here.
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
const OPTIONS = {
  queryDsl: "body:hello",
  limit: 5,
  offset: 0,
  highlight: HIGHLIGHT,
  rescore: RESCORE,
  groupBy: GROUP_BY,
  trackTotalHits: true,
};

// The fields of the TypeScript interface `name`, which napi-rs writes from
// the Rust struct, so that the objects above cannot fall behind it.
function declaredKeys(name) {
  const dts = readFileSync(new URL("../index.d.ts", import.meta.url), "utf8");
  const body = dts.match(new RegExp(`export interface ${name} \\{([\\s\\S]*?)\\n\\}`))[1];
  return [...body.matchAll(/^ {2}(\w+)\??:/gm)].map((m) => m[1]).sort();
}

const HIGHLIGHT_KEYS =
  "`fields`, `fragmentSize`, `maxFragments`, `tag`, `cssClass`, `requireFieldMatch`";

describe("search options", () => {
  let index;
  beforeAll(async () => {
    const schema = new Schema();
    schema.addTextField("body");
    index = await Index.create(null, schema);
    await index.putDocument("a", { body: "hello world" });
    await index.commit();
  });

  it.each([
    ["JsHighlightOptions", HIGHLIGHT],
    ["JsRescoreOptions", RESCORE],
    ["JsGroupByOptions", GROUP_BY],
    ["JsSearchRequestOptions", OPTIONS],
  ])("covers every field of %s", (name, object) => {
    expect(Object.keys(object).sort()).toEqual(declaredKeys(name));
  });

  it("takes every key each options object declares", async () => {
    expect(() => new SearchRequest(OPTIONS)).not.toThrow();
    const { results } = await index.search("body:hello", 10, 0, HIGHLIGHT, null, GROUP_BY);
    expect(results[0].highlights.body[0]).toContain('<em class="hit">hello</em>');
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
      "SearchRequest's options",
      () => new SearchRequest({ limt: 3 }),
      "SearchRequest: unknown field `limt`, expected one of `queryDsl`, `limit`, `offset`, `highlight`, `rescore`, `groupBy`, `trackTotalHits`",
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
});
