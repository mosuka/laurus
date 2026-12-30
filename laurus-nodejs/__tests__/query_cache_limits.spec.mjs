/**
 * The limits of the memory that the query caches take (Issue #2105).
 *
 * What the caches take is not visible from JavaScript, so these tests cover
 * the value object and that an index opens and searches with it.
 */

import { describe, it, expect } from "vitest";
import { Index, QueryCacheLimits, Schema } from "../index.js";

const MIB = 1024 * 1024;

describe("QueryCacheLimits", () => {
  it("keeps the default of an omitted limit", () => {
    const read = (limits) => [limits.maxCacheMemory, limits.maxFilterCacheMemory];
    expect(read(new QueryCacheLimits())).toEqual([512 * MIB, 128 * MIB]);
    expect(read(new QueryCacheLimits(64 * MIB))).toEqual([64 * MIB, 128 * MIB]);
    expect(read(new QueryCacheLimits(undefined, 0))).toEqual([512 * MIB, 0]);
  });

  it("takes every integer up to Number.MAX_SAFE_INTEGER", () => {
    for (const bytes of [0, 4294967295, 4294967296, 8 * 1024 * MIB, Number.MAX_SAFE_INTEGER]) {
      const limits = new QueryCacheLimits(bytes, bytes);
      expect(limits.maxCacheMemory).toBe(bytes);
      expect(limits.maxFilterCacheMemory).toBe(bytes);
    }
  });

  it.each([
    ["maxCacheMemory", (v) => new QueryCacheLimits(v)],
    ["maxFilterCacheMemory", (v) => new QueryCacheLimits(undefined, v)],
  ])("refuses a %s that is not a number of bytes", (name, build) => {
    const wrong = [];
    for (const value of [-1, 1.5, Number.MAX_SAFE_INTEGER + 1, NaN, Infinity]) {
      const expected = `QueryCacheLimits: ${name} must be an integer from 0 to 9007199254740991, got ${value}`;
      try {
        build(value);
        wrong.push(`${value}: no error`);
      } catch (e) {
        if (e?.code !== "InvalidArg" || e?.message !== expected) {
          wrong.push(`${value}: ${e?.code} ${e?.message}`);
        }
      }
    }
    expect(wrong, wrong.join(" | ")).toEqual([]);
  });

  it.each([
    ["omitted", undefined],
    ["default", new QueryCacheLimits()],
    ["small", new QueryCacheLimits(4096, 4096)],
    ["off", new QueryCacheLimits(0, 0)],
  ])("leaves the results of a search as they are: %s", async (_, limits) => {
    const schema = new Schema();
    schema.addTextField("title");
    const index = await Index.create(null, schema, undefined, undefined, limits);
    for (const id of ["a", "b", "c"]) {
      await index.putDocument(id, { title: `rust ${id}` });
      await index.commit();
    }
    // The second search is the one that the caches may answer.
    for (let i = 0; i < 2; i++) {
      const { results } = await index.search("title:rust", 10);
      expect(results.map((r) => r.id).sort()).toEqual(["a", "b", "c"]);
    }
  });
});
