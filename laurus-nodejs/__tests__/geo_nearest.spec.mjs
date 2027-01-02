/**
 * Integration tests for `GeoNearestQuery` (Issue #2142).
 *
 * Covers the hits, their order and their scores, the same hits from the
 * DSL, every `BooleanQuery` and `SearchRequest` method that takes the query
 * and what the clauses beside it do to the `k` documents, the largest
 * distance, and the centers rejected when the query is built.
 *
 * The two places nearest to the center are bars, so that the nearest cafes
 * are found only among the cafes. "mirror" is at the center with its
 * latitude and longitude swapped.
 */

import { describe, it, expect } from "vitest";
import {
  BooleanQuery,
  GeoNearestQuery,
  Index,
  Schema,
  SearchRequest,
  TermQuery,
} from "../index.js";

// How far each place is from (10, 30) is in the comment, in meters.
const PLACES = {
  bar_near: ["bar", 10.001, 30], // 111
  bar_next: ["bar", 10, 30.002], // 219
  cafe_closed: ["cafe closed", 10.003, 30], // 334
  cafe_near: ["cafe", 10, 30.004], // 438
  cafe_next: ["cafe", 10.005, 30], // 556
  cafe_far: ["cafe", 10.1, 30], // 11,119
  mirror: ["cafe", 30, 10],
};

async function createIndex() {
  const schema = new Schema();
  schema.addTextField("kind");
  schema.addGeoField("location");
  const index = await Index.create(null, schema);
  for (const [id, [kind, lat, lon]] of Object.entries(PLACES)) {
    await index.putDocument(id, { kind, location: { lat, lon } });
  }
  await index.commit();
  return index;
}

const nearest = (k, ...rest) => GeoNearestQuery.kNearest("location", 10, 30, k, ...rest);
const kind = (term) => new TermQuery("kind", term);

/** The hits of the request that `build` sets up. */
async function hits(index, build) {
  const request = new SearchRequest({ limit: 20 });
  build(request);
  return (await index.searchWithRequest(request)).results;
}

const idsOf = (results) => results.map((r) => r.id);

const ranked = async (index, query) =>
  idsOf(await hits(index, (r) => r.setLexicalGeoNearest(query)));

/** The ids of the hits of the Boolean query that `build` sets up. */
const ofBoolean = async (index, build) => {
  const query = new BooleanQuery();
  build(query);
  return idsOf(await hits(index, (r) => r.setLexicalBoolean(query)));
};

describe("GeoNearestQuery", () => {
  it("ranks the nearest first", async () => {
    const index = await createIndex();
    const results = await hits(index, (r) => r.setLexicalGeoNearest(nearest(3)));
    expect(idsOf(results)).toEqual(["bar_near", "bar_next", "cafe_closed"]);
    const score = (degrees) => 1 / (1 + (6371 * degrees * Math.PI) / 180);
    expect(results[0].score).toBeCloseTo(score(0.001), 5);
    expect(results[2].score).toBeCloseTo(score(0.003), 5);
  });

  it("gives the hits of the DSL", async () => {
    const index = await createIndex();
    const { results } = await index.search("location:geo_nearest(10, 30, 4)", 20);
    expect(idsOf(results)).toEqual(["bar_near", "bar_next", "cafe_closed", "cafe_near"]);
    expect(await ranked(index, nearest(4))).toEqual(idsOf(results));
  });

  it("mustGeoNearest picks among the documents of MUST and MUST_NOT", async () => {
    const index = await createIndex();
    const found = await ofBoolean(index, (q) => {
      q.mustTerm(kind("cafe"));
      q.mustNotTerm(kind("closed"));
      q.mustGeoNearest(nearest(2));
    });
    expect(found).toEqual(["cafe_near", "cafe_next"]);
  });

  it("mustGeoNearest is not narrowed by SHOULD", async () => {
    const index = await createIndex();
    const found = await ofBoolean(index, (q) => {
      q.shouldTerm(kind("cafe"));
      q.mustGeoNearest(nearest(2));
    });
    expect(found).toEqual(["bar_near", "bar_next"]);
  });

  it("shouldGeoNearest puts the nearest of the cafes before the others", async () => {
    const index = await createIndex();
    const found = await ofBoolean(index, (q) => {
      q.mustTerm(kind("cafe"));
      q.shouldGeoNearest(nearest(2));
    });
    expect(found.slice(0, 2).sort()).toEqual(["cafe_closed", "cafe_near"]);
    expect(found.slice(2).sort()).toEqual(["cafe_far", "cafe_next", "mirror"]);
  });

  it("mustNotGeoNearest leaves out the nearest", async () => {
    const index = await createIndex();
    const found = await ofBoolean(index, (q) => {
      q.mustTerm(kind("cafe"));
      q.mustNotGeoNearest(nearest(1));
    });
    expect(found.sort()).toEqual(["cafe_far", "cafe_near", "cafe_next", "mirror"]);
  });

  it("setLexicalGeoNearest picks among the documents of the filter", async () => {
    const index = await createIndex();
    const results = await hits(index, (r) => {
      r.setLexicalGeoNearest(nearest(2));
      r.setFilterTerm(kind("cafe"));
    });
    expect(idsOf(results)).toEqual(["cafe_closed", "cafe_near"]);
  });

  it("setFilterGeoNearest picks on its own", async () => {
    // 2 bars and a cafe.
    const index = await createIndex();
    const results = await hits(index, (r) => {
      r.setLexicalTerm(kind("cafe"));
      r.setFilterGeoNearest(nearest(3));
    });
    expect(idsOf(results)).toEqual(["cafe_closed"]);
  });

  it.each([
    ["300 m", [300], ["bar_near", "bar_next"]],
    ["left out", [], Object.keys(PLACES)],
    ["null", [null], Object.keys(PLACES)],
    ["undefined", [undefined], Object.keys(PLACES)],
  ])("bounds the distance: %s", async (_label, rest, expected) => {
    const index = await createIndex();
    expect(await ranked(index, nearest(10, ...rest))).toEqual(expected);
  });

  it.each([
    ["a latitude of 95", 95, 0, "latitude: 95"],
    ["a longitude of -181", 0, -181, "longitude: -181"],
    ["a latitude of NaN", NaN, 0, "latitude: NaN"],
  ])("rejects %s when built", (_label, lat, lon, message) => {
    let thrown = null;
    try {
      GeoNearestQuery.kNearest("location", lat, lon, 10);
    } catch (e) {
      thrown = e;
    }
    expect(thrown?.code).toBe("InvalidArg");
    expect(thrown?.message).toContain(message);
  });
});
