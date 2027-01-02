/**
 * Integration tests for `sortBy` and `distance` (Issue #2143).
 *
 * Covers the order and the distances for a Geo and a Geo3d field, the order
 * by the value of a field, the distance returned without an order (beside a
 * vector query and in the hits of a group too), the methods that take both,
 * and the values they refuse. Their keys are in `option_keys.spec.mjs`.
 *
 * The places are added in none of the orders the tests expect. "twin" has
 * two points, and "nowhere" has none.
 */

import { beforeAll, describe, it, expect } from "vitest";
import { Index, Schema, SearchRequest, VectorQuery } from "../index.js";

const CENTER = { lat: 10, lon: 30 };
const ORIGIN = { x: 0, y: 0, z: 0 };

// The points this many degrees north of the center.
const north = (...degrees) => degrees.map((d) => ({ lat: 10 + d, lon: 30 }));
const meters = (degrees) => (6_371_000 * degrees * Math.PI) / 180;

// The kind, the year, the points, the position (5, 50, 300 or 2,000 m from
// the origin) and the vector of each place.
const PLACES = {
  far: ["cafe", 2002, north(0.1), { x: 0, y: 0, z: 300 }, [1, 0]],
  near: ["cafe", 2003, north(0.001), { x: 3, y: 4, z: 0 }, [0, 1]],
  nowhere: ["cafe", 2000, null, null, [0.9, 0.1]],
  twin: ["cafe", 2004, north(1, 0.05), { x: 2000, y: 0, z: 0 }, [0.5, 0.5]],
  mid: ["cafe", 2001, north(0.01), { x: 0, y: 30, z: 40 }, [0.6, 0.4]],
  bar: ["bar", 1999, north(0), ORIGIN, [0.1, 0.9]],
};
// The distance of each cafe, the nearest first.
const DISTANCES = {
  near: meters(0.001),
  mid: meters(0.01),
  twin: meters(0.05),
  far: meters(0.1),
  nowhere: undefined,
};
const POSITIONS = { near: 5, mid: 50, far: 300, twin: 2000, nowhere: undefined };
const NEAREST_FIRST = Object.keys(DISTANCES);
const FARTHEST_FIRST = ["far", "twin", "mid", "near", "nowhere"];
const BY_YEAR = ["nowhere", "mid", "far", "near", "twin"];

const near = (more) => ({ field: "location", center: CENTER, ...more });
const FROM_CENTER = { field: "location", center: CENTER };
const FROM_ORIGIN = { field: "position", center: ORIGIN };

const idsOf = (results) => results.map((r) => r.id);

/** The results are those of `ids`, in this order, at their `distances`. */
function expectDistances(results, ids, distances) {
  expect(idsOf(results)).toEqual(ids);
  for (const { id, distance } of results) {
    if (distances[id] === undefined) {
      expect(distance, id).toBeUndefined();
    } else {
      expect(distance, id).toBeCloseTo(distances[id], 5);
    }
  }
}

describe("sortBy and distance", () => {
  let index;
  beforeAll(async () => {
    const schema = new Schema();
    schema.addTextField("kind");
    schema.addIntegerField("year");
    schema.addGeoField("location", true, true, true);
    schema.addGeoField("unstored", false);
    schema.addGeo3dField("position");
    schema.addFlatField("vec", 2);
    index = await Index.create(null, schema);
    for (const [id, [kind, year, location, position, vec]] of Object.entries(PLACES)) {
      const points = location && { location, unstored: location[0], position };
      await index.putDocument(id, { kind, year, vec, ...points });
      // Two segments, so that the order is merged from both.
      if (id === "nowhere") await index.commit();
    }
    await index.commit();
  });

  const cafes = async (sortBy, distance, { limit, offset, groupBy } = {}) => {
    const response = await index.search(
      "kind:cafe", limit, offset, null, null, groupBy, null, null, sortBy, distance,
    );
    return response.results;
  };

  it("ranks the nearest first, with their distances", async () => {
    expectDistances(await cafes(near()), NEAREST_FIRST, DISTANCES);
  });

  it("ranks the farthest first when descending", async () => {
    // "twin" counts with its closest point, and "nowhere" is still last.
    expectDistances(await cafes(near({ order: "desc" })), FARTHEST_FIRST, DISTANCES);
  });

  it("measures a Geo3d field in a straight line", async () => {
    expectDistances(await cafes(FROM_ORIGIN), Object.keys(POSITIONS), POSITIONS);
  });

  it("pages through the order", async () => {
    const page = await cafes(near(), null, { limit: 2, offset: 1 });
    expectDistances(page, ["mid", "twin"], DISTANCES);
  });

  it.each([
    ["by default", undefined, BY_YEAR],
    ["with null", null, BY_YEAR],
    ["with ASC", "ASC", BY_YEAR],
    ["with desc", "desc", BY_YEAR.toReversed()],
  ])("orders by the value of a field %s", async (_label, order, expected) => {
    expectDistances(await cafes({ field: "year", order, center: null }), expected, {});
  });

  it("does not order the results by a distance alone", async () => {
    const plain = await cafes();
    expectDistances(plain, idsOf(plain), {});
    expect(idsOf(plain)).not.toEqual(NEAREST_FIRST);
    expectDistances(await cafes(null, FROM_CENTER), idsOf(plain), DISTANCES);
  });

  it("returns a distance beside a vector query", async () => {
    const request = new SearchRequest({ limit: 3, distance: FROM_CENTER });
    request.setVectorQuery(new VectorQuery("vec", [1, 0]));
    const { results } = await index.searchWithRequest(request);
    expectDistances(results, ["far", "nowhere", "mid"], DISTANCES);
  });

  it("returns the distances of a group's hits", async () => {
    const groupBy = { field: "kind", groupSize: 5 };
    const results = await cafes(null, FROM_CENTER, { groupBy });
    expect(results).toHaveLength(1);
    const hits = [results[0], ...results[0].innerHits];
    expect(idsOf(hits).sort()).toEqual(NEAREST_FIRST.toSorted());
    expectDistances(hits, idsOf(hits), DISTANCES);
  });

  it("returns the distance asked for over the center of the order", async () => {
    expectDistances(await cafes(near(), FROM_ORIGIN), NEAREST_FIRST, POSITIONS);
  });

  it("takes both in a SearchRequest and in a batch", async () => {
    const request = new SearchRequest({
      queryDsl: "kind:cafe",
      sortBy: near({ order: "desc" }),
      distance: FROM_ORIGIN,
    });
    const { results } = await index.searchWithRequest(request);
    expectDistances(results, FARTHEST_FIRST, POSITIONS);

    const batch = await index.searchBatch(
      ["kind:cafe", "kind:bar"], 10, 0, null, null, null, null, { field: "year" }, FROM_CENTER,
    );
    expectDistances(batch[0].results, BY_YEAR, DISTANCES);
    expectDistances(batch[1].results, ["bar"], { bar: 0 });
  });

  // Each method that takes the options, and the name its errors start with.
  const TAKERS = [
    ["Index.search", (sortBy, distance) => cafes(sortBy, distance)],
    [
      "Index.searchBatch",
      (sortBy, distance) =>
        index.searchBatch([], 10, 0, null, null, null, null, sortBy, distance),
    ],
    ["SearchRequest", (sortBy, distance) => new SearchRequest({ sortBy, distance })],
  ];
  const SHAPE = "must be { lat, lon } for a Geo field or { x, y, z } for a Geo3d field";
  const REFUSED = [
    ["an unknown order", { field: "year", order: "down" }, null,
      'sortBy.order must be "asc" or "desc", got "down"'],
    ["a center without a longitude", near({ center: { lat: 1 } }), null, `sortBy.center ${SHAPE}`],
    ["an empty center", near({ center: {} }), null, `sortBy.center ${SHAPE}`],
    ["a center of both kinds", near({ center: { ...CENTER, ...ORIGIN } }), null, `sortBy.center ${SHAPE}`],
    ["a distance's center without z", null, { field: "position", center: { x: 1, y: 2 } },
      `distance.center ${SHAPE}`],
  ];

  it.each(
    TAKERS.flatMap(([context, call]) =>
      REFUSED.map(([label, sortBy, distance, message]) => [
        `${context}, ${label}`, () => call(sortBy, distance), `${context}: ${message}`,
      ]),
    ),
  )("refuses a value it cannot read: %s", async (_label, call, message) => {
    await expect((async () => call())()).rejects.toMatchObject({ message, code: "InvalidArg" });
  });

  it("requires a field, and a center for a distance", async () => {
    await expect(cafes({ center: CENTER })).rejects.toThrow("Missing field `field`");
    await expect(cafes(null, { field: "location" })).rejects.toThrow("Missing field `center`");
    await expect(cafes(null, { field: "location", center: null })).rejects.toThrow(
      "Missing field `center`",
    );
  });

  it.each([
    ["an unknown field", { field: "yaer" }, null, "unknown field 'yaer'"],
    ["points without a center", { field: "location" }, null, "give a center"],
    ["points that are not stored", near({ field: "unstored" }), null, "is not stored"],
    ["a center of the other kind", near({ field: "position" }), null, "is a Geo3d field"],
    ["a latitude out of range", near({ center: { lat: 95, lon: 0 } }), null,
      "latitude must be between -90 and 90, got 95"],
    ["a coordinate that is NaN", near({ center: { lat: NaN, lon: 0 } }), null, "got NaN"],
    ["a distance of no points", null, { field: "year", center: CENTER }, "holds no points"],
  ])("refuses what the engine cannot use: %s", async (_label, sortBy, distance, message) => {
    const error = await cafes(sortBy, distance).then(() => null, (e) => e);
    expect(error?.message).toContain(message);
    expect(error?.code).toBe("InvalidArg");
  });

  it("refuses to sort the results of a vector query", async () => {
    const request = new SearchRequest({ sortBy: near() });
    request.setVectorQuery(new VectorQuery("vec", [1, 0]));
    await expect(index.searchWithRequest(request)).rejects.toThrow(
      "cannot be combined with a vector query",
    );
  });
});
