/**
 * Spelling suggestions through Index.suggest (Issue #1945).
 */

import { describe, it, expect, beforeEach } from "vitest";
import { Index, Schema } from "../index.js";

// The body of each document: "search" is in 2 of them, "engine" in 2 and
// the misspelling "engin" in 1.
const BODIES = ["search engine", "search index", "engine room", "engin"];

async function createIndex() {
  const schema = new Schema();
  schema.addTextField("body");
  schema.addIntegerField("count");
  const index = await Index.create(null, schema);
  for (const [i, body] of BODIES.entries()) {
    await index.putDocument(`doc${i}`, { body });
  }
  await index.commit();
  return index;
}

// The suggested words of each token, in order.
function words(response) {
  return response.tokens.map((token) => token.suggestions.map((s) => s.word));
}

describe("Index.suggest", () => {
  let index;
  beforeEach(async () => {
    index = await createIndex();
  });

  it("gives each token its suggestions and offsets", async () => {
    const response = await index.suggest("body", "serch engne");
    expect(response.tokens.map((t) => [t.token, t.startOffset, t.endOffset])).toEqual([
      ["serch", 0, 5],
      ["engne", 6, 11],
    ]);
    expect(words(response)).toEqual([["search"], ["engine", "engin"]]);
    // "search" is 1 edit from "serch", whose length is 5, and is in 2
    // documents.
    const search = response.tokens[0].suggestions[0];
    expect(search.score).toBeCloseTo(0.8, 6);
    expect(search.freq).toBe(2);
  });

  it("lists a token without suggestions", async () => {
    // Each token names its field, as a search's spell correction does
    // (Issue #1960).
    expect(await index.suggest("body", "search")).toEqual({
      tokens: [{ field: "body", token: "search", startOffset: 0, endOffset: 6, suggestions: [] }],
    });
    expect(await index.suggest("body", "")).toEqual({ tokens: [] });
  });

  it("passes each setting to the engine", async () => {
    const suggest = async (text, options) => words(await index.suggest("body", text, options));
    // "engin" is in the index, so by default it gets no suggestions.
    expect(await suggest("engin")).toEqual([[]]);
    expect(await suggest("engin", null)).toEqual([[]]);
    for (const mode of ["always", "MORE_POPULAR"]) {
      expect(await suggest("engin", { suggestMode: mode })).toEqual([["engine"]]);
    }
    // "engine", in 2 documents, gets "engin", in 1, only in the mode that
    // suggests words fewer documents hold.
    expect(await suggest("engine", { suggestMode: "always", maxQueryFrequency: 3 })).toEqual([["engin"]]);
    expect(await suggest("engine", { suggestMode: "more_popular", maxQueryFrequency: 3 })).toEqual([[]]);
    // "search" is 2 edits from "serh".
    expect(await suggest("serh")).toEqual([["search"]]);
    expect(await suggest("serh", { maxEdits: 1 })).toEqual([[]]);
    // No term starts as "angine" does; with no shared prefix, "engine" is 1
    // edit away ("engin", 2 edits away, still has to share the first code
    // point).
    expect(await suggest("angine")).toEqual([[]]);
    expect(await suggest("angine", { minPrefix: 0 })).toEqual([["engine"]]);
    // "engin" is 1 edit from "engim" and in 1 document; "engine" is 2
    // edits away and in 2 documents.
    expect(await suggest("engim")).toEqual([["engin", "engine"]]);
    expect(await suggest("engim", { numSug: 1 })).toEqual([["engin"]]);
    expect(await suggest("engim", { comparator: "frequency" })).toEqual([["engine", "engin"]]);
    expect(await suggest("engim", { minQueryLength: 6 })).toEqual([[]]);
    expect(await suggest("engim", { minQueryLength: 2, maxQueryLength: 4 })).toEqual([[]]);
    expect(await suggest("engim", { accuracy: 0.7 })).toEqual([["engin"]]);
    // Issue #1994: "engine" scores 0.6 by the internal distance, under an
    // accuracy of 0.7, and 0.89 by Jaro-Winkler.
    expect(await suggest("engim", { accuracy: 0.7, stringDistance: "JARO_WINKLER" })).toEqual([
      ["engin", "engine"],
    ]);
    expect(await suggest("engim", { thresholdFrequency: 1 })).toEqual([["engine"]]);
    // The other settings at their defaults change nothing, and undefined
    // and null are the same as leaving an option out.
    expect(
      await suggest("engim", { minPrefix: 1, maxInspections: 5, numSug: undefined, comparator: null }),
    ).toEqual([["engin", "engine"]]);
    // So is an option the method does not take, as for the HTTP gateway.
    expect(await suggest("engim", { size: null, sort: undefined })).toEqual([["engin", "engine"]]);
  });

  it.each([
    ["numSug 0", { numSug: 0 }, /num_sug must be 1 or more/],
    ["maxInspections 0", { maxInspections: 0 }, /max_inspections must be 1 or more/],
    ["maxEdits 3", { maxEdits: 3 }, /max_edits/],
    ["an unknown mode", { suggestMode: "missing" }, /unknown suggest mode "missing"/],
    ["an unknown comparator", { comparator: "sort" }, /unknown comparator "sort"/],
    ["an unknown string distance", { stringDistance: "hamming" }, /unknown string distance "hamming"/],
    ["a negative count", { numSug: -1 }, /Index\.suggest: numSug must be an integer from 0 to 4294967295, got -1/],
    ["a fractional count", { minPrefix: 1.5 }, /Index\.suggest: minPrefix must be an integer/],
    ["an unknown option", { size: 3 }, /Index\.suggest: unknown field `size`/],
    ["a value of the wrong type", { numSug: "3" }, /Index\.suggest: invalid type: string "3"/],
  ])("refuses %s", async (_label, options, message) => {
    await expect(index.suggest("body", "serch", options)).rejects.toThrow(message);
  });

  // napi-rs refuses NaN and the infinities in the options, which JSON
  // cannot hold, with an error of its own: thrown at the call, before the
  // promise is made, as for trackTotalHits.
  it.each([
    ["NaN", { accuracy: NaN }],
    ["Infinity", { numSug: Infinity }],
  ])("refuses %s", async (_label, options) => {
    await expect(async () => index.suggest("body", "serch", options)).rejects.toThrow(
      /Failed to convert js number to serde_json::Number/,
    );
  });

  it("refuses a field that is not an indexed Text field", async () => {
    for (const [field, message] of [
      ["nope", /unknown field 'nope'/],
      ["_id", /holds the document ids/],
      ["count", /is not a Text field/],
    ]) {
      await expect(index.suggest(field, "serch")).rejects.toThrow(message);
    }
  });
});
