/**
 * The spell correction of a search's query string (Issue #1960), with
 * several collations (Issue #1991).
 *
 * `Index.search` takes it as its 8th argument, after `trackTotalHits`,
 * `Index.searchBatch` as its 7th, and `SearchRequest` as its
 * `spellCorrection` option.
 */

import { describe, it, expect, beforeAll, beforeEach } from "vitest";
import { Index, Schema, SearchRequest } from "../index.js";

// The body of each document, as in suggest.spec.mjs: "search" is in 2 of
// them, "engine" in 2 and the misspelling "engin" in 1.
const BODIES = ["search engine", "search index", "engine room", "engin"];

async function createIndex() {
  const schema = new Schema();
  schema.addTextField("body");
  schema.addIntegerField("count");
  schema.setDefaultFields(["body"]);
  const index = await Index.create(null, schema);
  for (const [i, body] of BODIES.entries()) {
    await index.putDocument(`doc${i}`, { body });
  }
  await index.commit();
  return index;
}

// `index.search` with a spell correction and, optionally, a total.
function search(index, query, spellCorrection, trackTotalHits) {
  return index.search(query, undefined, undefined, undefined, undefined, undefined, trackTotalHits, spellCorrection);
}

// The suggested words of each word of the query, in order.
function words(response) {
  return response.spellCorrection.suggestions.map((token) => token.suggestions.map((s) => s.word));
}

function ids(response) {
  return response.results.map((r) => r.id).sort();
}

describe("a search's spell correction", () => {
  let index;
  beforeEach(async () => {
    index = await createIndex();
  });

  const corrected = async (query, settings = {}) => words(await search(index, query, settings));

  it("reports what it found", async () => {
    const response = await search(index, "serch engne", {}, true);
    const correction = response.spellCorrection;
    // Each word as a token of `suggest`, with its field and its byte
    // offsets in the query string; one suggestion each by default.
    expect(correction.suggestions.map((t) => [t.field, t.token, t.startOffset, t.endOffset])).toEqual([
      ["body", "serch", 0, 5],
      ["body", "engne", 6, 11],
    ]);
    expect(words(response)).toEqual([["search"], ["engine"]]);
    const searchWord = correction.suggestions[0].suggestions[0];
    expect(searchWord.score).toBeCloseTo(0.8, 6);
    expect(searchWord.freq).toBe(2);
    // The collation, with the words it replaced and their byte offsets in
    // the query string. It is counted as `trackTotalHits` asks, and the
    // results stay the query's: it found none.
    expect(correction.collations).toEqual([
      {
        query: "search engine",
        totalHits: { value: 3, relation: "eq" },
        corrections: [
          { token: "serch", startOffset: 0, endOffset: 5, word: "search" },
          { token: "engne", startOffset: 6, endOffset: 11, word: "engine" },
        ],
      },
    ]);
    expect(correction.replaced).toBe(false);
    expect(response.results).toEqual([]);
    expect(response.totalHits.value).toBe(0);
  });

  it("is absent unless asked for", async () => {
    expect((await index.search("serch engne")).spellCorrection).toBeUndefined();
    expect((await search(index, "serch engne", null)).spellCorrection).toBeUndefined();
    // Without a total asked for, the collation has none either.
    const correction = (await search(index, "serch engne", {})).spellCorrection;
    expect(correction.collations.map((c) => c.query)).toEqual(["search engine"]);
    expect(correction.collations[0].totalHits).toBeUndefined();
    // "search" is in the index, so there is no collation.
    expect((await search(index, "search", {})).spellCorrection.collations).toEqual([]);
  });

  it("returns several collations best first", async () => {
    // Issue #1991: "engim" suggests "engin" (1 edit) and "engine" (2), and
    // both find documents.
    const settings = { numSug: 2, maxCollationTries: 2, maxCollations: 2 };
    const correction = (await search(index, "engim", settings)).spellCorrection;
    expect(correction.collations.map((c) => c.query)).toEqual(["engin", "engine"]);
    // One collation by default.
    const one = (await search(index, "engim", { numSug: 2 })).spellCorrection;
    expect(one.collations.map((c) => c.query)).toEqual(["engin"]);
  });

  it("replaces the results below replaceBelow", async () => {
    const response = await search(index, "serch", { replaceBelow: 1 });
    expect(response.spellCorrection.replaced).toBe(true);
    expect(response.spellCorrection.collations[0].query).toBe("search");
    expect(ids(response)).toEqual(["doc0", "doc1"]);
  });

  it("passes each setting to the engine", async () => {
    // `suggestBelow` 0 never asks; the default, 10, asks below 10
    // documents.
    expect(await corrected("serch", { suggestBelow: 0 })).toEqual([]);
    expect(await corrected("serch", { suggestBelow: 10 })).toEqual([["search"]]);
    // "engin" is in the index, so by default it gets no suggestions. In
    // "always", a word the index holds is its own first suggestion, before
    // the `numSug` the checker gives, as in Solr.
    expect(await corrected("engin")).toEqual([[]]);
    expect(await corrected("engin", { suggestMode: "ALWAYS" })).toEqual([["engin", "engine"]]);
    expect(await corrected("engin", { suggestMode: "more_popular" })).toEqual([["engine"]]);
    // "engine", in 2 documents, is checked only below `maxQueryFrequency`
    // documents (by default 1 of these 4).
    const held = { suggestMode: "always", numSug: 2 };
    expect(await corrected("engine", held)).toEqual([["engine"]]);
    expect(await corrected("engine", { ...held, maxQueryFrequency: 3 })).toEqual([["engine", "engin"]]);
    // "search" is 2 edits from "serh".
    expect(await corrected("serh")).toEqual([["search"]]);
    expect(await corrected("serh", { maxEdits: 1 })).toEqual([[]]);
    // No term starts as "angine" does.
    expect(await corrected("angine")).toEqual([[]]);
    expect(await corrected("angine", { minPrefix: 0 })).toEqual([["engine"]]);
    // "engin" is 1 edit from "engim" and in 1 document; "engine" is 2
    // edits away and in 2 documents. A correction gets 1 suggestion per
    // word by default, not `suggest`'s 5.
    expect(await corrected("engim")).toEqual([["engin"]]);
    expect(await corrected("engim", { numSug: 2 })).toEqual([["engin", "engine"]]);
    expect(await corrected("engim", { numSug: 2, comparator: "frequency" })).toEqual([["engine", "engin"]]);
    expect(await corrected("engim", { numSug: 2, accuracy: 0.7 })).toEqual([["engin"]]);
    // Issue #1994: Jaro-Winkler scores "engine" 0.89, over the accuracy.
    expect(
      await corrected("engim", { numSug: 2, accuracy: 0.7, stringDistance: "jaro_winkler" }),
    ).toEqual([["engin", "engine"]]);
    expect(await corrected("engim", { numSug: 2, thresholdFrequency: 1 })).toEqual([["engine"]]);
    expect(await corrected("engim", { minQueryLength: 6 })).toEqual([[]]);
    expect(await corrected("engim", { maxQueryLength: 4, minQueryLength: 2 })).toEqual([[]]);
    expect(await corrected("engim", { maxInspections: 5 })).toEqual([["engin"]]);
    // A word with no field is checked in `field`, which must be an indexed
    // Text field.
    await expect(search(index, "serch", { field: "nope" })).rejects.toThrow(/unknown field 'nope'/);
    await expect(search(index, "serch", { field: "count" })).rejects.toThrow(/is not a Text field/);
  });

  // Issue #1998: a word written as one is split, and two written apart
  // are joined, only with the switch.
  it("splits and joins words when asked", async () => {
    const indexOf = async (...bodies) => {
      const schema = new Schema();
      schema.addTextField("body");
      schema.setDefaultFields(["body"]);
      const idx = await Index.create(null, schema);
      for (const [i, body] of bodies.entries()) {
        await idx.putDocument(`doc${i}`, { body });
      }
      await idx.commit();
      return idx;
    };
    const collations = async (idx, query, settings) =>
      (await search(idx, query, settings)).spellCorrection.collations.map((c) => c.query);
    const split = await indexOf("ice cream", "vanilla");
    expect(await collations(split, "icecream", {})).toEqual([]);
    expect(await collations(split, "icecream", { breakWords: true })).toEqual(['"ice cream"']);
    expect(await collations(split, "icecream", { breakWords: null })).toEqual([]);
    const join = await indexOf("icecream parlor");
    expect(await collations(join, "ice cream", {})).toEqual([]);
    expect(await collations(join, "ice cream", { combineWords: true })).toEqual(["icecream"]);
    expect(await collations(join, "ice cream", { combineWords: false })).toEqual([]);
  });

  it("keeps a setting's default for null and undefined", async () => {
    const settings = { numSug: null, field: undefined, comparator: null, replaceBelow: null, size: null };
    const response = await search(index, "engim", settings);
    expect(words(response)).toEqual([["engin"]]);
    expect(response.spellCorrection.replaced).toBe(false);
  });

  it.each([
    ["numSug 0", { numSug: 0 }, /num_sug must be 1 or more/],
    ["maxCollations 0", { maxCollations: 0 }, /max_collations must be 1 or more/],
    ["maxCollationTries 0", { maxCollationTries: 0 }, /max_collation_tries must be 1 or more/],
    [
      "maxCollationTries past the limit",
      { maxCollationTries: 101 },
      /more than the engine's max_collation_tries \(100\)/,
    ],
    ["a fractional maxCollations", { maxCollations: 1.5 }, /spellCorrection\.maxCollations/],
    ["maxInspections 0", { maxInspections: 0 }, /max_inspections must be 1 or more/],
    ["maxEdits 3", { maxEdits: 3 }, /max_edits/],
    ["an unknown mode", { suggestMode: "missing" }, /unknown suggest mode "missing"/],
    ["an unknown comparator", { comparator: "sort" }, /unknown comparator "sort"/],
    ["an unknown string distance", { stringDistance: "hamming" }, /unknown string distance "hamming"/],
    [
      "a negative count",
      { numSug: -1 },
      /Index\.search: spellCorrection\.numSug must be an integer from 0 to 4294967295, got -1/,
    ],
    ["a fractional count", { minPrefix: 1.5 }, /Index\.search: spellCorrection\.minPrefix must be an integer/],
    [
      "a threshold past 4294967295",
      { replaceBelow: 2 ** 32 },
      /Index\.search: spellCorrection\.replaceBelow must be an integer from 0 to 4294967295/,
    ],
    ["an unknown key", { size: 3 }, /Index\.search: spellCorrection: unknown field `size`/],
    ["a value of the wrong type", { numSug: "3" }, /Index\.search: spellCorrection: invalid type: string "3"/],
    ["a breakWords that is not a boolean", { breakWords: 1 }, /Index\.search: spellCorrection: invalid type: integer `1`, expected a boolean/],
    ["a combineWords that is not a boolean", { combineWords: "true" }, /Index\.search: spellCorrection: invalid type: string "true", expected a boolean/],
  ])("refuses %s", async (_label, settings, message) => {
    await expect(search(index, "serch", settings)).rejects.toThrow(message);
  });

  it.each([
    ["a string", "replaceBelow", /Index\.search: spellCorrection must be an object, got a string/],
    ["an array", [1], /Index\.search: spellCorrection must be an object, got an array/],
  ])("refuses %s for the options", async (_label, value, message) => {
    await expect(search(index, "serch", value)).rejects.toThrow(message);
  });

  it("corrects each query of a batch", async () => {
    const responses = await index.searchBatch(
      ["serch", "engne"],
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      { replaceBelow: 1 },
    );
    expect(responses.map((r) => r.spellCorrection.collations[0].query)).toEqual(["search", "engine"]);
    expect(responses.map(ids)).toEqual([
      ["doc0", "doc1"],
      ["doc0", "doc2"],
    ]);
    await expect(
      index.searchBatch(["serch"], undefined, undefined, undefined, undefined, undefined, { size: 1 }),
    ).rejects.toThrow(/Index\.searchBatch: spellCorrection: unknown field `size`/);
  });

  it("is carried by a SearchRequest", async () => {
    const request = new SearchRequest({ queryDsl: "serch", spellCorrection: { replaceBelow: 1 } });
    const response = await index.searchWithRequest(request);
    expect(response.spellCorrection.replaced).toBe(true);
    expect(ids(response)).toEqual(["doc0", "doc1"]);
    expect(() => new SearchRequest({ queryDsl: "serch", spellCorrection: { size: 1 } })).toThrow(
      /SearchRequest: spellCorrection: unknown field `size`/,
    );
  });
});

// An in-memory index of `bodies`, each in `body`, its default field, and in
// `body_lm`, analyzed with lowercased words and their shingles of up to 3
// words, as in suggest_phrase.spec.mjs.
async function shingleIndex(...bodies) {
  const schema = new Schema();
  schema.addAnalyzer("shingles", { type: "regex" }, undefined, [
    { type: "lowercase" },
    { type: "shingle", max_shingle_size: 3 },
  ]);
  schema.addTextField("body");
  schema.addTextField("body_lm", true, true, true, true, "shingles");
  schema.setDefaultFields(["body"]);
  const index = await Index.create(null, schema);
  for (const [i, body] of bodies.entries()) {
    await index.putDocument(`doc${i}`, { body, body_lm: body });
  }
  await index.commit();
  return index;
}

// Two suggestions for "bxll", and two collations, each tried.
const TWO_COLLATIONS = { numSug: 2, maxCollations: 2, maxCollationTries: 2 };

// Issue #2004.
describe("a search's language model", () => {
  let index;
  beforeAll(async () => {
    index = await shingleIndex("ball game", "bell tower", "bell tower", "bell tower");
  });

  const collations = async (languageModel) =>
    (await search(index, "bxll game", { ...TWO_COLLATIONS, languageModel })).spellCorrection.collations.map(
      (c) => c.query,
    );

  it("orders the collations by the next word", async () => {
    // "bell" is the more frequent word, so Solr's order tries "bell game"
    // first; the field of shingles holds "ball game", so the language
    // model tries it first.
    expect(await collations(undefined)).toEqual(["bell game", "ball game"]);
    expect(await collations(null)).toEqual(["bell game", "ball game"]);
    const model = { field: "body_lm" };
    expect(await collations(model)).toEqual(["ball game", "bell game"]);
    // Each setting reaches the model: by unigrams only, or with a separator
    // the field's shingles do not have, "bell" wins again.
    for (const settings of [{ gramSize: 1 }, { separator: "_" }]) {
      expect(await collations({ ...model, ...settings })).toEqual(["bell game", "ball game"]);
    }
    for (const settings of [
      { maxErrors: 1, realWordErrorLikelihood: 0.5 },
      { smoothing: { laplace: { alpha: 0.5 } }, gramSize: null },
      { smoothing: { stupidBackoff: { discount: 0.5 } } },
      { smoothing: { linearInterpolation: { trigramLambda: 0.5, bigramLambda: 0.3, unigramLambda: 0.2 } } },
    ]) {
      expect(await collations({ ...model, ...settings })).toEqual(["ball game", "bell game"]);
    }
    // A SearchRequest carries it.
    const request = new SearchRequest({
      queryDsl: "bxll game",
      spellCorrection: { ...TWO_COLLATIONS, languageModel: model },
    });
    const response = await index.searchWithRequest(request);
    expect(response.spellCorrection.collations.map((c) => c.query)).toEqual(["ball game", "bell game"]);
  });

  it.each([
    [
      "a model that is not an object",
      "body_lm",
      "Index.search: spellCorrection.languageModel must be an object, got a string",
    ],
    ["a model without a field", {}, "Index.search: spellCorrection.languageModel.field is required"],
    [
      "an unknown key",
      { field: "body_lm", size: 1 },
      "Index.search: spellCorrection.languageModel: unknown field `size`, expected one of `field`, ",
    ],
    [
      "a field of the wrong type",
      { field: 3 },
      "Index.search: spellCorrection.languageModel: invalid type: integer `3`, expected a string",
    ],
    [
      "a negative gramSize",
      { field: "body_lm", gramSize: -1 },
      "Index.search: spellCorrection.languageModel.gramSize must be an integer from 0 to 4294967295, got -1",
    ],
    [
      "a smoothing of no model",
      { field: "body_lm", smoothing: {} },
      "Index.search: spellCorrection.languageModel.smoothing must have exactly one of",
    ],
    [
      "an unknown key of a model",
      { field: "body_lm", smoothing: { laplace: { beta: 1 } } },
      "Index.search: unknown field `beta` in spellCorrection.languageModel.smoothing.laplace, expected `alpha`",
    ],
    // The engine checks the values.
    ["an unknown field", { field: "nope" }, "language_model.field: unknown field 'nope'"],
    ["an empty separator", { field: "body_lm", separator: "" }, "language_model.separator"],
    ["gramSize 0", { field: "body_lm", gramSize: 0 }, "language_model.gram_size"],
    ["maxErrors 0", { field: "body_lm", maxErrors: 0 }, "language_model.max_errors"],
    [
      "a negative confidence",
      { field: "body_lm", confidence: -1 },
      "language_model.confidence must be finite and 0 or more",
    ],
    [
      "realWordErrorLikelihood 0",
      { field: "body_lm", realWordErrorLikelihood: 0 },
      "language_model.real_word_error_likelihood",
    ],
    [
      "an alpha of 0",
      { field: "body_lm", smoothing: { laplace: { alpha: 0 } } },
      "language_model.smoothing: alpha must be finite and above 0",
    ],
    [
      "a discount of 0",
      { field: "body_lm", smoothing: { stupidBackoff: { discount: 0 } } },
      "language_model.smoothing: discount must be finite and above 0",
    ],
    [
      "lambdas that do not sum to 1",
      {
        field: "body_lm",
        smoothing: { linearInterpolation: { trigramLambda: 0.5, bigramLambda: 0.5, unigramLambda: 0.5 } },
      },
      "language_model.smoothing: the lambdas must sum to 1",
    ],
  ])("refuses %s", async (_label, languageModel, message) => {
    await expect(collations(languageModel)).rejects.toThrow(message);
  });

  // Issue #2019.
  it("passes confidence and readings to the engine", async () => {
    // No collation scores above the query as written times a huge
    // confidence, so none is tried.
    const model = { field: "body_lm" };
    expect(await collations({ ...model, confidence: 0 })).toEqual(["ball game", "bell game"]);
    expect(await collations({ ...model, confidence: 1e9 })).toEqual([]);
    // readings needs a language model and a field that records readings,
    // which these do not.
    await expect(search(index, "bxll game", { readings: true })).rejects.toThrow(
      "readings needs a language_model",
    );
    await expect(search(index, "bxll game", { readings: true, languageModel: model })).rejects.toThrow(
      "records no readings",
    );
    const words = await search(index, "bxll game", { ...TWO_COLLATIONS, readings: false });
    expect(words.spellCorrection.collations.map((c) => c.query)).toEqual(["bell game", "ball game"]);
  });
});
