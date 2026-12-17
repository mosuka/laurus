/**
 * Phrase suggestions through Index.suggestPhrase (Issue #2004).
 */

import { describe, it, expect, beforeAll } from "vitest";
import { readFileSync } from "node:fs";
import { Index, Schema } from "../index.js";

// The settings that let the text as written compete: "noble" is in the
// index, so it gets candidates only in "always", and with a confidence of
// 0 the text as written is returned too.
const EVERY_SUGGESTION = { suggestMode: "always", confidence: 0 };

// Every option the method takes.
const OPTIONS = {
  size: 5,
  gramSize: 3,
  realWordErrorLikelihood: 0.95,
  confidence: 1,
  maxErrors: 0.5,
  separator: " ",
  tokenLimit: 10,
  smoothing: { stupidBackoff: { discount: 0.4 } },
  preTag: "<em>",
  postTag: "</em>",
  numSug: 5,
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
  stringDistance: "internal",
  // Issue #2019.
  readings: false,
};

// An in-memory index of `bodies`, each in `body`, its default field, and in
// `body_lm`, analyzed with lowercased words and their shingles of up to 3
// words; with an Integer field `count`.
async function shingleIndex(...bodies) {
  const schema = new Schema();
  schema.addAnalyzer("shingles", { type: "regex" }, undefined, [
    { type: "lowercase" },
    { type: "shingle", max_shingle_size: 3 },
  ]);
  schema.addTextField("body");
  schema.addTextField("body_lm", true, true, true, true, "shingles");
  schema.addIntegerField("count");
  schema.setDefaultFields(["body"]);
  const index = await Index.create(null, schema);
  for (const [i, body] of bodies.entries()) {
    await index.putDocument(`doc${i}`, { body, body_lm: body });
  }
  await index.commit();
  return index;
}

// The texts of the suggestions, best first.
function texts(response) {
  return response.suggestions.map((s) => s.text);
}

// The score of each suggestion, by its text.
function scores(response) {
  return Object.fromEntries(response.suggestions.map((s) => [s.text, s.score]));
}

// The fields of the TypeScript interface `name`, which napi-rs writes from
// the Rust struct.
function declaredKeys(name) {
  const dts = readFileSync(new URL("../index.d.ts", import.meta.url), "utf8");
  const body = dts.match(new RegExp(`export interface ${name} \\{([\\s\\S]*?)\\n\\}`))[1];
  return [...body.matchAll(/^ {2}(\w+)\??:/gm)].map((m) => m[1]).sort();
}

describe("Index.suggestPhrase", () => {
  let index;
  beforeAll(async () => {
    // Elasticsearch's example.
    index = await shingleIndex("noble warriors", "nobel prize");
  });

  const suggest = (options = {}) =>
    index.suggestPhrase("body_lm", "noble prize", { ...EVERY_SUGGESTION, ...options });

  it("corrects a phrase by the next word", async () => {
    // The field of shingles holds the bigram "nobel prize", so "nobel"
    // wins over "noble", which the field holds too.
    const response = await index.suggestPhrase("body_lm", "noble prize", {
      suggestMode: "always",
      preTag: "<em>",
      postTag: "</em>",
    });
    expect(response.suggestions).toHaveLength(1);
    const [suggestion] = response.suggestions;
    expect(suggestion.text).toBe("nobel prize");
    expect(suggestion.highlighted).toBe("<em>nobel</em> prize");
    expect(suggestion.score).toBeGreaterThan(0);
    // Without the tags there is no highlight.
    expect(await index.suggestPhrase("body_lm", "noble prize", { suggestMode: "always" })).toEqual({
      suggestions: [{ text: "nobel prize", score: suggestion.score }],
    });
    // In the default mode both words are in the field, so neither gets
    // candidates; "nobl" is not, and gets "nobel" and "noble".
    expect(await index.suggestPhrase("body_lm", "noble prize")).toEqual({ suggestions: [] });
    expect(await index.suggestPhrase("body_lm", "noble prize", null)).toEqual({ suggestions: [] });
    expect(texts(await index.suggestPhrase("body_lm", "nobl prize"))).toEqual(["nobel prize", "noble prize"]);
  });

  it("declares every option", async () => {
    expect(Object.keys(OPTIONS).sort()).toEqual(declaredKeys("PhraseSuggestOptions"));
    expect(texts(await index.suggestPhrase("body_lm", "noble prize", OPTIONS))).toEqual(["nobel prize"]);
  });

  it("passes each setting to the engine", async () => {
    const every = await suggest();
    expect(texts(every)).toEqual(["nobel prize", "noble prize"]);
    // `confidence`, 1.0 by default, keeps only the suggestions that score
    // above the text as written.
    expect(texts(await suggest({ confidence: null }))).toEqual(["nobel prize"]);
    expect(texts(await suggest({ size: 1 }))).toEqual(["nobel prize"]);
    // Without the bigram, "noble" is the more likely word: by unigrams
    // only, or with a separator the field's shingles do not have.
    expect(texts(await suggest({ gramSize: 1 }))).toEqual(["noble prize", "nobel prize"]);
    expect(texts(await suggest({ separator: "_" }))).toEqual(["noble prize", "nobel prize"]);
    // A text of `tokenLimit` words or more gets no suggestion.
    expect(texts(await suggest({ tokenLimit: 2 }))).toEqual([]);
    // A word kept as written scores lower with a lower likelihood.
    expect(scores(await suggest({ realWordErrorLikelihood: 0.5 }))["noble prize"]).toBeLessThan(
      scores(every)["noble prize"],
    );
    // Each smoothing scores the n-grams the field lacks its own way;
    // stupid backoff with its default discount is the default.
    for (const smoothing of [
      { stupidBackoff: { discount: 0.3 } },
      { laplace: { alpha: 0.7 } },
      { linearInterpolation: { trigramLambda: 0.5, bigramLambda: 0.3, unigramLambda: 0.2 } },
    ]) {
      expect(scores(await suggest({ smoothing }))).not.toEqual(scores(every));
    }
    expect(await suggest({ smoothing: { stupidBackoff: {} } })).toEqual(every);
    expect(await suggest({ smoothing: { laplace: { alpha: null } } })).toEqual(
      await suggest({ smoothing: { laplace: { alpha: 0.5 } } }),
    );
    // A model set to null is left out, and so is the whole smoothing.
    expect(await suggest({ smoothing: { laplace: { alpha: 0.7 }, stupidBackoff: null } })).toEqual(
      await suggest({ smoothing: { laplace: { alpha: 0.7 } } }),
    );
    expect(await suggest({ smoothing: null })).toEqual(every);
    // Levenshtein divides the edits by the longer length.
    expect(scores(await suggest({ stringDistance: "levenshtein" }))["nobel prize"]).toBeLessThan(
      scores(every)["nobel prize"],
    );
    // The candidates' checker: each of these leaves "noble" no candidate.
    for (const settings of [
      { minPrefix: 4 },
      { minQueryLength: 6 },
      { maxQueryLength: 4, minQueryLength: 2 },
      { accuracy: 0.9 },
      { thresholdFrequency: 2 },
    ]) {
      expect(texts(await suggest(settings))).toEqual(["noble prize"]);
    }
  });

  // The other settings change nothing here; the engine checks each.
  it.each([
    ["size 0", { size: 0 }, /size must be 1 to 100, got 0/],
    ["gramSize 0", { gramSize: 0 }, /gram_size must be 1 or more, got 0/],
    [
      "realWordErrorLikelihood 0",
      { realWordErrorLikelihood: 0 },
      /real_word_error_likelihood must be finite and above 0/,
    ],
    ["a negative confidence", { confidence: -1 }, /confidence must be finite and at least 0/],
    ["maxErrors 0", { maxErrors: 0 }, /max_errors must be finite and above 0/],
    ["an empty separator", { separator: "" }, /separator must not be empty/],
    ["tokenLimit 0", { tokenLimit: 0 }, /token_limit must be 1 to 1000, got 0/],
    ["numSug 0", { numSug: 0 }, /num_sug must be 1 or more/],
    ["maxEdits 3", { maxEdits: 3 }, /max_edits/],
    ["maxInspections 0", { maxInspections: 0 }, /max_inspections must be 1 or more/],
    ["a fractional maxQueryFrequency past 1", { maxQueryFrequency: 1.5 }, /max_query_frequency of 1 or more/],
    ["an unknown mode", { suggestMode: "missing" }, /unknown suggest mode "missing"/],
    ["an unknown comparator", { comparator: "sort" }, /unknown comparator "sort"/],
    ["an unknown string distance", { stringDistance: "hamming" }, /unknown string distance "hamming"/],
    // Issue #2019: body_lm records no readings.
    ["readings on a field that records none", { readings: true }, /records no readings/],
  ])("passes %s to the engine, which refuses it", async (_label, settings, message) => {
    await expect(suggest(settings)).rejects.toThrow(message);
  });

  it.each([
    [
      "a smoothing that is not an object",
      { smoothing: "laplace" },
      "Index.suggestPhrase: smoothing must be an object, got a string",
    ],
    [
      "a smoothing of no model",
      { smoothing: {} },
      "Index.suggestPhrase: smoothing must have exactly one of `stupidBackoff`, `laplace` and `linearInterpolation`",
    ],
    [
      "a smoothing of two models",
      { smoothing: { laplace: {}, stupidBackoff: {} } },
      "Index.suggestPhrase: smoothing must have exactly one of `stupidBackoff`, `laplace` and `linearInterpolation`",
    ],
    [
      "an unknown model",
      { smoothing: { laplaces: {} } },
      "Index.suggestPhrase: unknown field `laplaces` in smoothing, expected one of `stupidBackoff`, `laplace`, `linearInterpolation`",
    ],
    [
      "a model that is not an object",
      { smoothing: { laplace: 0.5 } },
      "Index.suggestPhrase: smoothing.laplace must be an object, got a number",
    ],
    [
      "an unknown key of a model",
      { smoothing: { laplace: { beta: 1 } } },
      "Index.suggestPhrase: unknown field `beta` in smoothing.laplace, expected `alpha`",
    ],
    [
      "a number that is not a number",
      { smoothing: { laplace: { alpha: "0.5" } } },
      "Index.suggestPhrase: smoothing.laplace.alpha must be a number, got a string",
    ],
    [
      "a key of another model",
      { smoothing: { stupidBackoff: { alpha: 0.5 } } },
      "Index.suggestPhrase: unknown field `alpha` in smoothing.stupidBackoff, expected `discount`",
    ],
    [
      "a lambda left out",
      { smoothing: { linearInterpolation: { trigramLambda: 0.5, bigramLambda: 0.5 } } },
      "Index.suggestPhrase: smoothing.linearInterpolation.unigramLambda is required",
    ],
    [
      "a preTag without a postTag",
      { preTag: "<em>" },
      "Index.suggestPhrase: preTag and postTag must be set together",
    ],
    [
      "a postTag without a preTag",
      { postTag: "</em>" },
      "Index.suggestPhrase: preTag and postTag must be set together",
    ],
    ["an unknown option", { sise: 3 }, "Index.suggestPhrase: unknown field `sise`"],
    [
      "a negative count",
      { size: -1 },
      "Index.suggestPhrase: size must be an integer from 0 to 4294967295, got -1",
    ],
    [
      "a fractional count",
      { tokenLimit: 2.5 },
      "Index.suggestPhrase: tokenLimit must be an integer from 0 to 4294967295, got 2.5",
    ],
  ])("refuses %s", async (_label, options, message) => {
    await expect(index.suggestPhrase("body_lm", "noble prize", options)).rejects.toThrow(message);
  });

  // The engine checks each smoothing's values.
  it.each([
    ["a negative alpha", { laplace: { alpha: -1 } }, /alpha must be finite and above 0/],
    ["a discount of 0", { stupidBackoff: { discount: 0 } }, /discount must be finite and above 0/],
    [
      "lambdas that do not sum to 1",
      { linearInterpolation: { trigramLambda: 0.5, bigramLambda: 0.5, unigramLambda: 0.5 } },
      /the lambdas must sum to 1/,
    ],
  ])("passes %s to the engine, which refuses it", async (_label, smoothing, message) => {
    await expect(index.suggestPhrase("body_lm", "noble prize", { smoothing })).rejects.toThrow(message);
  });

  it("refuses a field that is not an indexed Text field", async () => {
    for (const [field, message] of [
      ["nope", /unknown field 'nope'/],
      ["_id", /holds the document ids/],
      ["count", /is not a Text field/],
    ]) {
      await expect(index.suggestPhrase(field, "noble prize")).rejects.toThrow(message);
    }
  });
});
