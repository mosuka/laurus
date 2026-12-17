// Tests for `Schema.addTextField`'s `readings` (Issue #2019).
//
// The option records how a text field's terms are read, so that spell
// correction can suggest the terms that read as a typed word does. It used
// to be fixed to `false` in the binding; the persisted `schema.toml` shows
// what reached the index. The parameter comes last, after
// `highlightOffsets`, so earlier positional callers keep working.

import { describe, it, expect } from "vitest";
import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Index, Schema } from "../index.js";

async function schemaToml(...args) {
  const dir = mkdtempSync(join(tmpdir(), "laurus-readings-"));
  const schema = new Schema();
  schema.addTextField("body", ...args);
  await Index.create(dir, schema);
  return readFileSync(join(dir, "schema.toml"), "utf8");
}

describe("Schema.addTextField readings (#2019)", () => {
  it("reaches the index schema as true or false", async () => {
    const on = await schemaToml(
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      true,
    );
    expect(on).toContain("readings = true");

    const off = await schemaToml(
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      false,
    );
    expect(off).toContain("readings = false");
  });

  it("defaults to false", async () => {
    const toml = await schemaToml();
    expect(toml).toContain("readings = false");
    expect(toml).not.toContain("readings = true");
  });
});
