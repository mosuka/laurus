// Tests for `Schema.addTextField`'s `highlightOffsets` (Issue #1879).
//
// The option stores a text field's tokens for highlighting (Issue #596).
// It used to be fixed to `false` in the binding; the persisted
// `schema.toml` shows what reached the index. The parameter comes last,
// after `positionIncrementGap`, so earlier positional callers keep working.

import { describe, it, expect } from "vitest";
import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Index, Schema } from "../index.js";

async function schemaToml(...args) {
  const dir = mkdtempSync(join(tmpdir(), "laurus-highlight-offsets-"));
  const schema = new Schema();
  schema.addTextField("body", ...args);
  await Index.create(dir, schema);
  return readFileSync(join(dir, "schema.toml"), "utf8");
}

describe("Schema.addTextField highlightOffsets (#1879)", () => {
  it("reaches the index schema as true or false", async () => {
    const on = await schemaToml(
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      true,
    );
    expect(on).toContain("highlight_offsets = true");

    const off = await schemaToml(
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      false,
    );
    expect(off).toContain("highlight_offsets = false");
  });

  it("defaults to false", async () => {
    const toml = await schemaToml();
    expect(toml).toContain("highlight_offsets = false");
    expect(toml).not.toContain("highlight_offsets = true");
  });
});
