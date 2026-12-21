import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync as read } from "node:fs";
import { createHash } from "node:crypto";
import { cpuActor } from "../src/policy.js";
import { commandActor } from "../src/drive.js";
for (const [manifest, vectors] of [
  ["one", "one-vectors"],
  ["ladder", "ladder-vectors"],
  ["drive", "vectors"],
  ["arc", "arc-vectors"],
  ["course05", "course05-vectors"],
  ["storm", "storm-vectors"],
  ["omni", "omni-vectors"],
  ["fuse", "fuse-vectors"],
  ["storm192", "storm192-vectors"],
]) {
  const file = `public/drive/${manifest}.json`;
  test(`${manifest}: CPU and Torch agree across intermittent velocity inputs`, () => {
    const meta = JSON.parse(read(file));
    const b = read("public/drive/" + meta.asset);
    assert.equal(
      meta.asset,
      `command-${createHash("sha256").update(b).digest("hex").slice(0, 12)}.bin`,
    );
    const infer = (meta.one ? cpuActor : commandActor)(
      meta,
      new Float32Array(b.buffer, b.byteOffset, b.length / 4),
    );
    let h = new Float32Array(meta.one ? 64 : 96);
    for (const [inp, ref] of JSON.parse(read(`public/drive/${vectors}.json`))) {
      const y = infer(Float32Array.from(inp), h);
      assert.equal(y.length, meta.one ? 84 : 116);
      assert.ok(Math.max(...y.map((v, i) => Math.abs(v - ref[i]))) < 1e-5);
      h = y.slice(20);
    }
  });
}
