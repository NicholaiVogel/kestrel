import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync as read, existsSync } from "node:fs";
import { commandActor } from "../src/drive.js";
const file = "public/drive/drive.json";
test(
  "command policy: CPU and Torch agree across intermittent velocity inputs",
  { skip: !existsSync(file) },
  () => {
    const meta = JSON.parse(read(file));
    const b = read("public/drive/" + meta.asset);
    const infer = commandActor(
      meta,
      new Float32Array(b.buffer, b.byteOffset, b.length / 4),
    );
    let h = new Float32Array(96);
    for (const [inp, ref] of JSON.parse(read("public/drive/vectors.json"))) {
      const y = infer(Float32Array.from(inp), h);
      assert.equal(y.length, 116);
      assert.ok(Math.max(...y.map((v, i) => Math.abs(v - ref[i]))) < 1e-5);
      h = y.slice(20);
    }
  },
);
