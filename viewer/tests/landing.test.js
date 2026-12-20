import test from "node:test";
import assert from "node:assert/strict";
import { handoff, confidence } from "../src/landing.js";
import { readFileSync as read } from "node:fs";
test("idle cannot start a walk, and a pending release has a hard deadline", () => {
  const p = { limit: 16, threshold: 0.8, w: [], v: [], b: [], c: -10 };
  const o = new Float32Array(101);
  assert.equal(handoff(o, -1, p), -1);
  o[97] = 1;
  let age = handoff(o, -1, p);
  assert.equal(age, 0);
  for (let i = 0; i < 16; i++) {
    o[97] = 0;
    age = handoff(o, age, p);
    assert.equal(age, i + 1);
    assert.equal(o[97], 1);
  }
  o[97] = 0;
  assert.equal(handoff(o, age, p), -1);
  assert.equal(o[97], 0);
  assert.equal(handoff(o, 0, p, true), -1);
  assert.equal(o[97], 0);
  p.c = 10;
  assert.equal(handoff(o, 0, p), -1);
  assert.equal(o[97], 0);
});
test("pending release never overrides independent steering, lateral or reverse input", () => {
  const p = { limit: 16, threshold: 0.8, w: [], v: [], b: [], c: -10 };
  for (const cmd of [
    [0, 0, 0.4],
    [0, -0.6, 0],
    [-0.65, 0, 0],
  ]) {
    const o = new Float32Array(101);
    o.set(cmd, 97);
    const before = o.slice();
    assert.equal(handoff(o, 2, p), -1);
    assert.deepEqual(o, before);
  }
});
test("Storm brake matches native scores and asset", () => {
  const p = JSON.parse(read("public/drive/storm-brake.json"));
  assert.equal(p.actor, JSON.parse(read("public/drive/storm.json")).asset);
  for (const [x, y] of JSON.parse(read("tests/storm-brake-vectors.json")))
    assert.ok(Math.abs(confidence(x, p) - y) < 1e-5);
});
test("release probabilities match training implementation", () => {
  const p = JSON.parse(read("public/drive/landing.json"));
  const vectors = JSON.parse(read("tests/landing-vectors.json"));
  for (const [x, y] of vectors)
    assert.ok(Math.abs(confidence(x, p) - y) < 1e-5);
});
