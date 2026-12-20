import assert from "node:assert/strict";
import test from "node:test";
import load from "@mujoco/mujoco";
import { readFileSync as read } from "node:fs";
import { Plant } from "../src/plant.js";
import { outage, channels } from "../src/outage.js";
const mj = await load(),
  meta = JSON.parse(read("public/lab.json"));
const opts = { gravity: 9.81, wind: 0, friction: 0.83 };
test("fallible drive: onset, second channel, no duplicates, deterministic restoration", () => {
  assert.equal(channels.length, 20);
  assert.deepEqual(outage("off", 1, 0), []);
  assert.deepEqual(outage("3", 0, 6), [3]);
  assert.deepEqual(outage("3", 6, 6), []);
  assert.deepEqual(outage("3", 600, -1), [3]);
  const a = Array.from({ length: 800 }, (_, i) => outage("two", i, 6));
  assert.deepEqual(
    a,
    Array.from({ length: 800 }, (_, i) => outage("two", i, 6)),
  );
  assert.ok(a.some((v) => v.length === 2) && a.some((v) => !v.length));
  for (const v of a) assert.equal(new Set(v).size, v.length);
});
test("loss of torque is not locking, holding a command or removing mass", () => {
  const p = new Plant(mj, read("public/robot.xml", "utf8"), meta);
  const q = p.joints[1][0];
  const target = meta.neutral.slice();
  target[1] += 0.22;
  for (let t = 0; t < 6; t++) p.advance(target, opts);
  const before = p.heat[1],
    angle = p.w.qpos[q];
  assert.ok(before > 0);
  for (let t = 0; t < 6; t++) {
    p.advance(target, { ...opts, disabled: [1, 3] });
    assert.equal(p.w.ctrl[1], 0);
    assert.equal(p.w.ctrl[3], 0);
  }
  assert.ok(p.heat[1] < before);
  assert.notEqual(angle, p.w.qpos[q]);
  assert.notEqual(p.w.ctrl[2], 0);
  p.advance(target, opts);
  assert.notEqual(p.w.ctrl[1], 0);
  p.reset();
  assert.equal(p.tick, 0);
  p.dispose();
});
