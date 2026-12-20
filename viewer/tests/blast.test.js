import assert from "node:assert/strict";
import test from "node:test";
import load from "@mujoco/mujoco";
import { readFileSync as read } from "node:fs";
import { Plant } from "../src/plant.js";
const mj = await load(),
  meta = JSON.parse(read("public/lab.json"));
const opt = { gravity: 9.81, wind: 0, friction: 0.83 };
test("blast is bounded, runs on simulation ticks, and reset clears all effects", () => {
  const p = new Plant(mj, read("public/robot.xml", "utf8"), meta);
  for (let i = 0; i < 10; i++) p.advance(meta.neutral, opt);
  const start = p.w.qpos.slice();
  const fire = () =>
    p.disturbance({ kind: "blast", direction: [0, 1, 0] }, 9.81);
  fire();
  fire();
  assert.deepEqual(p.w.qpos, start);
  assert.equal(p.frame().blast.age, 0);
  let moved = 0,
    hit = false;
  for (let i = 0; i < 120; i++) {
    p.advance(meta.neutral, opt);
    moved = Math.max(moved, Math.abs(p.w.qpos[1] - start[1]));
    hit ||= p.fallen;
    if (i === 6) assert.ok(moved < 0.005);
  }
  assert.equal(p.frame().blast, null);
  assert.ok(moved > 0.12 && hit);
  assert.equal(p.tick, 130);
  fire();
  p.reset();
  assert.equal(p.frame().blast, null);
  assert.equal(p.tick, 0);
  assert.equal(p.pushes.length, 0);
  p.dispose();
});
