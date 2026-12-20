import test from "node:test";
import assert from "node:assert/strict";
import load from "@mujoco/mujoco";
import { readFileSync as read } from "node:fs";
import { Plant } from "../src/plant.js";
import { feedback } from "../src/drive.js";
const mj = await load();
const meta = JSON.parse(read("public/lab.json"));
const make = () =>
  new Plant(mj, read("public/robot.xml", "utf8"), { ...meta, drive: true });
test("rotating an upright robot 90 degrees does not count as a fall", () => {
  const p = make();
  for (const [axis, fall] of [
    [6, false],
    [4, true],
  ]) {
    p.reset();
    p.w.qpos[3] = p.w.qpos[axis] = Math.SQRT1_2;
    p.w.qpos[2] = 0.22;
    p.advance(meta.neutral, { gravity: 9.81, wind: 0, friction: 0.83 });
    assert.equal(p.fallen, fall);
  }
  p.dispose();
});

test("heading is a wrapped error from the IMU, not the real pose or a time index", () => {
  const p = make();
  const a = Math.PI - 0.02;
  p.att.set([Math.cos(a / 2), 0, 0, Math.sin(a / 2)]);
  const x = feedback(p, 0.1, 0.12, -Math.PI + 0.03);
  assert.equal(x.length, 101);
  assert.ok(Math.abs(x[100] - 0.05) < 1e-6);
  assert.equal(feedback(p, 0.1, 0.12).length, 100);
  p.dispose();
});
