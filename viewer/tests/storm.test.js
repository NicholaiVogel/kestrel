import test from "node:test";
import assert from "node:assert/strict";
import { keys, padAxes, stress } from "../src/storm.js";
import { feedback } from "../src/drive.js";
test("independent translation and rotation, including opposing keys", () => {
  const cmds = new Set();
  for (let n = 0; n < 64; n++) {
    const held = new Set(
      ["W", "S", "A", "D", "Q", "E"].flatMap((k, i) =>
        n & (1 << i) ? ["Key" + k] : [],
      ),
    );
    cmds.add(JSON.stringify(keys(held)));
  }
  assert.equal(cmds.size, 27);
  assert.deepEqual(keys(new Set(["KeyQ"])), {
    velocity: 0,
    side: 0,
    turn: 0.4,
  });
  assert.deepEqual(keys(new Set(["KeyS", "KeyD", "KeyE"])), {
    velocity: -0.065,
    side: -0.06,
    turn: -0.4,
  });
  assert.deepEqual(
    padAxes([
      { connected: true, mapping: "standard", axes: [-0.9, 0, 1], buttons: [] },
    ]),
    { velocity: 0, side: 0.06, turn: -0.4 },
  );
  assert.equal(padAxes([]), null);
});
test("ice patches, gusts, and key reversals are repeatable in simulation time", () => {
  const play = () => Array.from({ length: 400 }, (_, i) => stress(i, "mixed"));
  const a = play();
  assert.deepEqual(a, play());
  assert.ok(a.some((f) => f.friction === 0.04));
  assert.ok(a.some((f) => f.friction > 1));
  assert.ok(a.every((f) => Math.hypot(f.wind, f.fx) > 0));
  assert.ok(a.some((f) => f.turn < 0) && a.some((f) => f.turn > 0));
  assert.equal(stress(33, "manual"), null);
  const combos = new Set(a.map((c) => [c.velocity, c.side, c.turn].join()));
  assert.equal(combos.size, 27);
  const manual = stress(110, "weather", { velocity: 0, side: -0.06, turn: 0 });
  assert.equal(manual.friction, 0.04);
  assert.equal(manual.side, -0.06);
  assert.equal(manual.velocity, 0);
});
test("lateral signal reaches the observation", () => {
  let p = {
    w: { qpos: [], qvel: [] },
    heat: new Float32Array(20),
    target: new Float32Array(20),
    joints: Array(20).fill([0, 0]),
    meta: { neutral: new Float32Array(20) },
    att: [1, 0, 0, 0],
    rates: [0, 0, 0],
    acc: [0, 0, 0],
    pressure: new Float32Array(8),
  };
  p.w.qpos = [0];
  p.w.qvel = [0];
  assert.ok(Math.abs(feedback(p, 0, 0.4, 0, -0.06)[98] + 0.6) < 1e-6);
});
