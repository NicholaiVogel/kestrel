import test from "node:test";
import assert from "node:assert/strict";
import { hunt } from "../src/hunt.js";
test("opponent waits for weight transfer, attacks once, escalates only on survival", () => {
  const p = {
    w: { qpos: [0, 0, 0, 1, 0, 0, 0], qvel: [0, 0.1, 0] },
    loads: [3, 3],
    fallen: false,
  };
  const idle = hunt(50, p, null);
  assert.equal(idle.attack, 0);
  p.loads = [6, 0];
  let a = hunt(51, p, idle);
  assert.equal(a.attack, 1);
  assert.ok(a.wind > 0);
  assert.deepEqual(a, hunt(51, p, idle));
  a = hunt(56, p, a);
  assert.equal(a.wind, 0);
  assert.equal(a.attack, 1);
  p.loads = [0, 6];
  p.w.qvel[1] = -0.1;
  a = hunt(105, p, a);
  assert.equal(a.attack, 2);
  assert.ok(a.wind < 0);
  assert.ok(a.friction < 0.83);
  p.fallen = true;
  const end = hunt(106, p, a);
  assert.equal(end.wind, 0);
  assert.equal(end.attack, 2);
  assert.equal(hunt(0, p, null).attack, 0);
});
