import test from "node:test";
import assert from "node:assert/strict";
import { aim } from "../src/aim.js";

test("goals emit only bounded forward and yaw commands, never passthrough targets", () => {
  assert.deepEqual(aim([0.6, 0], [0, 0], 0), { velocity: 0.1, turn: 0 });
  assert.equal(aim([0.6, 0.2], [0, 0], 0).turn, 0.12);
  assert.equal(aim([0.6, -0.2], [0, 0], 0).turn, -0.12);
  assert.ok(Math.abs(aim([-0.6, -0.01], [0, 0], Math.PI - 0.02).turn) < 0.12);
  assert.equal(aim([0.6, 0], [0.54, 0], 0).velocity, 0);
  assert.equal(aim([-0.6, 0], [0, 0], 0).velocity, 0);
});
