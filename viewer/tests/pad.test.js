import test from "node:test";
import assert from "node:assert/strict";
import { readPad } from "../src/pad.js";
test("standard controller requests velocity; release and disconnect request idle", () => {
  const pad = {
    mapping: "standard",
    connected: true,
    axes: [0, 0],
    buttons: [],
  };
  assert.equal(readPad([null, pad]), "idle");
  pad.axes = [-0.67, -0.8];
  assert.equal(readPad([pad]), "left");
  pad.axes = [0.82, -0.67];
  assert.equal(readPad([pad]), "right");
  pad.axes = [0.12, -0.71];
  assert.equal(readPad([pad]), "go");
  pad.axes = [1, 0];
  assert.equal(readPad([pad]), "idle");
  pad.buttons[12] = { pressed: true };
  pad.buttons[14] = { pressed: true };
  pad.axes = [0, 0];
  assert.equal(readPad([pad]), "left");
  pad.connected = false;
  assert.equal(readPad([pad]), "idle");
  assert.equal(readPad([]), "idle");
});
