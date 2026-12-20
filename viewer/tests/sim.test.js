import test from "node:test";
import assert from "node:assert/strict";
import load from "@mujoco/mujoco";
import { readFileSync as read } from "node:fs";
import { Plant } from "../src/plant.js";
import { cpuActor } from "../src/policy.js";
const mj = await load(),
  meta = JSON.parse(read("public/lab.json")),
  w = new Plant(mj, read("public/robot.xml", "utf8"), meta),
  clip = new Float32Array(read("public/assets/08_04.bin").buffer);
const actor = (n) =>
  cpuActor(meta, new Float32Array(read(`public/assets/actor${n}.bin`).buffer));
const settings = { wind: 0, gravity: 9.81, friction: 0.83 };
function roll(n, params = {}, shot) {
  w.reset();
  const policy = actor(n);
  let h = new Float32Array(64);
  for (let i = 0; i < 201; i++) {
    if (i === 15 && shot) w.disturbance(shot, 9.81);
    let res = policy(w.observation(clip), h);
    h = res.subarray(20);
    w.advance(res, { ...settings, ...params });
    if (w.fallen) break;
  }
  return w.frame();
}
test("TorchScript fixed-input parity, including memory", () => {
  let h = new Float32Array(64);
  const infer = actor(250);
  for (let [x, y] of JSON.parse(read("tests/vectors.json"))) {
    const a = infer(x, h);
    assert.ok(Math.max(...a.map((v, i) => Math.abs(v - y[i]))) < 0.00001);
    h = a.slice(20);
  }
});
test("closed loop 250M, 225M and 25M", () => {
  for (let n of [250, 225, 25]) {
    const f = roll(n);
    if (n === 25) {
      assert.ok(f.fallen && f.time < 1.2);
    } else {
      assert.equal(f.tick, 201);
      assert.equal(f.fallen, false);
      assert.ok(Math.abs(f.distance - (n === 250 ? 406.11 : 459.45)) < 2);
      assert.equal(f.contacts, 0);
    }
  }
});
test("only the reference wraps, including phase; physical feedback stays live", () => {
  w.reset();
  const first = w.observation(clip);
  const infer = actor(25);
  let h = new Float32Array(64),
    sawFall = false;
  const length = clip.length / 197;
  for (let i = 0; i < length * 2; i++) {
    const a = infer(w.observation(clip), h);
    h = a.slice(20);
    w.advance(a, settings);
    sawFall ||= w.fallen;
    if (w.tick % length === 0) {
      const x = w.observation(clip);
      assert.ok(
        x.slice(0, 184).every((v, j) => v === first[j]),
        "motion input should wrap",
      );
      assert.deepEqual(x.slice(282), first.slice(282));
      assert.notDeepEqual(x.slice(184, 282), first.slice(184, 282));
    }
  }
  assert.ok(sawFall);
  assert.equal(w.tick, length * 2);
  assert.equal(w.w.data.time.toFixed(2), (length * 0.04).toFixed(2));
});
test("external forces and settings change the trajectory", () => {
  const a = roll(250);
  for (const p of [{ wind: 0.5 }, { gravity: 3.72 }, { friction: 0.03 }]) {
    let b = roll(250, p);
    assert.notEqual(a.distance, b.distance);
  }
  let c = roll(250, {}, { kind: "push", direction: [0, 1, 0], impulse: 0.14 });
  assert.notEqual(a.lateral, c.lateral);
  const d = roll(
    250,
    {},
    { kind: "ball", point: [0, 0, 0.22], direction: [0, 1, 0], impulse: 0.1 },
  );
  assert.ok(d.hits > 0);
  assert.equal(roll(250).distance, a.distance);
});
test("feedback uses the original four-corner sole ordering", () => {
  w.reset();
  const infer = actor(250),
    cmd = infer(w.observation(clip), new Float32Array(64));
  w.advance(cmd, settings);
  const pressure = w.observation(clip).slice(273, 281);
  const ref = [0.34674075, 1.1066321, 0, 0, 0.44021982, 0, 0.625644, 0];
  for (let i = 0; i < 8; i++) assert.ok(Math.abs(pressure[i] - ref[i]) < 0.001);
});
test("longer references play in full before wrapping", () => {
  const bank = JSON.parse(read("../training/qa/walk32.json"));
  for (const row of bank.clips) {
    assert.equal(
      meta.clips.find((c) => c.id === row.clip).ticks,
      row.frames - 1,
      row.clip,
    );
  }
});
test("all public weights and requests are complete", () => {
  assert.equal(meta.checkpoints.length, 10);
  for (const n of meta.checkpoints) {
    const a = actor(n);
    w.reset();
    assert.ok(
      a(w.observation(clip), new Float32Array(64)).every(Number.isFinite),
    );
  }
  for (const c of meta.clips) {
    const buf = read(`public/assets/${c.id}.bin`);
    assert.equal(buf.length, c.ticks * 197 * 4);
    assert.ok(
      new Float32Array(buf.buffer, buf.byteOffset, c.ticks * 197).every(
        Number.isFinite,
      ),
    );
  }
});
