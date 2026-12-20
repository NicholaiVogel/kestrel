// Nominal single-world replay in the shipped WASM simulator. No scripted poses.
import load from "@mujoco/mujoco";
import { readFileSync as read } from "node:fs";
import { Plant } from "../src/plant.js";
import { keys } from "../src/storm.js";
import { hunt } from "../src/hunt.js";
import { feedback, commandActor } from "../src/drive.js";
import assert from "node:assert/strict";
const mj = await load(),
  meta = {
    ...JSON.parse(read("public/lab.json")),
    ...JSON.parse(read("public/drive/omni.json")),
  };
const plant = new Plant(mj, read("public/robot.xml", "utf8"), meta);
const blob = read("public/drive/" + meta.asset);
const run = commandActor(
  meta,
  new Float32Array(blob.buffer, blob.byteOffset, blob.length / 4),
);
for (const task of [
  "W",
  "S",
  "A",
  "D",
  "Q",
  "E",
  "WQ",
  "WE",
  "WAQ",
  "N",
  "Hunt",
]) {
  plant.reset();
  let mem = new Float32Array(96),
    target = 0,
    fall = null,
    height = 0,
    attack = null,
    prev = 0,
    yaw = 0;
  const request = keys(
    new Set([...(task === "N" ? "W" : task)].map((k) => "Key" + k)),
  );
  for (let i = 0; i < 400; i++) {
    if (task === "N" && i === 37)
      plant.disturbance(
        { kind: "blast", direction: [0.7739572992, 0.6332377903, 0] },
        9.81,
      );
    if (task === "Hunt") attack = hunt(i, plant, attack);
    const cmd = attack || request;
    const obs = feedback(plant, cmd.velocity, cmd.turn, target, cmd.side);
    const y = run(obs, mem);
    assert.ok(y.every(Number.isFinite));
    mem = y.slice(20);
    target += 0.02 * obs[99];
    plant.advance(y, { gravity: 9.81, wind: 0, friction: 0.83, ...attack });
    const [, , , w, a, b, c] = plant.w.qpos;
    const angle = Math.atan2(2 * (w * c + a * b), 1 - 2 * (b * b + c * c));
    yaw += Math.atan2(Math.sin(angle - prev), Math.cos(angle - prev));
    prev = angle;
    if (plant.fallen && fall === null) fall = (i + 1) / 50;
    height = Math.max(height, plant.w.qpos[2]);
  }
  const [x, y] = plant.w.qpos;
  assert.equal(plant.tick, 400);
  if (task === "N") assert.ok(fall !== null && fall > 1.08 && height > 0.2);
  if (task === "Hunt") assert.ok(attack.attack >= 1);
  console.log(
    JSON.stringify({
      task,
      fall,
      x_mm: Math.round(x * 1000),
      y_mm: Math.round(y * 1000),
      height_mm: Math.round(height * 1000),
      yaw_deg: Math.round((yaw * 180) / Math.PI),
      attacks: attack?.attack,
    }),
  );
}
plant.dispose();
