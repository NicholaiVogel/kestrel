import { readFileSync } from "node:fs";
import { cpuActor } from "../src/policy.js";
import { Plant } from "../src/plant.js";
import load from "@mujoco/mujoco";
const mj = await load();
const meta = JSON.parse(readFileSync("public/lab.json"));
const plant = new Plant(mj, readFileSync("public/robot.xml", "utf8"), meta);
function data(name) {
  const b = readFileSync(`public/assets/${name}.bin`);
  return new Float32Array(b.buffer, b.byteOffset, b.length / 4);
}
for (const checkpoint of meta.checkpoints) {
  const policy = cpuActor(meta, data("actor" + checkpoint));
  const results = [];
  for (const c of meta.clips) {
    const clip = data(c.id);
    let mem = new Float32Array(64);
    plant.reset();
    while (!plant.fallen && plant.tick < c.ticks) {
      const y = policy(plant.observation(clip), mem);
      mem = y.subarray(20);
      plant.advance(y, { gravity: 9.81, friction: 0.83, wind: 0 });
    }
    const f = plant.frame();
    if (!Number.isFinite(f.distance)) throw Error(c.id);
    results.push([c.id, f.time, f.distance, f.lateral, f.fallen, f.contacts]);
  }
  console.log(JSON.stringify({ checkpoint, results }));
}
plant.dispose();
