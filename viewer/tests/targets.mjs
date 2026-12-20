// Run the actual WASM physics after a target click. Reaching and staying are separate.
import load from "@mujoco/mujoco";
import { readFileSync as read } from "node:fs";
import { Plant } from "../src/plant.js";
import { aim, radius } from "../src/aim.js";
import { feedback, commandActor } from "../src/drive.js";
const mj = await load();
const meta = {
  ...JSON.parse(read("public/lab.json")),
  ...JSON.parse(read("public/drive/drive.json")),
};
const p = new Plant(mj, read("public/robot.xml", "utf8"), meta);
const run = commandActor(
  meta,
  new Float32Array(read("public/drive/" + meta.asset).buffer),
);
for (const point of [
  [0.3, 0],
  [0.5, 0],
  [0.6, 0.12],
  [0.6, -0.12],
  [0.8, 0.25],
  [0.8, -0.25],
  [0.3, 0.25],
]) {
  p.reset();
  let h = new Float32Array(96),
    yaw = 0,
    stop = null,
    fall = null,
    best = Infinity,
    dist;
  for (let t = 0; t < 600; t++) {
    const cmd =
      stop === null ? aim(point, p.w.qpos, yaw) : { velocity: 0, turn: 0 };
    if (!cmd.velocity && stop === null) stop = t / 50;
    const obs = feedback(p, cmd.velocity, cmd.turn, yaw);
    const action = run(obs, h);
    h = action.slice(20);
    yaw += 0.02 * obs[99];
    p.advance(action, { gravity: 9.81, wind: 0, friction: 0.83 });
    if (p.fallen && fall === null) fall = (t + 1) / 50;
    dist = Math.hypot(p.w.qpos[0] - point[0], p.w.qpos[1] - point[1]);
    if (fall === null) best = Math.min(best, dist);
  }
  console.log(
    JSON.stringify({
      point,
      stop,
      fall,
      best,
      dist,
      pass: stop !== null && stop <= 10 && fall === null && dist <= radius,
    }),
  );
}
p.dispose();
