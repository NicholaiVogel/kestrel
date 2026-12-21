import load from "@mujoco/mujoco";
import wasm from "@mujoco/mujoco/mujoco.wasm?url";
import { commandActor, feedback } from "./drive.js";
import { cpuActor } from "./policy.js";
import { handoff } from "./landing.js";
import { stress } from "./storm.js";
import { aim } from "./aim.js";
import { Plant } from "./plant.js";
import { createGpu } from "./gpu.js";

import { channels, outage } from "./outage.js";
let cutStart = 0,
  disabled = [];
let plant,
  meta,
  gpu,
  backend,
  clip,
  infer,
  weights,
  clipStart = 0,
  epoch = 0,
  sequence = 0;
const cache = new Map();
let timer,
  activeGpu,
  targetYaw = 0,
  velocity = 0,
  releaseAge = -1,
  releaseEpoch = 0,
  parked = null;
import { hunt } from "./hunt.js";
let trialStart = 0,
  attackState = null,
  scenarioId = 0;
function trial() {
  if (meta.omni && settings.scenario === "hunt")
    return hunt(plant.tick - trialStart, plant, attackState);
  return meta.storm || meta.omni
    ? stress(plant.tick - trialStart, settings.scenario, {
        velocity,
        side: settings.side || 0,
        turn: settings.turn || 0,
      })
    : null;
}
function request() {
  const g = settings.goal;
  if (!g)
    return (
      trial() || {
        velocity,
        side: settings.side || 0,
        turn: settings.turn || 0,
      }
    );
  if (parked === g.id) return { velocity: 0, turn: 0 };
  if (meta.one) {
    const [w, x, y, z] = plant.att;
    return aim(
      g.point,
      plant.w.qpos,
      Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
    );
  }
  return aim(g.point, plant.w.qpos, targetYaw);
}
function sense(command = request()) {
  return meta.drive
    ? feedback(
        plant,
        command.velocity,
        command.turn,
        meta.course ? targetYaw : undefined,
        command.side || 0,
      )
    : plant.observation(clip, clipStart);
}
let running = false,
  busy = false,
  mem = new Float32Array(64),
  speed = 1,
  due = 0,
  stepOnce = false,
  settings = {},
  backendInfo = "";
const send = (type, payload = {}) => postMessage({ type, epoch, ...payload });
function frame() {
  const data = plant.frame();
  if (settings.outage && settings.outage !== "off")
    data.outageText = disabled.length
      ? "Off: " + disabled.map((j) => channels[j]).join(" + ")
      : plant.tick <= cutStart
        ? "Armed"
        : "All powered";
  if (meta.drive) {
    const cmd = request();
    data.command = cmd.velocity;
    if (meta.storm || meta.omni) {
      data.side = cmd.side || 0;
      data.trial = trial();
    }
    data.braking = releaseAge > 0;
    data.turn = cmd.turn;
    if (settings.goal) data.goal = settings.goal.id;
    data.referenceTick = 0;
  } else data.referenceTick = (plant.tick - clipStart) % (clip.length / 197);
  send("frame", { data, backend, info: backendInfo });
}
async function binary(url) {
  if (!cache.has(url)) {
    const res = await fetch(url);
    if (!res.ok) throw Error("Could not load " + url);
    cache.set(url, new Float32Array(await res.arrayBuffer()));
  }
  return cache.get(url);
}
function stop() {
  clearTimeout(timer);
  running = false;
  stepOnce = false;
  sequence++;
}
function reset() {
  stop();
  plant.reset();
  cutStart = 0;
  disabled = [];
  attackState = null;
  scenarioId++;
  trialStart = 0;
  targetYaw = 0;
  releaseAge = -1;
  parked = null;
  clipStart = 0;
  mem.fill(0);
  frame();
}
function start(single = false) {
  clearTimeout(timer);
  running = true;
  stepOnce = single;
  due = performance.now();
  pump();
}
async function pump() {
  if (busy || !running) return;
  busy = true;
  const s = sequence;
  try {
    const cmd = request(),
      goal = settings.goal;
    const obs = sense(cmd);
    const ticket = releaseEpoch,
      scenarioTicket = scenarioId;
    const age = meta.one
      ? -1
      : handoff(obs, releaseAge, meta.brake, plant.fallen);
    let action;
    if (backend !== "CPU") {
      try {
        activeGpu = gpu.run(obs, mem);
        action = await activeGpu;
      } catch (err) {
        if (sequence !== s) return;
        console.warn(err);
        backend = "CPU";
        gpu?.destroy();
        gpu = null;
        action = infer(obs, mem);
      }
    } else action = infer(obs, mem);
    if (s !== sequence || !running) return;
    if (!action.every(Number.isFinite)) throw Error("Non-finite motor output");
    mem.set(action.subarray(20));
    disabled = outage(
      settings.outage,
      plant.tick - cutStart,
      settings.duration,
    );
    plant.advance(action, {
      ...settings,
      ...(meta.storm || meta.omni ? cmd : {}),
      disabled,
    });
    if (scenarioTicket === scenarioId && cmd.attack !== undefined)
      attackState = cmd;
    if (ticket === releaseEpoch) releaseAge = plant.fallen ? -1 : age;
    // Commit only the command actually consumed, never a cancelled GPU readback.
    if (meta.course) targetYaw += 0.02 * obs[99];
    if (goal && !cmd.velocity) parked = goal.id;
    frame();
    if (stepOnce) running = false;
    due = Math.max(performance.now(), due + 20 / speed);
  } catch (err) {
    running = false;
    send("error", { message: String(err) });
  } finally {
    activeGpu = null;
    busy = false;
    if (running) timer = setTimeout(pump, Math.max(0, due - performance.now()));
  }
}
let boot;
async function setup(config) {
  meta = config.meta;
  if (meta.drive && !meta.one) mem = new Float32Array(96);
  const [mj, xml] = await Promise.all([
    load({ locateFile: () => wasm }),
    fetch(config.base + "robot.xml").then((r) => r.text()),
  ]);
  plant = new Plant(mj, xml, meta);
}
async function configure(config) {
  stop();
  epoch = config.epoch;
  const ticket = epoch;
  if (activeGpu) await activeGpu.catch(() => {});
  boot ??= setup(config);
  await boot;
  if (ticket !== epoch) return;
  const [params, motion] = meta.drive
    ? [await binary(config.base + "drive/" + meta.asset), null]
    : await Promise.all([
        binary(config.base + `assets/actor${config.checkpoint}.bin`),
        binary(config.base + `assets/${config.clip}.bin`),
      ]);
  if (ticket !== epoch) return;
  if (!meta.drive) {
    const c = meta.clips.find((r) => r.id === config.clip);
    if (motion.length !== 197 * c.ticks) throw Error("Motion size mismatch");
  }
  // Keep the physical world intact. Only a different actor needs fresh memory.
  if (weights !== params) mem.fill(0);
  if (clip !== motion) clipStart = plant.tick;
  weights = params;
  clip = motion;
  infer =
    meta.drive && !meta.one
      ? commandActor(meta, weights)
      : cpuActor(meta, weights);
  velocity = config.settings.velocity || 0;
  backend = "CPU";
  backendInfo = "";
  if (config.gpu) {
    try {
      const candidate = gpu ?? (await createGpu(meta));
      if (ticket !== epoch) {
        if (candidate !== gpu) candidate.destroy();
        return;
      }
      gpu = candidate;
      gpu.load(weights);
      const zero = new Float32Array(mem.length);
      const x = sense();
      const a = await gpu.run(x, zero);
      if (ticket !== epoch) return;
      const b = infer(x, zero);
      const error = Math.max(...a.map((v, i) => Math.abs(v - b[i])));
      if (!(error < 0.0001)) throw Error("WebGPU check failed");
      backend = gpu.backend;
      backendInfo = gpu.info || "";
    } catch (err) {
      if (ticket !== epoch) return;
      gpu?.destroy();
      gpu = null;
      console.warn("CPU fallback:", err);
    }
  }
  if (ticket !== epoch) return;
  settings = config.settings;
  speed = config.speed;
  frame();
  send("ready", { backend, info: backendInfo });
}
let queue = Promise.resolve();
onmessage = ({ data: d }) => {
  if (d.type === "configure") {
    stop();
    epoch = d.epoch;
    queue = queue
      .then(() => d.epoch === epoch && configure(d))
      .catch((err) => {
        if (d.epoch === epoch) send("error", { message: String(err) });
      });
    return;
  }
  if (!plant || epoch !== d.epoch) return;
  switch (d.type) {
    case "cancelRelease":
      releaseEpoch++;
      releaseAge = -1;
      break;
    case "settings":
      if (d.settings.scenario !== settings.scenario) {
        trialStart = plant.tick;
        attackState = null;
        scenarioId++;
      }
      if (
        d.settings.outage !== settings.outage ||
        d.settings.duration !== settings.duration
      ) {
        cutStart = plant.tick;
        disabled = [];
      }
      settings = d.settings;
      velocity = d.settings.velocity || 0;
      speed = d.speed;
      break;
    case "stop":
      stop();
      break;
    case "reset":
      reset();
      break;
    case "play":
      start();
      break;
    case "step":
      start(true);
      break;
    case "disturb":
      plant.disturbance(d.value, settings.gravity);
      break;
  }
};
