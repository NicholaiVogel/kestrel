import { scene } from "./scene.js";
import { createUI } from "./ui.js";
import { readPad } from "./pad.js";

const drive = new URLSearchParams(location.search).get("drive") === "1";
import { codes, keys, padAxes } from "./storm.js";
const ladder =
  drive && new URLSearchParams(location.search).get("model") === "11";
const one =
  ladder ||
  (drive && new URLSearchParams(location.search).get("model") === "10");
const fuse =
  drive && new URLSearchParams(location.search).get("model") === "09";
const omni =
  one ||
  fuse ||
  (drive && new URLSearchParams(location.search).get("model") === "08");
const storm =
  omni || (drive && new URLSearchParams(location.search).get("model") === "07");
const bindings = storm ? codes : ["KeyW", "KeyA", "KeyD"];
let sprint = false;
const held = new Set();
let pad = "idle",
  goal = null,
  nextGoal = 0,
  moving = false,
  rotation = 0;
function setGoal(point) {
  goal = point ? { id: ++nextGoal, point } : null;
  moving = !!goal;
  rotation = 0;
  world?.marker(point);
  if (ready) send("settings", { settings: settings(), speed: state.speed });
  refresh();
}
function input() {
  if (storm) {
    if (held.size) {
      const command = keys(held);
      if (one && sprint) {
        command.velocity *= 2.2;
        command.side *= 2.2;
      }
      return command;
    }
    if (pad !== "idle") return pad;
    const presets = {
      go: ["W"],
      left: ["W", "Q"],
      right: ["W", "E"],
      strafeL: ["A"],
      strafeR: ["D"],
      pivotL: ["Q"],
      pivotR: ["E"],
      back: ["S"],
    };
    return keys(new Set((presets[state.clip] || []).map((k) => "Key" + k)));
  }
  const source = pad === "idle" ? state.clip : pad;
  const walking =
    drive && (held.has("KeyW") || ["go", "left", "right"].includes(source));
  const steering = Number(held.has("KeyA")) - Number(held.has("KeyD"));
  const preset = source === "left" ? 1 : source === "right" ? -1 : 0;
  const turn = walking && meta?.yawRate ? (steering || preset) * 0.12 : 0;
  return { velocity: walking ? 0.1 : 0, turn };
}
const surfaces = {
  Lab: 0.83,
  Ice: 0.04,
  Wood: 0.48,
  Rubber: 1.2,
  Sandpaper: 1.45,
};
const defaults = {
  gravity: 9.81,
  wind: 0,
  friction: 0.83,
  surface: "Lab",
  impulse: 0.05,
  outage: "off",
  duration: 12,
};
const state = {
  drive,
  status: "Loading",
  message: "Loading robot…",
  backend: "Initializing",
  checkpoint: 250,
  checkpoints: [25, 50, 75, 100, 125, 150, 175, 200, 225, 250],
  clip: "08_04",
  clips: [{ id: "08_04", name: "Slow walk" }],
  time: 0,
  referenceTick: 0,
  fallen: false,
  speed: 1,
  ...defaults,
  surfaces: Object.keys(surfaces),
  tool: "orbit",
  follow: true,
  distance: 0,
  lateral: 0,
  tilt: 0,
  left: 0,
  right: 0,
  contacts: 0,
  selected: "",
  gpu: true,
};
const base = new URL(import.meta.env.BASE_URL, location.href).href;
let meta,
  world,
  epoch = 0,
  transport = "Ready",
  waiting = false,
  ready = false;
const ui = createUI(action),
  worker = new Worker(new URL("./runtime.js", import.meta.url), {
    type: "module",
  });
const refresh = () =>
  ui.update({
    ...state,
    driving: goal ? moving : !!input().velocity,
    turn: goal ? rotation : input().turn,
    goal: !!goal,
    steer: !!meta?.yawRate,
    course: !!meta?.course,
    landing: !!meta?.brake,
    request: goal
      ? { velocity: moving ? 0.1 : 0, side: 0, turn: rotation }
      : input(),
  });
refresh();
const settings = () => ({
  ...input(),
  goal,
  scenario:
    storm && ((!held.size && pad === "idle") || state.clip === "weather")
      ? state.clip
      : "manual",
  gravity: state.gravity,
  outage: state.outage,
  duration: state.duration,
  wind: state.wind,
  friction: state.friction,
});
const send = (type, data = {}) => worker.postMessage({ type, epoch, ...data });
function notifyError(e) {
  transport = "Paused";
  waiting = false;
  state.status = "Error";
  state.message = e.message || "Simulation unavailable";
  refresh();
}
worker.onerror = notifyError;
function configure() {
  if (!meta || !world) return;
  ready = false;
  waiting = false;
  epoch++;
  state.status = "Loading";
  state.message = "Loading controller…";
  state.referenceLength = meta.clips.find((c) => c.id === state.clip).ticks;
  refresh();
  send("configure", {
    meta,
    base,
    checkpoint: state.checkpoint,
    clip: state.clip,
    gpu: state.gpu,
    speed: state.speed,
    settings: settings(),
  });
}
function play(single = false) {
  if (!ready) return;
  transport = state.status = single ? "Paused" : "Running";
  waiting = single;
  state.message = "";
  send(single ? "step" : "play");
  refresh();
}
worker.onmessage = ({ data: d }) => {
  if (d.epoch !== epoch) return;
  if (d.type === "error") {
    notifyError(d);
    return;
  }
  if (d.type === "ready") {
    ready = true;
    state.backend = d.backend;
    state.status = transport;
    state.message = "";
    send("settings", { settings: settings(), speed: state.speed });
    if (transport === "Running") play();
    else refresh();
    return;
  }
  if (d.type === "frame") {
    const f = d.data;
    world.update(f);
    state.braking = !!f.braking;
    state.outageText = f.outageText || "";
    state.trial =
      f.trial &&
      ["weather", "patch", "mixed", "spam", "hunt"].includes(state.clip)
        ? f.trial
        : null;
    if (goal && f.goal === goal.id) {
      moving = !!f.command;
      rotation = f.turn;
    }
    state.backend = d.backend;
    for (const k of [
      "time",
      "referenceTick",
      "fallen",
      "distance",
      "lateral",
      "tilt",
      "left",
      "right",
      "contacts",
    ])
      state[k] = f[k];
    waiting = false;
    refresh();
  }
};
function disturb(value) {
  if (!ready || state.status === "Error") return;
  if (value.kind === "goal") {
    if (pad !== "idle" || held.size) return;
    state.clip = "idle";
    setGoal(value.point);
    return;
  }
  send("disturb", { value: { ...value, impulse: state.impulse } });
}
function throttle(code, on) {
  if (one && (code === "ShiftLeft" || code === "ShiftRight")) {
    sprint = on;
    if (held.size && ready)
      send("settings", { settings: settings(), speed: state.speed });
    return;
  }
  if (!drive || !bindings.includes(code) || held.has(code) === on) return;
  if (on && goal) setGoal(null);
  if (on && storm && state.clip !== "weather") state.clip = "idle";
  if (on) held.add(code);
  else held.delete(code);
  if (ready) send("settings", { settings: settings(), speed: state.speed });
  refresh();
}
function action(key, value) {
  if (drive && key === "clip") {
    state.clip = value;
    state.trial = null;
    held.clear();
    if (goal) setGoal(null);
    if (ready) send("settings", { settings: settings(), speed: state.speed });
    refresh();
    return;
  }
  if (key === "view") {
    world?.view();
    return;
  }
  if (["gpu", "checkpoint", "clip"].includes(key)) {
    if (!meta || !world) return;
    state[key] = value;
    configure();
    return;
  }
  if (key === "defaults") Object.assign(state, defaults);
  if (
    [
      "gravity",
      "outage",
      "duration",
      "wind",
      "surface",
      "friction",
      "speed",
      "impulse",
      "tool",
      "follow",
      "defaults",
    ].includes(key)
  ) {
    if (key !== "defaults") state[key] = value;
    if (["defaults", "outage", "duration"].includes(key)) state.outageText = "";
    if (key === "surface") state.friction = surfaces[value];
    world?.settings(state);
    if (ready) send("settings", { settings: settings(), speed: state.speed });
    refresh();
    return;
  }
  if (key === "stop") {
    transport = "Stopped";
    if (ready && state.status !== "Error") {
      send("stop");
      state.status = transport;
      waiting = false;
      refresh();
    }
    return;
  }
  if (!ready || (state.status === "Error" && key !== "reset")) return;
  if (key === "blast") {
    world?.blast();
    return;
  }
  if (key === "hit") {
    disturb({ kind: "push", direction: [0, 1, 0], body: 1 });
    return;
  }
  if (key === "play" && state.status !== "Running") {
    play();
    return;
  }
  if (key === "step" && waiting) return;
  send("stop");
  transport = state.status = "Paused";
  if (key === "step") {
    play(true);
    return;
  }
  if (key === "reset") {
    if (goal) setGoal(null);
    send("reset");
    transport = state.status = "Ready";
    state.message = "";
    waiting = false;
  }
  refresh();
}
window.addEventListener("keydown", (e) => {
  if (
    e.repeat ||
    e.metaKey ||
    e.ctrlKey ||
    e.altKey ||
    e.target.closest(
      "input,select,textarea,[contenteditable=true],[role=listbox]",
    ) ||
    e.defaultPrevented
  )
    return;
  if (e.code === "Escape" && goal) {
    setGoal(null);
    return;
  }
  if (e.code === "Space" && e.target.closest("button")) return;
  if (one && e.key === "Shift") return throttle(e.code, true);
  if (drive && bindings.includes(e.code)) {
    e.preventDefault();
    throttle(e.code, true);
    return;
  }
  if (e.code === "KeyB") {
    world?.throwBall();
    return;
  }
  const key = {
    Space: "play",
    KeyR: "reset",
    KeyN: "blast",
    KeyS: "stop",
    Period: "step",
    KeyF: "view",
  }[e.code];
  if (key) {
    e.preventDefault();
    action(key);
  }
});
window.addEventListener("keyup", (e) => {
  throttle(e.code, false);
});
function updatePad(next) {
  if (
    pad === next ||
    (storm &&
      next !== "idle" &&
      pad !== "idle" &&
      next.velocity === pad.velocity &&
      next.turn === pad.turn &&
      next.side === pad.side)
  )
    return;
  if (storm && next !== "idle" && state.clip !== "weather") state.clip = "idle";
  pad = next;
  if (next !== "idle" && goal) setGoal(null);
  if (ready) send("settings", { settings: settings(), speed: state.speed });
  refresh();
}
function pollPad() {
  try {
    const pads = navigator.getGamepads();
    updatePad(
      document.hasFocus()
        ? storm
          ? padAxes(pads) || "idle"
          : readPad(pads)
        : "idle",
    );
  } catch {
    updatePad("idle");
    return;
  }
  requestAnimationFrame(pollPad);
}
if (drive && navigator.getGamepads) requestAnimationFrame(pollPad);
function cancelRelease() {
  if (drive && ready) send("cancelRelease");
}
window.addEventListener("gamepaddisconnected", cancelRelease);
window.addEventListener("blur", () => {
  sprint = false;
  cancelRelease();
  updatePad("idle");
  for (const code of held) throttle(code, false);
});
async function boot() {
  const r = await fetch(base + "lab.json");
  if (!r.ok) throw Error("Lab settings unavailable");
  meta = await r.json();
  if (drive) {
    const version = new URLSearchParams(location.search).get("model");
    const manifest = ladder
      ? "ladder"
      : one
        ? "one"
        : fuse
          ? "fuse"
          : omni
            ? "omni"
            : storm
              ? new URLSearchParams(location.search).get("step") === "192"
                ? "storm192"
                : "storm"
              : version === "04"
                ? "arc"
                : version === "05"
                  ? "course05"
                  : "drive";
    const asset = await fetch(base + `drive/${manifest}.json`, {
      cache: "no-store",
    });
    if (!asset.ok || !asset.headers.get("content-type")?.includes("json"))
      throw Error(
        "The driving model could not be loaded. Reload the page to try again.",
      );
    Object.assign(meta, await asset.json());
    if (
      meta.landing &&
      !(storm && new URLSearchParams(location.search).get("brake") === "off")
    ) {
      const gate = await fetch(
        base +
          (omni
            ? "drive/omni-brake.json"
            : storm
              ? "drive/storm-brake.json"
              : "drive/landing.json"),
        {
          cache: "no-store",
        },
      );
      if (!gate.ok) throw Error("Missing braking model");
      meta.brake = await gate.json();
      if (meta.brake.actor !== meta.asset)
        throw Error("Mismatched braking model. Reload to retry.");
    }
    meta.checkpoints = [];
    meta.clips = [
      { id: "idle", name: "Idle · hold W to walk", ticks: 1 },
      { id: "go", name: "Walk · 0.10 m/s", ticks: 1 },
    ];
    if (meta.yawRate)
      meta.clips.push(
        { id: "left", name: "Walk · curve left", ticks: 1 },
        { id: "right", name: "Walk · curve right", ticks: 1 },
      );
    if (storm)
      meta.clips.push(
        ...[
          ["back", "Request reverse"],
          ["strafeL", "Request left strafe"],
          ["strafeR", "Request right strafe"],
          ["pivotL", "Request left pivot"],
          ["pivotR", "Request right pivot"],
          ["spam", "Stress · key spam"],
          ["patch", "Stress · ice patch"],
          ["mixed", "Stress · combined"],
          ["weather", "Manual · gusts + changing grip"],
        ].map(([id, name]) => ({ id, name, ticks: 1 })),
      );
    if (omni)
      meta.clips.push({
        id: "hunt",
        name: "Hunt · attack during steps",
        ticks: 1,
      });
    state.clip = "idle";
    state.checkpoint = null;
  }
  state.clips = meta.clips;
  state.checkpoints = meta.checkpoints;
  refresh();
  world = await scene(ui.canvas, base, meta, disturb, (name) => {
    if (state.selected !== name) {
      state.selected = name;
      refresh();
    }
  });
  world.settings(state);
  configure();
}
boot().catch(notifyError);
