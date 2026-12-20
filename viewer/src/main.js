import { scene } from "./scene.js";
import { createUI } from "./ui.js";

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
};
const state = {
  status: "Loading",
  message: "Loading robot…",
  backend: "Initializing",
  checkpoint: 250,
  checkpoints: [25, 50, 75, 100, 125, 150, 175, 200, 225, 250],
  clip: "08_04",
  clips: [{ id: "08_04", name: "Slow walk" }],
  time: 0,
  duration: 4.02,
  speed: 1,
  loop: true,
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
  again = 0,
  auto = true,
  waiting = false,
  ready = false;
const ui = createUI(action),
  worker = new Worker(new URL("./runtime.js", import.meta.url), {
    type: "module",
  });
const refresh = () => ui.update({ ...state });
refresh();
const settings = () => ({
  gravity: state.gravity,
  wind: state.wind,
  friction: state.friction,
});
const send = (type, data = {}) => worker.postMessage({ type, epoch, ...data });
const ended = () => ["Complete", "Fell"].includes(state.status);
function notifyError(e) {
  clearTimeout(again);
  auto = false;
  waiting = false;
  state.status = "Error";
  state.message = e.message || "Simulation unavailable";
  refresh();
}
worker.onerror = notifyError;
function configure() {
  if (!meta || !world) return;
  clearTimeout(again);
  ready = false;
  waiting = false;
  epoch++;
  state.status = "Loading";
  state.message = "Loading controller…";
  state.duration = meta.clips.find((c) => c.id === state.clip).ticks * 0.02;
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
  clearTimeout(again);
  if (ended() || state.status === "Error") send("reset");
  state.status = single ? "Paused" : "Running";
  waiting = single;
  state.message = "";
  send(single ? "step" : "play");
  refresh();
}
function repeat() {
  clearTimeout(again);
  if (state.loop && ended() && !document.hidden)
    again = setTimeout(() => {
      if (state.loop && ended()) play();
    }, 1050);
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
    state.status = "Ready";
    state.message = "";
    send("settings", { settings: settings(), speed: state.speed });
    if (auto && !document.hidden) play();
    else refresh();
    return;
  }
  if (d.type === "frame") {
    const f = d.data;
    world.update(f);
    state.backend = d.backend;
    for (const k of [
      "time",
      "distance",
      "lateral",
      "tilt",
      "left",
      "right",
      "contacts",
    ])
      state[k] = f[k];
    waiting = false;
    if (f.tick && (f.fallen || f.time >= state.duration - 1e-6)) {
      state.status = f.fallen ? "Fell" : "Complete";
      repeat();
    }
    refresh();
  }
};
function disturb(value) {
  if (!ready || state.status === "Error") return;
  clearTimeout(again);
  if (ended()) {
    send("reset");
    state.status = "Ready";
    if (value.point) value = { ...value, body: 1, point: [0, 0, 0.23] };
  }
  send("disturb", { value: { ...value, impulse: state.impulse } });
  if (state.status !== "Running") play();
}
function action(key, value) {
  if (key === "view") {
    world?.view();
    return;
  }
  if (["gpu", "checkpoint", "clip"].includes(key)) {
    if (!meta || !world) return;
    auto =
      state.status === "Running" ||
      ended() ||
      (state.status === "Loading" && auto);
    state[key] = value;
    configure();
    return;
  }
  if (key === "defaults") Object.assign(state, defaults);
  if (
    [
      "gravity",
      "wind",
      "surface",
      "friction",
      "speed",
      "impulse",
      "loop",
      "tool",
      "follow",
      "defaults",
    ].includes(key)
  ) {
    if (key !== "defaults") state[key] = value;
    if (key === "surface") state.friction = surfaces[value];
    if (key === "loop") repeat();
    world?.settings(state);
    if (ready) send("settings", { settings: settings(), speed: state.speed });
    refresh();
    return;
  }
  if (!ready) {
    if (state.status === "Error" && key === "reset") location.reload();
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
  if (key === "step" && ended()) {
    send("reset");
    state.status = "Ready";
  }
  if (key === "step" && waiting) return;
  clearTimeout(again);
  send("stop");
  state.status = "Paused";
  if (key === "step") {
    play(true);
    return;
  }
  if (key === "reset") {
    send("reset");
    state.status = "Ready";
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
  if (e.code === "Space" && e.target.closest("button")) return;
  if (e.code === "KeyB") {
    world?.throwBall();
    return;
  }
  const key = { Space: "play", KeyR: "reset", Period: "step", KeyF: "view" }[
    e.code
  ];
  if (key) {
    e.preventDefault();
    action(key);
  }
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    clearTimeout(again);
    if (state.status === "Running") action("play");
  } else repeat();
});
async function boot() {
  const r = await fetch(base + "lab.json");
  if (!r.ok) throw Error("Lab settings unavailable");
  meta = await r.json();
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
