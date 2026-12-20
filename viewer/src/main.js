import { scene } from "./scene.js";
import { createUI } from "./ui.js";

const drive = new URLSearchParams(location.search).get("drive") === "1";
let holding = false;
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
  ui.update({ ...state, driving: drive && (holding || state.clip === "go") });
refresh();
const settings = () => ({
  velocity: drive && (holding || state.clip === "go") ? 0.1 : 0,
  gravity: state.gravity,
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
  send("disturb", { value: { ...value, impulse: state.impulse } });
}
function throttle(on) {
  if (!drive || holding === on) return;
  holding = on;
  if (ready) send("settings", { settings: settings(), speed: state.speed });
  refresh();
}
function action(key, value) {
  if (drive && key === "clip") {
    state.clip = value;
    holding = false;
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
  if (e.code === "Space" && e.target.closest("button")) return;
  if (drive && e.code === "KeyW") {
    e.preventDefault();
    throttle(true);
    return;
  }
  if (e.code === "KeyB") {
    world?.throwBall();
    return;
  }
  const key = {
    Space: "play",
    KeyR: "reset",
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
  if (e.code === "KeyW") throttle(false);
});
window.addEventListener("blur", () => throttle(false));
async function boot() {
  const r = await fetch(base + "lab.json");
  if (!r.ok) throw Error("Lab settings unavailable");
  meta = await r.json();
  if (drive) {
    const asset = await fetch(base + "drive/drive.json", { cache: "no-store" });
    if (!asset.ok || !asset.headers.get("content-type")?.includes("json"))
      throw Error(
        "The driving model could not be loaded. Reload the page to try again.",
      );
    Object.assign(meta, await asset.json());
    meta.checkpoints = [];
    meta.clips = [
      { id: "idle", name: "Idle · hold W to walk", ticks: 1 },
      { id: "go", name: "Walk · 0.10 m/s", ticks: 1 },
    ];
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
