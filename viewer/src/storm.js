// Command 07 sends intent, never poses. The loaded actor must earn the motion.
export const codes = ["KeyW", "KeyS", "KeyA", "KeyD", "KeyQ", "KeyE"];
function axis(f, s, r) {
  return { velocity: f * (f < 0 ? 0.065 : 0.1), side: s * 0.06, turn: r * 0.4 };
}
export function keys(held) {
  const k = (i) => Number(held.has(codes[i]));
  return axis(k(0) - k(1), k(2) - k(3), k(4) - k(5));
}
export function padAxes(pads) {
  for (const p of pads) {
    if (!p?.connected || p.mapping !== "standard") continue;
    const k = (i) => Number(!!p.buttons[i]?.pressed),
      stick = (i) => (Math.abs(p.axes[i]) > 0.36 ? -Math.sign(p.axes[i]) : 0);
    const f = k(12) - k(13) || stick(1),
      s = k(14) - k(15) || stick(0),
      r = stick(2);
    if (f || s || r) return axis(f, s, r);
  }
  return null;
}
export function stress(tick, mode, manual = {}) {
  if (!["patch", "spam", "mixed", "weather"].includes(mode)) return null;
  const t = tick % 400,
    patch = mode === "patch",
    mixed = mode === "mixed" || mode === "weather";
  const a = t * 0.063 + 0.31,
    b = Math.floor(t / 48) * 2.41 + 0.81,
    k = t % 48 < 4 && t > 32 ? 0.66 : 0;
  const gust = mixed
    ? {
        fx: 0.14 * Math.cos(a) + k * Math.cos(b),
        wind: 0.14 * Math.sin(a) + k * Math.sin(b),
      }
    : {};
  const grip = mixed
    ? [0.83, 0.43, 0.04, 1.23, 0.22, 0.69, 0.04, 0.83][Math.floor(t / 50)]
    : t < 120
      ? 0.83
      : t < 245
        ? 0.04
        : t < 320
          ? 1.24
          : 0.83;
  const cmd = axis(1, 0, 0);
  if (mixed && t >= 60 && t < 330) {
    const j = (Math.floor((t - 60) / 10) * 17 + 4) % 27;
    Object.assign(
      cmd,
      axis(Math.floor(j / 9) - 1, (Math.floor(j / 3) % 3) - 1, (j % 3) - 1),
    );
  }
  if (mode === "spam" && t >= 80 && t < 275) {
    cmd.velocity = Math.floor(t / 6) % 2 ? 0.1 : 0;
    cmd.turn = Math.floor(t / 4) % 2 ? 0.4 : -0.4;
  }
  return {
    ...(mode === "weather" ? manual : cmd),
    ...gust,
    ...(patch || mixed ? { friction: grip } : {}),
  };
}
