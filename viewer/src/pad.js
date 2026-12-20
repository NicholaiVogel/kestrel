// Use only the three walking requests measured for this experimental controller.
export function readPad(pads) {
  for (const p of pads) {
    if (!p?.connected || p.mapping !== "standard") continue;
    const button = (i) => !!p.buttons[i]?.pressed;
    if (!(button(12) || p.axes[1] < -0.42)) continue;
    const left = button(14) || p.axes[0] < -0.36,
      right = button(15) || p.axes[0] > 0.36;
    return left === right ? "go" : left ? "left" : "right";
  }
  return "idle";
}
