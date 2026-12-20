// A live opponent, separate from the PPO sampler. Targets the current
// center of mass velocity during single support. It cannot write controls.
export function hunt(t, p, previous) {
  let { attack = 0, when = -80, sx = 0, sy = 0, over = false } = previous || {};
  const [right, left] = p.loads;
  over ||= p.fallen;
  if (
    !over &&
    t >= 35 &&
    t - when >= 48 &&
    Math.min(left, right) < 0.15 &&
    Math.max(left, right) > 2
  ) {
    const [vx, vy] = p.w.qvel;
    const speed = Math.hypot(vx, vy);
    const [, , , w, x, y, z] = p.w.qpos;
    const yaw = Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
    const sign = right > left ? 1 : -1;
    sx = speed > 0.03 ? vx / speed : -sign * Math.sin(yaw);
    sy = speed > 0.03 ? vy / speed : sign * Math.cos(yaw);
    when = t;
    attack++;
  }
  const age = t - when,
    force = !over && age < 4 ? Math.min(1.9, 0.1 + 0.13 * attack) : 0;
  const friction =
    age < 19 && attack % 2 === 0 ? Math.max(0.04, 0.69 - 0.09 * attack) : 0.83;
  return {
    velocity: 0.1,
    side: 0,
    turn: 0,
    attack,
    when,
    sx,
    sy,
    over,
    fx: force * sx || 0,
    wind: force * sy || 0,
    friction,
  };
}
