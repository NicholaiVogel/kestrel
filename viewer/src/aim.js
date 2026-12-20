// A virtual joystick. The simulator supplies the map location, never a motor target.
export const radius = 0.08;
export function aim([x, y], position, desiredYaw) {
  const dx = x - position[0],
    dy = y - position[1];
  const diff = Math.atan2(dy, dx) - desiredYaw;
  const angle = Math.atan2(Math.sin(diff), Math.cos(diff));
  if (Math.hypot(dx, dy) <= radius || Math.abs(angle) > Math.PI / 2)
    return { velocity: 0, turn: 0 };
  return { velocity: 0.1, turn: Math.max(-0.12, Math.min(0.12, angle * 1.5)) };
}
