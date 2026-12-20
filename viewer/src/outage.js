// Actuator order is simulation/Inertial.xml. A cut is downstream of policy inference.
export const channels = [
  ...["R", "L"].flatMap((side) =>
    ["hip yaw", "hip roll", "hip pitch", "knee", "ankle A", "ankle B"].map(
      (s) => `${side} ${s}`,
    ),
  ),
  ...["R", "L"].flatMap((side) =>
    ["shoulder swing", "upper arm", "elbow"].map((s) => `${side} ${s}`),
  ),
  "Head pan",
  "Head tilt",
];
export function outage(mode, age, duration) {
  if (!mode || mode === "off" || age < 0) return [];
  const auto = mode === "one" || mode === "two";
  const phase = auto ? age - 60 : age;
  if (phase < 0) return [];
  const cycle = auto && duration >= 0 ? Math.floor(phase / 85) : 0;
  if (duration >= 0 && phase - cycle * 85 >= duration) return [];
  if (!auto) return channels[+mode] ? [+mode] : [];
  // Seeded shuffle, exhaustive per deck. One and two share the first channel.
  let deck = Array.from({ length: 20 }, (_, i) => i),
    state = (7919 + Math.floor(cycle / 20) * 31337) >>> 0;
  for (let j = 19; j > 0; j--) {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    let k = Math.floor((state / 4294967296) * (j + 1));
    [deck[j], deck[k]] = [deck[k], deck[j]];
  }
  return mode === "two"
    ? [deck[cycle % 20], deck[(cycle + 7) % 20]]
    : [deck[cycle % 20]];
}
