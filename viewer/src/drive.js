// Command-only inference. No animation samples, phase or privileged position.
const vec = (n) => new Float32Array(n);
export function feedback(plant, velocity, yaw = 0, target, side = 0) {
  const s = vec(target === undefined ? 100 : 101),
    { qpos, qvel } = plant.w;
  for (let i = 0; i < 20; i++) {
    const [q, v] = plant.joints[i],
      rest = plant.meta.neutral[i];
    s[i] = 2 * (qpos[q] - rest);
    s[i + 20] = 0.14 * qvel[v];
    s[i + 40] = 2 * (plant.target[i] - rest);
    s[i + 60] = 2 * plant.heat[i];
  }
  const [w, x, y, z] = plant.att;
  s.set(
    [4 * (x * z - w * y), 4 * (y * z + w * x), 2 - 4 * (x * x + y * y)],
    80,
  );
  for (let i = 0; i < 3; i++) {
    s[83 + i] = plant.rates[i] * 0.35;
    s[86 + i] = plant.acc[i] * 0.07;
  }
  for (let i = 0; i < 8; i++) s[89 + i] = plant.pressure[i] * 0.45;
  s[97] = velocity * 10;
  s[98] = 10 * side;
  s[99] = yaw;
  if (target !== undefined) {
    const diff =
      target - Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
    s[100] = Math.atan2(Math.sin(diff), Math.cos(diff));
  }
  for (let i = 0; i < 100; i++) s[i] = Math.max(-5, Math.min(5, s[i]));
  return s;
}
const sigmoid = (x) => 1 / (1 + Math.exp(-x));
export function commandActor(meta, weights) {
  if (weights.length !== meta.weights) throw Error("Invalid command policy");
  const w = Object.fromEntries(
    Object.entries(meta.offsets).map(([k, [i, n]]) => [
      k,
      weights.subarray(i, i + n),
    ]),
  );
  function layer(name, x, activation = true, gate = "") {
    const W = w[name + ".weight" + gate],
      b = w[name + ".bias" + gate],
      y = vec(b.length);
    for (let j = 0; j < b.length; j++) {
      let val = b[j];
      for (let i = 0; i < x.length; i++) val += W[j * x.length + i] * x[i];
      y[j] = activation && val < 0 ? Math.expm1(val) : val;
    }
    return y;
  }
  return (x, memory) => {
    const error = x[100];
    const original = x;
    const yaw = meta.yawRate
      ? (meta.storm ? Math.max(-0.12, Math.min(0.12, x[99])) : x[99]) /
        meta.yawRate
      : 0;
    if (meta.yawRate) {
      x = x.slice(0, 100);
      if (meta.storm) {
        x[97] = Number(
          Math.abs(x[97]) + Math.abs(x[98]) + Math.abs(x[99]) > 0.001,
        );
        x[98] = 0;
      }
      x[99] = 0;
    }
    const z = layer("core.encoder.2", layer("core.encoder.0", x));
    const a = layer("core.cell", z, false, "_ih_l0"),
      b = layer("core.cell", memory, false, "_hh_l0");
    const result = vec(116),
      h = result.subarray(20);
    for (let i = 0; i < 96; i++) {
      const r = sigmoid(a[i] + b[i]),
        g = sigmoid(a[96 + i] + b[96 + i]);
      h[i] = g * memory[i] + (1 - g) * Math.tanh(a[192 + i] + r * b[192 + i]);
    }
    const y = layer("core.out", h, false),
      joined = vec(196);
    joined.set(h);
    joined.set(x, 96);
    const delta = layer(
      "delta.4",
      layer("delta.2", layer("delta.0", joined)),
      false,
    );
    for (let i = 0; i < 20; i++) y[i] += (1 - x[97]) * delta[i];
    if (yaw || meta.course) {
      const z = [1, 0, 0];
      for (let k = 0; k < 2; k++) {
        let sum = 0;
        for (let j = 0; j < 20; j++)
          sum += (y[j] - w.center[j]) * w.basis[k * 20 + j];
        z[k + 1] = Math.max(-2, Math.min(2, sum));
      }
      if (meta.course) {
        const f = [
          ...z,
          ...z.map((v) => v * yaw),
          ...z.map((v) => v * Math.tanh(4 * error)),
        ];
        for (let i = 0; i < 20; i++) {
          let offset = 0;
          for (let k = 0; k < 9; k++)
            offset += w["head.weight"][i * 9 + k] * f[k];
          y[i] += x[97] * offset;
        }
      } else
        for (let i = 0; i < 20; i++) {
          const off = i * 6 + (yaw < 0 ? 3 : 0);
          const weights = w["turn.weight"];
          y[i] +=
            Math.abs(yaw) *
            (weights[off] + z[1] * weights[off + 1] + z[2] * weights[off + 2]);
        }
    }
    if (meta.storm) {
      const f = vec(217);
      f.set(original);
      f[97] *= 2;
      f[98] *= 3;
      f[99] *= 5;
      f[100] = Math.tanh(f[100]) * 3;
      f.set(h, 101);
      f.set(y, 197);
      const r = layer("storm.4", layer("storm.2", layer("storm.0", f)), false);
      for (let i = 0; i < 20; i++) y[i] += r[i];
    }
    for (let i = 0; i < 20; i++)
      result[i] = w.neutral[i] + w.scale[i] * Math.max(-1, Math.min(1, y[i]));
    return result;
  };
}
