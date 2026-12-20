// Command-only inference. No animation samples, phase or privileged position.
const vec = (n) => new Float32Array(n);
export function feedback(plant, velocity) {
  const s = vec(100),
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
    for (let i = 0; i < 20; i++)
      result[i] =
        w.neutral[i] +
        w.scale[i] * Math.max(-1, Math.min(1, y[i] + (1 - x[97]) * delta[i]));
    return result;
  };
}
