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
    let energy, ctx;
    if (meta.omni) {
      x = x.slice(0, 100);
      x[98] /= 0.6;
      x[99] /= 0.4;
      energy = Math.min(
        1,
        1.55 * Math.max(Math.abs(x[97]), Math.abs(x[98]), Math.abs(x[99])),
      );
      ctx = [energy, Math.tanh(4 * error), x[98], x[99]];
    } else if (meta.yawRate) {
      x = x.slice(0, 100);
      if (meta.storm) {
        x[97] = Number(
          Math.abs(x[97]) + Math.abs(x[98]) + Math.abs(x[99]) > 0.001,
        );
        x[98] = 0;
      }
      x[99] = 0;
    }
    const enc = layer("core.encoder.0", x, !meta.omni);
    if (meta.omni)
      for (let j = 0; j < 128; j++) {
        let t = enc[j];
        for (let k = 0; k < 4; k++) t += w["intent.weight"][4 * j + k] * ctx[k];
        enc[j] = t < 0 ? Math.expm1(t) : t;
      }
    const z = layer("core.encoder.2", enc);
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
      y[i] += (1 - (meta.omni ? energy : x[97])) * delta[i];
    if (yaw || meta.course) {
      const z = [1, 0, 0];
      for (let k = 0; k < 2; k++) {
        let sum = 0;
        for (let j = 0; j < 20; j++)
          sum += (y[j] - w.center[j]) * w.basis[k * 20 + j];
        z[k + 1] = Math.max(-2, Math.min(2, sum));
      }
      if (meta.omni) {
        const [m, e, s, r] = ctx,
          dx = x[97];
        const d = [m, r, e, dx, s, Math.abs(s), Math.abs(r)];
        for (let i = 0; i < 20; i++)
          for (let j = 0; j < 7; j++)
            for (let k = 0; k < 3; k++)
              y[i] += w["mix.weight"][21 * i + 3 * j + k] * z[k] * d[j];
        const f = Math.min(1, Math.max(0, dx)),
          b = Math.min(1, Math.max(0, -dx / 0.65)),
          left = Math.max(0, r),
          right = Math.max(0, -r);
        const g = [
          f * (1 - Math.abs(r)),
          b,
          Math.max(0, s),
          Math.max(0, -s),
          (1 - f) * left,
          (1 - f) * right,
          f * left,
          f * right,
        ];
        const den = Math.max(
          1,
          g.reduce((a, b) => a + b, 0),
        );
        for (let k = 0; k < 2; k++) {
          let sum = 0;
          for (let j = 0; j < 20; j++)
            sum += (y[j] - w.center[j]) * w.basis[k * 20 + j];
          z[k + 1] = Math.max(-2, Math.min(2, sum));
        }
        for (let i = 0; i < 20; i++) {
          let a = 0;
          for (let j = 0; j < 8; j++)
            if (g[j])
              for (let k = 0; k < 3; k++) {
                const offset = 120 * j + 6 * i + k;
                a +=
                  g[j] * z[k] * (w.adapter[offset] + e * w.adapter[offset + 3]);
              }
          if (w.sense) {
            const signal = [
              (x[89] + x[90] + x[91] + x[92]) / 3,
              (x[93] + x[94] + x[95] + x[96]) / 3,
              3 * x[80],
              3 * x[81],
              2 * x[83],
              2 * x[84],
              x[3] - x[9],
              x[2] - x[8],
            ];
            for (let j = 0; j < 5; j++)
              if (g[j + 1])
                for (let k = 0; k < 8; k++)
                  a +=
                    g[j + 1] *
                    w.sense[160 * j + 8 * i + k] *
                    Math.max(-2, Math.min(2, signal[k]));
          }
          y[i] += a / den;
        }
      } else if (meta.course) {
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
