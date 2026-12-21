// FP32 reference implementation of the tied attention + GRU actor. All arrays row-major.
const vec = (n) => new Float32Array(n);
const sigmoid = (x) => 1 / (1 + Math.exp(-x));
function gelu(x) {
  const u = Math.abs(x) * Math.SQRT1_2,
    t = 1 / (1 + 0.3275911 * u);
  const e =
    1 -
    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) *
      t +
      0.254829592) *
      t *
      Math.exp(-u * u);
  return 0.5 * x * (1 + Math.sign(x) * e);
}
export function cpuActor(meta, weights) {
  if (weights.length !== meta.weights) throw Error("Invalid checkpoint size");
  const w = Object.fromEntries(
    Object.entries(meta.offsets).map(([k, [a, n]]) => [
      k,
      weights.subarray(a, a + n),
    ]),
  );
  function linear(
    key,
    x,
    y,
    rows = 1,
    W = w[key + ".weight"],
    b = w[key + ".bias"],
  ) {
    const n = b.length,
      h = W.length / n;
    for (let i = 0; i < rows; i++)
      for (let j = 0; j < n; j++) {
        let sum = b[j];
        for (let k = 0; k < h; k++) sum += W[j * h + k] * x[i * h + k];
        y[i * n + j] = sum;
      }
    return y;
  }
  function norm(key, x, y) {
    const a = w[key + ".weight"],
      b = w[key + ".bias"];
    for (let i = 0; i < 224; i += 32) {
      let mu = 0,
        v = 0;
      for (let j = 0; j < 32; j++) mu += x[i + j];
      mu /= 32;
      for (let j = 0; j < 32; j++) v += (x[i + j] - mu) ** 2;
      const inv = 1 / Math.sqrt(v / 32 + 1e-5);
      for (let j = 0; j < 32; j++)
        y[i + j] = (x[i + j] - mu) * inv * a[j] + b[j];
    }
    return y;
  }
  const x = vec(295),
    intent = vec(45),
    tok = vec(224),
    u = vec(224),
    qkv = vec(672),
    mix = vec(224),
    d = vec(448),
    scores = vec(7),
    gi = vec(192),
    gh = vec(192),
    out = vec(128);
  return function infer(obs, mem) {
    if (meta.one) {
      linear("pose", obs, tok, 4);
      linear("intent", obs.subarray(97), tok.subarray(128));
      linear("joints", obs, tok.subarray(160));
      linear("body", obs.subarray(80), tok.subarray(192));
    } else {
      for (let i = 0; i < 295; i++)
        x[i] = Math.max(-10, Math.min(10, (obs[i] - w.mean[i]) / w.std[i]));
      linear("pose", x, tok, 4);
      intent.set(x.subarray(152, 184));
      intent.set(x.subarray(282), 32);
      linear("intent", intent, tok.subarray(128));
      linear("joints", x.subarray(184), tok.subarray(160));
      linear("body", x.subarray(264), tok.subarray(192));
    }
    for (let i = 0; i < 224; i++) tok[i] += w.tags[i];
    for (let r = 0; r < 3; r++) {
      linear("block.qkv", norm("block.pre", tok, u), qkv, 7);
      for (let i = 0; i < 7; i++)
        for (let h = 0; h < 32; h += 8) {
          let hi = -Infinity,
            total = 0;
          for (let j = 0; j < 7; j++) {
            let dot = 0;
            for (let k = 0; k < 8; k++)
              dot += qkv[96 * i + h + k] * qkv[96 * j + 32 + h + k];
            scores[j] = dot / Math.sqrt(8);
            hi = Math.max(hi, scores[j]);
          }
          for (let j = 0; j < 7; j++) {
            scores[j] = Math.exp(scores[j] - hi);
            total += scores[j];
          }
          for (let k = 0; k < 8; k++) {
            let s = 0;
            for (let j = 0; j < 7; j++)
              s += scores[j] * qkv[96 * j + 64 + h + k];
            mix[32 * i + h + k] = s / total;
          }
        }
      linear("block.mix", mix, u, 7);
      for (let i = 0; i < 224; i++) tok[i] += u[i];
      linear("block.ff.1", norm("block.ff.0", tok, u), d, 7);
      for (let i = 0; i < 448; i++) d[i] = gelu(d[i]);
      linear("block.ff.3", d, u, 7);
      for (let i = 0; i < 224; i++) tok[i] += u[i];
    }
    linear(
      "",
      norm("norm", tok, u),
      gi,
      1,
      w["gru.weight_ih"],
      w["gru.bias_ih"],
    );
    linear("", mem, gh, 1, w["gru.weight_hh"], w["gru.bias_hh"]);
    const result = vec(84),
      next = result.subarray(20);
    for (let i = 0; i < 64; i++) {
      const reset = sigmoid(gi[i] + gh[i]),
        update = sigmoid(gi[64 + i] + gh[64 + i]),
        n = Math.tanh(gi[128 + i] + reset * gh[128 + i]);
      next[i] = n + update * (mem[i] - n);
    }
    linear("readout.0", next, out);
    for (let i = 0; i < 128; i++) out[i] *= sigmoid(out[i]);
    linear("out", out, result);
    for (let i = 0; i < 20; i++)
      result[i] = Math.min(
        w.high[i],
        Math.max(w.low[i], result[i] * w.scale[i] + w.offset[i]),
      );
    return result;
  };
}
