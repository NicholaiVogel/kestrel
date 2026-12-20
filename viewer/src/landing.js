// Single-tick decision. Commit the returned age only after physics advances.
export function confidence(x, p) {
  let score = p.c;
  for (let i = 0; i < p.w.length; i++) {
    const row = p.w[i];
    let z = p.b[i];
    for (let j = 0; j < 97; j++) z += row[j] * x[j];
    score += p.v[i] * Math.tanh(z);
  }
  return 1 / (1 + Math.exp(-score));
}
export function handoff(obs, age, policy, bypass = false) {
  if (!policy || bypass) return -1;
  if (obs[97] > 0) return 0;
  if (obs[97] < 0 || obs[98] !== 0 || obs[99] !== 0) return -1;
  if (
    age < 0 ||
    age >= Math.min(16, policy.limit) ||
    confidence(obs, policy) >= policy.threshold
  )
    return -1;
  obs[97] = 1;
  return age + 1;
}
