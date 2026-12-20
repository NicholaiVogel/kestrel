from memory_actor import *
from fit import dump, save

MASS = float(m.body_subtreemass[1])
lags = (3, 8, 15)
with np.load(D / "initial-states.npz") as bank:
    mref = bank["mref"]
from scipy.ndimage import gaussian_filter1d
from functools import lru_cache
import argparse, csv


def spans(mask):
    return np.flatnonzero(np.diff(np.r_[0, mask, 0].astype(int))).reshape(-1, 2)


@lru_cache(None)
def foot_ref():
    p, _, _ = parse(CLIP)
    contacts = []
    for side in "rl":
        f = np.stack([p[side + k] for k in ("tibia", "foot", "toes")], 1)
        speed = np.linalg.norm(
            np.gradient(gaussian_filter1d(f, 1, axis=0), 1 / 120, axis=0), axis=2
        ).min(1)
        c = gaussian_filter1d(
            1 / (1 + np.exp(np.clip((speed - 0.48) / 0.115, -30, 30))), 1.6
        )
        contacts.append(np.interp(np.arange(N + 1) * 0.02, np.arange(len(f)) / 120, c))
    return np.array(contacts).T


def target_events(threshold=0.5):
    prob = foot_ref()
    return sorted(
        (int(t + 1), k)
        for k in range(2)
        for t in np.flatnonzero(np.diff((prob[:, k] > threshold).astype(int)) > 0)
    )


def landings(z):
    load = z[:, 11:15].reshape(-1, 2, 2).sum(2)
    events = {}
    for k in range(2):
        clear = (z[:, 69 + k] > 0.002) & (z[:, 71 + k] < 0.01) & (z[:, 74 - k] > 1.0)
        for lo, hi in spans(clear):
            if hi - lo < 3:
                continue
            before = np.flatnonzero(load[:lo, k] > 0.5)
            after = np.flatnonzero(load[hi:, k] > 0.5) + hi
            if not len(after) or not len(before):
                continue
            j = after[0]
            dx = z[j, 7 + k] - z[before[-1], 7 + k]
            if j + 3 <= len(z) and min(load[j : j + 3, k]) > 0.25:
                events[int(j + 1), k] = float(dx * 1000)
    return [(j, k, d) for (j, k), d in sorted(events.items())]


def match(ev, want, window=6):
    # Ordered one-to-one association. Same-foot hops, untimed or wrong-side events cannot substitute for a missing contact.
    dp = np.zeros((len(ev) + 1, len(want) + 1), int)
    for i, (j, k, dx) in enumerate(ev, 1):
        for a0, (t, s) in enumerate(want, 1):
            dp[i, a0] = max(
                dp[i - 1, a0],
                dp[i, a0 - 1],
                dp[i - 1, a0 - 1] + int(k == s and dx > 5 and abs(t - j) <= window),
            )
    return int(dp[-1, -1])


def grade(z, x, rew, mode, step):
    n = len(z)
    ev = landings(z)
    tar = target_events()
    count = match(ev, tar)
    dx = float(x[-1, 0] - x[0, 0])
    dy = float(x[-1, 1] - x[0, 1])
    desired = float(q[-1, 0])
    loads = z[:, 11:15].sum(1)
    slip = float(1000 * np.average(z[:, 15], weights=loads + 1.0e-10))
    err = float(np.rad2deg(np.sqrt(np.mean((x[1:, phys] - q[1 : n + 1, phys]) ** 2))))
    travel_err = float(
        np.sqrt(np.mean(np.sum((x[1:, :3] - q[1 : n + 1, :3]) ** 2, 1))) * 1000
    )
    complete = int(n == N and z[-1, 22] == 0)
    exact = int(count == len(tar) == len(ev))
    ok = int(
        complete
        and exact
        and abs(dx - desired) <= 0.1 * desired
        and abs(dy) < 0.04
        and slip < 15.0
        and err <= 12.0
    )
    return dict(
        mode=mode,
        step=step,
        elapsed=round(n * 0.02, 3),
        complete=complete,
        pass_all=ok,
        travel_mm=dx * 1000,
        drift_mm=dy * 1000,
        slip_mm_s=slip,
        hinge_deg=err,
        root_error_mm=travel_err,
        matched=count,
        missing=len(tar) - count,
        extras=len(ev) - count,
        events="".join("RL"[k] for j, k, d0 in ev),
        times=" ".join("%.2f" % (j * 0.02) for j, k, d0 in ev),
        source_order="".join("RL"[k] for t, k in tar),
        return_per_requested_tick=float(sum(rew) / N),
        termination="complete"
        if complete
        else "collision"
        if z[-1, 17]
        else "attitude/height",
    )


@torch.no_grad()
def trace(env, agent, mode, step):
    agent.eval()
    agent.set_mode(base_agent.AgentMode.TEST)
    env.mode0 = mode
    agent.reset_state()
    obs, info = env.reset()
    x = [env.q[0].copy()]
    mom = []
    parts = []
    z = []
    cmd = []
    rw = []
    mem = []
    for j in range(N):
        mem.append(agent.h[0].numpy().copy())
        act, _ = agent._decide_action(obs, info)
        obs, r, f, info = env.step(act)
        mom.append(np.r_[env.x[0, 363:366], env.x[0, 366:369] * MASS])
        parts.append([env.raw[0].item(), float(env.cost[0])])
        rw.append(r[0].item())
        x.append(env.x[0, :51].copy())
        z.append(env.z[0].copy())
        cmd.append(env.cmd[0].copy())
        if f[0]:
            break
    z, x, cmd = np.array(z), np.array(x), np.array(cmd)
    v = grade(z, x, rw, mode, step)
    hits = z[:, 77] > 0
    first = np.flatnonzero(hits)
    passed = int(v["pass_all"] and not hits.any())
    interval = (z[:, 0] >= 1.18 - 1.0e-6) & (z[:, 0] < 1.34 + 1.0e-6)
    at_pass = bool(len(z) >= 67)
    v.update(
        clear_pass=passed,
        self_ticks=int(hits.sum()),
        contact_ms=round(z[:, 78].sum() * 1000, 3),
        impulse_Ns=float(z[:, 79].sum()),
        first_self_s=round(float(z[first[0], 0]), 3) if len(first) else None,
        first_pair=":".join(m.geom(int(k)).name for k in z[first[0], 81:83])
        if len(first)
        else "",
        contact_fraction=float(z[:, 78].sum() / (len(z) * 0.02)),
        depth_mm=float(1000 * z[:, 80].max()),
        inner_clearance_mm=float(1000 * z[:, 83].min()),
        median_width_mm=float(1000 * np.median(z[:, 85])),
        ankle_pass_mm=float(1000 * z[interval, 85].min()) if at_pass else None,
        pass_gap_mm=float(1000 * z[interval, 83].min()) if at_pass else None,
        post_contact_ms=int(20 * (len(z) - first[0] - 1)) if len(first) else None,
    )
    return v, dict(
        q=x, z=z, cmd=cmd, mem=mem, reward=rw, mom=np.array(mom), parts=np.array(parts)
    )


def table(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
