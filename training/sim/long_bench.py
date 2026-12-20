"""Matched CPU validation. 32 practiced videos + 60 held-out. No optimizer or normalized start pose."""

from evaluate import *
from extend import load, fingerprint
from typing import Any

OUT = Q / "sense250"


def read(f):
    return json.loads(f.read_text())


def clips():
    meta = read(Q / "walk32.json")
    index = read(Q / "manifest.json")["records"]
    bank = {r["name"]: r for r in index}
    known = [bank[r["clip"]] for r in meta["clips"]]
    test = [r for r in index if r["partition"] == "test"]
    assert (
        len(known) == 32
        and len(test) == 60
        and all(r["partition"] == "train" for r in known)
    )
    for key in ("subject", "skeleton", "input_hash", "motion_hash"):
        assert not {r[key] for r in known} & {r[key] for r in test}
    return known + test


def inputs(rows):
    lengths = np.array([min(r["frames"] - 1, N) for r in rows])
    motions = [source(r["name"]) for r in rows]
    features = []
    truth = []
    for r, s, l in zip(rows, motions, lengths):
        n = r["frames"]
        assert len(s["q"]) == n
        clock = deepmimic_env.compute_phase_obs(
            torch.arange(n, dtype=torch.float32) / (n - 1), 6
        ).numpy()
        ti = np.arange(N + 1).clip(max=l)
        features.append(np.c_[s["score"][ti].clip(-5, 5), clock[ti]].astype("f"))
        truth.append(s["q"][ti])
    return np.stack(features, axis=1), np.stack(truth, axis=1), lengths


@torch.no_grad()
def one(e, g, data, file):
    feat, truth, lengths = data
    g.load_state_dict(load(file))
    g.reset_state()
    g.eval()
    g.set_mode(base_agent.AgentMode.TEST)
    e.mode0 = "cold"
    e.reset()
    n = e.n
    stopped = np.zeros(n, bool)
    ticks = np.zeros(n, int)
    passed = np.zeros(n, bool)
    timeline = []
    zs = []
    actions = []
    h = []
    for j in range(N):
        f = feat[j]
        obs = torch.cat(
            (observation(f[:, :184], e.h, e.cfg[:, 9]), torch.from_numpy(f[:, 184:])), 1
        )
        h.append(g.h.numpy().copy())
        act, _ = g._decide_action(obs, {})
        cmd = np.ascontiguousarray(
            np.clip(act.numpy(), e._action_space.low, e._action_space.high),
            dtype=np.float64,
        )
        assert np.isfinite(cmd).all()
        lib.tick(cmd.ctypes.data, e.z.ctypes.data, e.h.ctypes.data, e.x.ctypes.data, n)
        ticks += ~stopped
        failure = e.z[:, 22] > 0
        passed |= (~stopped) & (~failure) & (j + 1 == lengths)
        stopped |= failure | (j + 1 >= lengths)
        timeline.append(e.x[:, :51].copy())
        zs.append(e.z.copy())
        actions.append(cmd)
        if stopped.all():
            break
    return dict(
        ticks=ticks,
        passed=passed,
        q=np.stack(timeline),
        z=np.stack(zs),
        cmd=np.stack(actions),
        hidden=np.stack(h),
    )


def compare(step):
    out = OUT / f"{step:09d}"
    out.mkdir(exist_ok=True, parents=True)
    rows = clips()
    data = inputs(rows)
    _, truth, nt = data
    e, g = make(len(rows), 8, 145913)
    files = {
        "parent": S / "sense/net-025067520.pt",
        "sense250": S / "sense250" / f"net-{step:09d}.pt",
    }
    results = {key: one(e, g, data, file) for key, file in files.items()}
    shared = np.minimum(results["parent"]["ticks"], results["sense250"]["ticks"])
    output = []
    summary = {}
    for key, tr in results.items():
        scores: list[dict[str, Any]] = []
        for i, row in enumerate(rows):
            n = int(tr["ticks"][i])
            l = int(shared[i])
            z = tr["z"][:n, i]
            x = tr["q"][:n, i]
            err = x[:l] - truth[1 : l + 1, i]
            ev = landings(z)
            hits = z[:, 77] > 0
            scores.append(
                dict(
                    policy=key,
                    name=row["name"],
                    kind=row["kind"],
                    label=row["label"],
                    split=row["partition"],
                    ticks=n,
                    horizon=int(nt[i]),
                    full=int(tr["passed"][i]),
                    contact=int(hits.any()),
                    contact_s=float(z[:, 78].sum()),
                    forward_mm=float(1000 * (x[-1, 0] - q0[0])),
                    lateral_mm=float(1000 * (x[-1, 1] - q0[1])),
                    footfalls="".join("RL"[side] for tick, side, dx in ev),
                    forward_events=sum(int(dx > 5) for tick, side, dx in ev),
                    common_ticks=l,
                    common_pose_deg=float(
                        np.sqrt(np.mean(np.degrees(err[:, phys]) ** 2))
                    ),
                    common_root_mm=float(
                        1000 * np.sqrt(np.mean(np.sum(err[:, :3] ** 2, 1)))
                    ),
                )
            )
            if row["name"] in ("37_01", "133_24"):
                np.savez_compressed(
                    out / (row["name"] + "-" + key + ".npz"),
                    q=np.vstack([q0, x]),
                    z=z,
                    cmd=tr["cmd"][:n, i],
                    mem=tr["hidden"][:n, i],
                )
        output += scores
        summary[key] = {}
        for group, subset in [
            ("practiced", scores[:32]),
            ("heldout", scores[32:]),
            ("heldout_walk", [r for r in scores[32:] if r["kind"] == "walk"]),
        ]:
            times = [r["ticks"] * 0.02 for r in subset]
            summary[key][group] = dict(
                clips=len(subset),
                survived=sum(r["full"] for r in subset),
                contact=sum(r["contact"] for r in subset),
                median_s=float(np.median(times)),
                mean_s=float(np.mean(times)),
                forward_events=sum(r["forward_events"] for r in subset),
                full_and_forward=sum(
                    int(r["full"] and r["forward_events"] > 0) for r in subset
                ),
                pose_deg=float(np.mean([r["common_pose_deg"] for r in subset])),
                root_mm=float(np.mean([r["common_root_mm"] for r in subset])),
            )
    assert len(output) == 184
    table(out / "motion-trials.csv", output)
    for item in output:
        if item["name"] == "08_04":
            print(
                "batch crosscheck",
                item["policy"],
                item["ticks"],
                item["footfalls"],
                round(item["forward_mm"]),
            )
    extra = read(Q / "fresh.json")
    assert len(extra) == 19 and not {r["subject"] for r in rows} & {
        r["subject"] for r in extra
    }
    fresh = inputs(extra)
    e, g = make(len(extra), 6, 145913)
    more = []
    for k, path in files.items():
        u = one(e, g, fresh, path)
        sel: list[dict[str, Any]] = []
        for i, row in enumerate(extra):
            n = int(u["ticks"][i])
            z = u["z"][:n, i]
            hit = int((z[:, 77] > 0).any())
            ev = landings(z)
            full = int(u["passed"][i])
            fw = sum(int(dx > 5) for _, _, dx in ev)
            sel.append(
                dict(
                    policy=k,
                    name=row["name"],
                    ticks=n,
                    horizon=int(fresh[2][i]),
                    contact=hit,
                    full=full,
                    forward_events=fw,
                    full_and_forward=int(full and fw > 0),
                )
            )
        more += sel
        summary[k]["fresh"] = dict(
            clips=len(extra),
            survived=int(u["passed"].sum()),
            mean_s=float(u["ticks"].mean() * 0.02),
            full_and_forward=sum(r["full_and_forward"] for r in sel),
            contact=sum(r["contact"] for r in sel),
        )
    table(out / "fresh.csv", more)
    dump(
        out / "motion-summary.json",
        dict(
            step=step,
            hashes={k: fingerprint(f) for k, f in files.items()},
            results=summary,
        ),
    )
    print("sense", step, summary["sense250"], flush=True)


if __name__ == "__main__":
    compare(int(sys.argv[1]))
