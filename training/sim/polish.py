"""Offline bounded contact cleanup. Original request, time, heading and horizontal path remain immutable."""

from primer_codec import *
from concurrent.futures import ProcessPoolExecutor
import csv
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

C = P / "clean"
C.mkdir(exist_ok=True)
joints = [7, 8, 9, 11, 25, 26, 27, 29, 43, 44, 45, 46, 47, 48]
dofs = np.array([m.joint(np.where(m.jnt_qposadr == j)[0][0]).dofadr[0] for j in joints])
cap = np.deg2rad(2.0)
lift = 0.005


def pose(q, x):
    u = q.copy()
    u[:, joints] += x
    for j in [11, 29]:
        u[:, j - 1] = u[:, j]
        u[:, j + 1] = -u[:, j]
    return u


def costs(q, update=False):
    z = np.zeros((len(q), 2))
    step = np.zeros((len(q), len(joints)))
    J = np.empty((3, m.nv))
    K = np.empty_like(J)
    for i, u in enumerate(q):
        d.qpos[:] = u
        mj.mj_fwdPosition(m, d)
        pairs = {}
        for c in d.contact:
            if c.dist >= 0:
                continue
            a, b = m.geom_bodyid[c.geom]
            kind = int(a != 0 and b != 0)
            z[i, kind] = max(z[i, kind], -c.dist)
            if not update:
                continue
            if kind not in pairs or pairs[kind].dist > c.dist:
                pairs[kind] = c
        for key in [1, 0]:
            if key not in pairs:
                continue
            c = pairs[key]
            a, b = m.geom_bodyid[c.geom]
            mj.mj_jac(m, d, J, None, c.pos, int(b))
            mj.mj_jac(m, d, K, None, c.pos, int(a))
            grad = c.frame[:3] @ (J - K)
            g = grad[dofs]
            g[3] += grad[9] - grad[11]
            g[7] += grad[25] - grad[27]
            needed = -c.dist - g @ step[i] + 0.00012
            if needed > 0:
                step[i] += g * needed / (g @ g + (0.009 if key else 0.10) ** 2)
    return z, step


def adjust(r):
    name = r["clip"]
    path = L / (name + ".npz")
    assert path.is_file()
    with np.load(D / "walk32.npz") as z:
        q = z["bankq"][r["offset"] : r["offset"] + r["frames"]].copy()
    with np.load(path) as src:
        q[:, 2] = src["q"][:, 2]
        t = src["t"]
        assert np.array_equal(q[:, phys], src["q"][:, phys])
        before_gap = src["gap"]
    before, _ = costs(q)
    x = np.zeros((len(q), len(joints)))
    dz = np.zeros(len(q))
    best = None
    for iteration in range(6):
        u = pose(q, x)
        u[:, 2] += dz
        err, dx = costs(u, True)
        x = gaussian_filter1d(np.clip(x + dx, -cap, cap), 1.4, axis=0, mode="nearest")
        for k in range(8, len(joints)):
            j = joints[k]
            lower, upper = m.jnt_range[np.flatnonzero(m.jnt_qposadr == j)[0]]
            x[:, k] = x[:, k].clip(
                np.minimum(0.0, lower - q[:, j]), np.maximum(0.0, upper - q[:, j])
            )
        u = pose(q, x)
        need = costs(u)[0][:, 0]
        dz = gaussian_filter1d(
            maximum_filter1d(
                np.minimum(lift, need + 0.00002 * (need > 0)), 5, mode="nearest"
            ),
            1.15,
            mode="nearest",
        )
        u[:, 2] += dz
        after, _ = costs(
            u
        )  # Attenuate the correction itself around any new conflict. Never smooth the recorded motion.
        wt = np.ones(len(q))
        back = np.arange(len(q))
        for trial in range(6):
            bad = np.where(
                (
                    (after > before + 0.00004) | ((before <= 0.0001) & (after > 0.0001))
                ).any(1)
            )[0]
            if len(bad) == 0:
                break
            wt = np.minimum(
                wt,
                1.0
                - np.exp(
                    -0.5 * ((back[:, None] - bad).astype(float) / (2.0 + trial)) ** 2
                ).max(1),
            )
            u = pose(q, x * wt[:, None])
            u[:, 2] += dz
            after, _ = costs(u)
        if ((after > before + 0.00004) | ((before <= 0.0001) & (after > 0.0001))).any():
            continue
        merit = np.sum(after[:, 0] + 2 * after[:, 1])
        if (after.sum(0) <= before.sum(0) + 1e-8).all() and (
            best is None or merit < best[0]
        ):
            best = (merit, u.copy(), after.copy())
    if best is None:
        u = q.copy()
        u[:, 2] += gaussian_filter1d(
            maximum_filter1d(before[:, 0].clip(0, lift), 5), 1.15
        )
        after, _ = costs(u)
    else:
        _, u, after = best
    assert np.array_equal(q[:, :2], u[:, :2]) and np.array_equal(q[:, 3:7], u[:, 3:7])
    change = np.degrees(u[:, phys] - q[:, phys])
    assert abs(change).max() <= 2.000001 and abs(u[:, 2] - q[:, 2]).max() <= lift + 1e-8
    # Never replace a file in library/. Export all passive joints and forward transforms for inspection.
    frames = []
    vel = []
    gap = []
    mom = []
    closure = 0.0
    for i, v in enumerate(u):
        a = max(0, i - 1)
        b = min(len(u) - 1, i + 1)
        mj.mj_differentiatePos(m, d.qvel, t[b] - t[a], u[a], u[b])
        vel.append(d.qvel.copy())
        frames.append(fk(v))
        gap.append(gaps())
        mj.mj_subtreeVel(m, d)
        mom.append(np.r_[d.subtree_angmom[1], d.subtree_linvel[1]])
        closure = max(closure, float(np.max(np.abs(d.efc_pos[:18]))))
    assert closure < 1e-7 and np.isfinite(u).all()
    np.savez_compressed(
        C / (name + ".npz"),
        q=u,
        frames=frames,
        v=vel,
        gap=gap,
        momentum=mom,
        t=t,
        names=names,
        delta_deg=change,
        original=q,
        before=before,
        after=after,
    )
    return dict(
        clip=name,
        frames=len(u),
        peak_deg=float(np.max(abs(change))),
        rms_deg=float(np.sqrt(np.mean(change**2))),
        peak_mm=max((u[:, 2] - q[:, 2]) * 1000),
        orig_floor=int(sum(before[:, 0] > 0.0001)),
        new_floor=int(sum(after[:, 0] > 0.0001)),
        orig_self=int(sum(before[:, 1] > 0.0001)),
        new_self=int(sum(after[:, 1] > 0.0001)),
        closure=closure,
    )


def main():
    files = json.loads((Q / "walk32.json").read_text())["clips"]
    assert len(files) == 32
    with ProcessPoolExecutor(7) as pool:
        rows = list(pool.map(adjust, files))
    with (Q / "corrections.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    allz = [np.load(C / (r["clip"] + ".npz")) for r in files]
    orig = np.concatenate([z["original"] for z in allz])
    u = np.concatenate([z["q"] for z in allz])
    delta = np.concatenate([z["delta_deg"] for z in allz])
    du = np.concatenate([np.diff(z["delta_deg"], axis=0) for z in allz])
    speeds = np.concatenate(
        [np.diff(np.degrees(z["original"][:, phys]), axis=0) for z in allz]
    )
    shift = 1000 * (u[:, 2] - orig[:, 2])
    summary: dict = dict(
        frames=len(u),
        clips=len(files),
        rms_deg=float(np.sqrt(np.mean(delta**2))),
        max_deg=float(abs(delta).max()),
        max_lift_mm=float(shift.max()),
        mean_lift_mm=float(shift.mean()),
        velocity_cosine=float(
            np.sum(speeds * (speeds + du))
            / (np.linalg.norm(speeds) * np.linalg.norm(speeds + du))
        ),
        max_delta_per_tick=float(abs(du).max()),
    )
    for k in ["before", "after"]:
        a = 1000 * np.concatenate([z[k] for z in allz])
        summary[k] = {
            label: dict(
                over_0p1mm=int(sum(v > 0.1)),
                over_1mm=int(sum(v > 1)),
                peak_mm=float(v.max()),
                sum_mm=float(v.sum()),
            )
            for label, v in zip(("floor", "self"), a.T)
        }
    print(summary)
    (Q / "polish.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(
        D / "labels.npz", motor=u[:, qa].astype("f"), old=orig[:, qa].astype("f")
    )


if __name__ == "__main__":
    main()
