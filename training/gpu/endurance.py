"""Independent native physics, fixed-duration command and ground recovery tests."""

import argparse
import ctypes as ct
import json
import os
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from course import Course, unpack as decode
from command_net import waypoint
from command_replay import ROOT, build, observe
from transitions import tilted

WALK = ["forward", "slow", "fast", "idle", "stop", "delay", "restart", "point"]
RISE = ["front", "back", "side-a", "side-b"]


def swings(z):
    events = []
    for leg in range(2):
        load = z[:, 11 + leg * 2 : 13 + leg * 2].sum(1)
        bounds = np.diff(np.r_[0, (load < 0.05).astype(int), 0])
        for a, b in zip(np.flatnonzero(bounds == 1), np.flatnonzero(bounds == -1)):
            if a == 0 or b == len(z) or b - a < 5:
                continue
            if z[a:b, 9 + leg].max() > 0.002 and z[b, 7 + leg] - z[a, 7 + leg] > 0.01:
                events.append((int(b), "RL"[leg]))
    return sorted(events)


def judge(z, task):
    bad = np.flatnonzero(z[:, 22])
    n = int(bad[0]) if len(bad) else len(z)
    xy = z[:, 1:3]
    events = swings(z[:n])
    seq = "".join(k for _, k in events)
    stride = len(seq) >= 4 and "L" in seq and "R" in seq
    success = not len(bad)
    drift = float(np.linalg.norm(xy[250:] - xy[250], axis=-1).max())
    if task in ("rise", *RISE):
        success = not z[-50:, 22].any() and (z[-50:, 11:15].sum(1) > 0.5).mean() > 0.9
    elif task == "idle":
        success &= np.linalg.norm(xy, axis=1).max() < 0.025
    elif task == "stop":
        success &= stride and xy[199, 0] > 0.20 and drift < 0.05
    elif task == "point":
        success &= stride and np.linalg.norm(xy[-25:] - [0.4, 0], axis=1).max() < 0.04
    else:
        if task == "delay":
            success &= np.linalg.norm(xy[:100], axis=1).max() < 0.025
        if task == "restart":
            success &= (
                np.linalg.norm(xy[200:300] - xy[200], axis=1).max() < 0.05
                and xy[-1, 0] - xy[300, 0] > 0.20
            )
        expected = {"slow": 0.085, "fast": 0.115}.get(task, 0.1) * {
            "delay": 10,
            "restart": 9,
        }.get(task, 12)
        success &= (
            stride
            and 0.5 * expected <= xy[-1, 0] <= 1.5 * expected
            and abs(xy[-1, 1]) < 0.2
            and xy[-1, 0] - xy[-151, 0] > 0.10
            and any(t >= 450 for t, _ in events)
        )
    return {
        "pass": bool(success),
        "first_fall": round((n + 1) / 50, 2) if n < len(z) else None,
        "seq": seq,
        "end_mm": (xy[-1] * 1000).round(2).tolist(),
        "x4_mm": round(float(1000 * xy[199, 0]), 2),
        "max_height_mm": round(float(z[:, 3].max() * 1000), 2),
        "drift_after5_mm": round(1000 * drift, 2),
        "contacts": int((z[:, 77] > 0).sum()),
    }


def native(
    plant,
    model,
    mode,
    seed,
    reps,
    out,
    stop_ticks=None,
    tilt_angles=None,
    restart_pairs=None,
    profiles=None,
    course_feedback=False,
    weather=None,
    availability=None,
):
    model.eval()
    tasks = RISE if mode == "rise" else WALK
    if profiles is not None:
        assert mode == "arc" and profiles.shape[2] == 3
        tasks = list(range(profiles.shape[1]))
        commands = torch.as_tensor(profiles, dtype=torch.float32).repeat(1, reps, 1)
        headings = []
    if restart_pairs:
        assert mode == "restart" and stop_ticks is None and tilt_angles is None
        tasks = [f"{a}:{b}" for a, b in restart_pairs]
        brakes, starts = torch.tensor(restart_pairs).repeat(reps, 1).T
    if tilt_angles is not None:
        assert mode == "tilt" and stop_ticks is None
        tasks = [f"{deg}:{side}" for deg in tilt_angles for side in RISE]
    if stop_ticks is not None:
        assert mode == "stop" and all(100 <= t < 400 for t in stop_ticks)
        tasks = [f"stop-{t}" for t in stop_ticks]
        limits = torch.tensor(stop_ticks).repeat(reps)
    n = len(tasks) * reps
    if availability is not None:
        assert profiles is not None and availability.shape == (len(profiles), n, 20)
        availability = np.ascontiguousarray(availability, dtype=np.float64)
        assert (
            np.isfinite(availability).all()
            and availability.min() >= 0
            and availability.max() <= 1
        )
        plant.tick_failure.argtypes = [ct.c_void_p] * 6 + [ct.c_int]
        plant.tick_failure.restype = None
    if weather is not None:
        assert profiles is not None and weather.shape == (len(profiles), n, 3)
        weather = np.ascontiguousarray(weather, dtype=np.float64)
        assert np.isfinite(weather).all() and (weather[:, :, 0] > 0).all()
        plant.tick_weather.argtypes = [ct.c_void_p] * 5 + [ct.c_int]
        plant.tick_weather.restype = None
    rng = np.random.default_rng(seed)
    names = tasks * reps
    plant.tick_continuous.argtypes = [ct.c_void_p] * 4 + [ct.c_int]
    plant.tick_continuous.restype = None
    m = mj.MjModel.from_xml_path(str(ROOT / "simulation/Inertial.xml"))
    d = mj.MjData(m)
    q = np.tile(np.load(ROOT / "training/data/reset.npy"), (n, 1))
    v = np.zeros((n, 46))
    base = q[0, m.jnt_qposadr[m.actuator_trnid[:, 0]]].copy()
    bounds = np.array(
        [0.32, 0.32, 0.92, 1.15, 0.69, 0.69] * 2 + [0.85, 0.5, 0.84] * 2 + [0.65, 0.46]
    )
    lane = np.arange(n, dtype="i")
    cfg = np.tile(
        [
            1.0,
            1.0,
            0.83,
            0.0015,
            1,
            2.5,
            1,
            0,
            0,
            16,
            999,
            0,
            500,
            20,
            0,
            0,
            0.25,
            0,
            35,
            4,
        ],
        (n, 1),
    )
    for j in range(1, reps):
        rows = slice(len(tasks) * j, len(tasks) * (j + 1))
        cfg[rows, 2] = rng.uniform(0.4, 1.2)
        cfg[rows, 10] = rng.uniform(0.6, 3.4)
        cfg[rows, 11] = rng.uniform(-0.5, 0.5)
        cfg[rows, 17] = rng.uniform(-0.4, 0.4)
        cfg[rows, 0] = rng.uniform(0.94, 1.04)
    if tilt_angles is not None:
        q[:] = np.tile(tilted(m, q[0], tilt_angles), (reps, 1))
        v[len(tasks) :, 3:6] = rng.uniform(-0.5, 0.5, (n - len(tasks), 3))
    if mode == "rise":
        for i in range(n):
            q[i, 3:7] = 0
            q[i, 3] = 2**-0.5
            q[i, 5 if i % 4 < 2 else 4] = (-1) ** i * 2**-0.5
            d.qpos[:] = q[i]
            mj.mj_forward(m, d)
            bottom = min(
                d.geom_xpos[g, 2] - np.abs(d.geom_xmat[g, 6:]) @ m.geom_size[g]
                for g in range(m.ngeom)
                if m.geom_bodyid[g] and m.geom_conaffinity[g] & 1
            )
            q[i, 2] += 0.001 - bottom
            if i >= 4:
                v[i, 3:6] = rng.uniform(-0.5, 0.5, 3)
    s = np.zeros((n, 117))
    z = np.zeros((n, 98))
    x = np.zeros((n, 369))
    h = torch.zeros(1, n, 96)
    if course_feedback:
        from command_net import heading
        from course import wrap

        desired = torch.zeros(n)
    plant.selected(
        lane.ctypes.data,
        cfg.ctypes.data,
        q.ctypes.data,
        v.ctypes.data,
        s.ctypes.data,
        n,
    )
    states = []
    metrics = []
    requests = []
    actions = []
    with torch.no_grad():
        for tick in range(600 if profiles is None else len(profiles)):
            cmd = torch.zeros(n, 3)
            if profiles is not None:
                cmd = commands[tick]
            elif restart_pairs:
                cmd[:, 0] = 0.1 * ((tick < brakes) | (tick >= starts))
            elif stop_ticks is not None:
                cmd[:, 0] = 0.1 * (tick < limits)
            elif mode == "walk":
                cmd[:, 0] = torch.tensor(
                    [
                        0.1,
                        0.085,
                        0.115,
                        0,
                        0.1 * (tick < 200),
                        0.1 * (tick >= 100),
                        0.1 * (tick < 150 or tick >= 300),
                        0,
                    ]
                    * reps
                )
                cmd[7::8] = waypoint(
                    torch.tensor([0.4, 0]) - torch.Tensor(s[7::8, :2]),
                    torch.Tensor(s[7::8, 3:7]),
                )
            joints = np.c_[
                (s[:, 13:33] - base) * 2,
                s[:, 33:53] * 0.14,
                (s[:, 53:73] - base) * 2,
                s[:, 73:93] * 2,
            ]
            obs = observe(
                torch.Tensor(joints),
                torch.Tensor(s[:, 93:97]),
                torch.Tensor(s[:, 97:103]),
                torch.Tensor(s[:, 109:117]),
                cmd,
            )
            if course_feedback:
                error = wrap(desired - heading(torch.Tensor(s[:, 93:97])))
                obs = torch.cat((obs, error[:, None]), dim=-1)
                desired += cmd[:, 2] * 0.02
            a, h = model(obs[None], h)
            motor = np.ascontiguousarray(base + bounds * a[0].numpy().clip(-1, 1))
            assert np.isfinite(motor).all()
            pointers = (motor.ctypes.data, z.ctypes.data, s.ctypes.data, x.ctypes.data)
            if availability is not None:
                plant.tick_failure(
                    *pointers,
                    None if weather is None else weather[tick].ctypes.data,
                    availability[tick].ctypes.data,
                    n,
                )
            elif weather is None:
                plant.tick_continuous(*pointers, n)
            else:
                plant.tick_weather(*pointers, weather[tick].ctypes.data, n)
            assert (
                np.isfinite(x).all() and np.max(abs(z[:, 0] - (tick + 1) * 0.02)) < 1e-6
            )
            metrics.append(z.copy())
            if profiles is not None:
                qw, qx, qy, qz = x[:, 3:7].T
                headings.append(
                    np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy**2 + qz**2))
                )
            states.append(x[: len(tasks)].copy())
            requests.append(cmd[: len(tasks)].numpy())
            actions.append(motor[: len(tasks)].copy())
    result = []
    traces = np.array(metrics)
    if profiles is not None:
        return (
            traces,
            np.unwrap(np.stack(headings), axis=0),
            np.array(states),
            np.array(actions),
        )
    for i, key in enumerate(names):
        z = traces[:, i]
        if restart_pairs:
            a, b = int(brakes[i]), int(starts[i])
            xy = z[:, 1:3]
            drift = float(np.linalg.norm(xy[a + 50 : b] - xy[a + 50], axis=1).max())
            progress = float(xy[-1, 0] - xy[b, 0])
            end = np.flatnonzero(z[:, 22])
            events = swings(z[: int(end[0]) if len(end) else len(z)])
            before = "".join(k for t, k in events if t < a + 25)
            after = "".join(k for t, k in events if t >= b)
            passed = (
                not len(end)
                and xy[a - 1, 0] > 0.001 * a
                and drift < 0.05
                and progress > 0.001 * (600 - b)
                and all("L" in seq and "R" in seq for seq in [before, after])
            )
            stats = {
                "pass": bool(passed),
                "before": before,
                "after": after,
                "drift_mm": 1000 * drift,
                "resume_mm": 1000 * progress,
                "first_fall": (int(end[0]) + 1) / 50 if len(end) else None,
            }
        elif stop_ticks is not None:
            t = int(limits[i])
            start = t + 50
            xy = z[:, 1:3]
            end = np.flatnonzero(z[:, 22])
            cutoff = int(end[0]) if len(end) else len(z)
            traveled = float(xy[t - 1, 0])
            drift = float(np.linalg.norm(xy[start:] - xy[start], axis=1).max())
            seq = "".join(side for _, side in swings(z[: min(cutoff, t + 30)]))
            passed = (
                not len(end)
                and traveled >= 0.001 * t
                and drift < 0.05
                and "L" in seq
                and "R" in seq
            )
            stats = {
                "pass": bool(passed),
                "seq": seq,
                "distance_at_stop_mm": 1000 * traveled,
                "settled_drift_mm": 1000 * drift,
                "first_fall": (cutoff + 1) / 50 if len(end) else None,
            }
        else:
            stats = judge(z, "rise" if tilt_angles is not None else key)
        result.append(dict(case=key, rep=i // len(tasks), **stats))
    if out:
        np.savez_compressed(
            out,
            state=states,
            metrics=traces[:, : len(tasks)],
            commands=actions,
            requests=requests,
            tasks=tasks,
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["walk", "rise", "stop", "tilt", "late", "restart"])
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--reps", type=int, default=8)
    p.add_argument("--seed", type=int, default=32291)
    p.add_argument("--save", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    plant = build()
    stop_ticks = (
        [111, 128, 145, 162, 179, 196, 213, 230, 247, 264, 281, 298]
        if args.mode == "stop"
        else None
    )
    angles = [4, 8, 12, 16, 20, 25, 30, 45, 90] if args.mode == "tilt" else None
    if args.mode == "late":
        stop_ticks = [261, 268, 275, 282, 289, 296, 303, 310, 317, 324, 331, 338]
        args.mode = "stop"
    count = (
        len(angles) * 4
        if angles
        else (len(stop_ticks) if stop_ticks else (8 if args.mode == "walk" else 4))
    )
    pairs = None
    if args.mode == "restart":
        pairs = [
            (t, t + wait)
            for t, wait in zip(
                [107, 123, 139, 155, 171, 187, 203, 219, 235, 251, 267, 283],
                [105, 155, 90, 135, 145, 115, 160, 100, 125, 140, 95, 110],
            )
        ]
        count = len(pairs)
    plant.init(
        os.fsencode(ROOT / "simulation/Inertial.xml"),
        count * args.reps,
        8,
    )
    for path in args.paths:
        actor = decode(torch.load(path, map_location="cpu", weights_only=True))
        key = path.parent.name + "-" + path.stem
        results = native(
            plant,
            actor,
            args.mode,
            args.seed,
            args.reps,
            args.out / (key + ".npz") if args.save else None,
            stop_ticks,
            angles,
            pairs,
            course_feedback=isinstance(actor, Course),
        )
        (args.out / (key + ".json")).write_text(json.dumps(results, indent=2) + "\n")
        print(
            key,
            {
                k: sum(row["pass"] for row in results if row["case"] == k)
                for k in dict.fromkeys(row["case"] for row in results)
            },
            results[0],
            flush=True,
        )
