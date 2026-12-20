"""Paired stress holdout. Episodes last 8 seconds including a final recovery window."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from compass import restore as omni_restore
from endurance import ROOT, build, decode, native
from landing import Handoff
from steering import load
from storm import restore
from storm_bench import Legacy, grade


def trials(seed, count):
    rng = np.random.default_rng(seed)
    t = np.arange(400)
    cols = []
    weather = []
    labels = []
    for _ in range(count):
        rate = rng.choice([0.12, -0.12])
        stop = rng.integers(132, 280)
        tap = rng.integers(2, 10)
        enter = rng.integers(67, 157)
        ice = rng.integers(43, 112)
        grip = rng.uniform(0.56, 1.27)
        phi = rng.uniform(0, 6.28)
        omega = rng.uniform(-0.14, 0.14)
        strength = rng.uniform(0.045, 0.19)
        force = (
            np.stack([np.sin(phi + t * omega), np.cos(phi + t * omega)], 1) * strength
        )
        for i in rng.integers(15, 375, size=6):
            force[i : i + rng.integers(2, 7)] += rng.uniform(-0.55, 0.55, (1, 2))
        for label in [
            "steady",
            "rapid_yaw",
            "rapid_stop",
            "turn_stop",
            "ice_patch",
            "ice",
            "gusts",
            "chaos",
        ]:
            labels.append(label)
            x = np.zeros((len(t), 3), "f")
            x[:, 0] = 0.10
            w = np.zeros_like(x, dtype="d")
            w[:, 0] = grip
            if label == "rapid_yaw":
                x[70:270, 2] = np.where(t[70:270] // tap % 2, rate, -rate)
            if label == "rapid_stop":
                x[70:270, 0] *= t[70:270] // tap % 2
            if label == "turn_stop":
                x[:stop, 2] = rate
                x[stop:] = 0
            if label == "ice":
                w[:, 0] = 0.04
            if label in ["ice_patch", "chaos"]:
                w[enter : enter + ice, 0] = 0.04
                w[enter + ice : enter + ice + 60, 0] = 1.32
            if label in ["gusts", "chaos"]:
                w[:, 1:] = force
            if label == "chaos":
                order = rng.permutation(27)
                dirs = (
                    np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1]))
                    .reshape(3, -1)
                    .T[order]
                )
                x[64:253] = dirs.repeat(7, 0) * [0.10, 0.06, 0.4]
                x[:, 0] = x[:, 0].clip(-0.065, 0.10)
            cols.append(x)
            weather.append(w)
    return labels, np.stack(cols, 1), np.stack(weather, 1)


def run(a):
    labels, cmd, w = trials(a.seed, a.count)
    n = len(labels)
    torch.set_num_threads(1)
    p = build()
    p.init(os.fsencode(ROOT / "simulation/Inertial.xml"), n, 8)
    a.out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(a.out / "requests.npz", labels=labels, cmd=cmd, weather=w)
    for fn in a.paths:
        weights = load(fn)
        key = fn.parent.name + "-" + fn.stem
        x = cmd.copy()
        if (
            "intent.weight" in weights or "adapter" in weights
        ) or "parent.head.weight" in weights:
            actor = (
                omni_restore(weights)
                if ("intent.weight" in weights or "adapter" in weights)
                else restore(weights)
            )
            if a.gate:
                actor = Handoff(actor, json.loads(a.gate.read_text()))
                key += "-gate"
        else:
            actor = Legacy(decode(weights))
            x[:, :, 1] = 0
            x[:, :, 0] = 0.1 * (x[:, :, 0] > 0)
            x[:, :, 2] = np.sign(x[:, :, 2]) * 0.12 * (x[:, :, 0] > 0)
        z, y, state, u = native(
            p,
            actor,
            "arc",
            a.seed,
            1,
            None,
            profiles=x,
            weather=w,
            course_feedback=True,
        )
        rows = []
        for j, label in enumerate(labels):
            m = z[:, j]
            theta = y[:, j]
            row = grade("cruise", m, theta, cmd[:, j])
            row.update(case=label, rep=j // 8)
            if label == "turn_stop":
                k = np.flatnonzero(cmd[:, j, 0] == 0)[0]
                xy = m[:, 1:3]
                delta = theta[-25:].mean() - theta[k - 1]
                drift = np.linalg.norm(xy[k:] - xy[k - 1], axis=1).max()
                sign = np.sign(cmd[0, j, 2])
                settled = np.linalg.norm(xy[k + 50 :] - xy[k + 50], axis=1).max()
                row.update(
                    release=int(k),
                    delta_deg=float(np.degrees(delta)),
                    drift_mm=float(drift * 1000),
                )
                row["pass"] = bool(
                    row["up"]
                    and xy[k - 1, 0] > 0.1
                    and sign * theta[k - 1] > 0.1
                    and abs(delta) <= np.deg2rad(15)
                    and drift < 0.08
                    and settled < 0.05
                )
            elif label in ["rapid_yaw", "rapid_stop", "chaos"]:
                row["pass"] = bool(
                    row["up"]
                    and row["slip"] < 0.035
                    and len(set(row["footfalls"])) == 2
                    and np.linalg.norm(m[-1, 1:3] - m[270, 1:3]) > 0.115
                    and row["mae"] < 0.6
                    and row["forward"] > 0.19
                )
            if isinstance(actor, Handoff):
                row["continued_ticks"] = int(np.sum(np.asarray(actor.delays)[:, j]))
                row["idle_requested_ticks"] = int((x[:, j, :] == 0).all(1).sum())
            rows.append(row)
        (a.out / (key + ".json")).write_text(json.dumps(rows, indent=2) + "\n")
        print(
            key,
            {
                label: [
                    sum(r[k] for r in rows if r["case"] == label)
                    for k in ["pass", "up"]
                ]
                for label in dict.fromkeys(labels)
            },
            flush=True,
        )
        if a.save:
            np.savez_compressed(
                a.out / (key + ".npz"),
                state=state[:, :8],
                metrics=z[:, :8],
                yaw=y[:, :8],
                actions=u[:, :8],
                requests=x[:, :8],
                weather=w[:, :8],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=700827)
    p.add_argument("--count", type=int, default=16)
    p.add_argument("--save", action="store_true")
    p.add_argument("--gate", type=Path)
    run(p.parse_args())
