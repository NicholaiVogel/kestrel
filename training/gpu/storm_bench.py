"""Independent 1 kHz CPU MuJoCo. Count motion and direction, not just survival."""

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


def suite(reps, seed):
    rng = np.random.default_rng(seed)
    names = [
        "cruise",
        "idle",
        "back",
        "strafeL",
        "strafeR",
        "pivotL",
        "pivotR",
        "arcL",
        "arcR",
        "brakeL",
        "brakeR",
        "spam",
        "tap",
        "ice",
        "patch",
        "wind",
        "mixed",
        "diagonal",
    ]
    n = len(names)
    t = np.arange(400)
    cmd = np.zeros((400, n, 3), "f")
    cmd[:, :, 0] = 0.10
    cmd[:, 1] = 0
    cmd[:, 2, 0] = -0.065
    cmd[:, 3:7] = 0
    cmd[:, 3:5, 1] = [0.06, -0.06]
    cmd[:, 5:9, 2] = [0.4, -0.4] * 2
    cmd[:, 9:11, 2] = [0.12, -0.12]
    cmd[211:, 9:11] = 0
    cmd[80:275, 11, 2] = np.where((t[80:275] // 4) % 2, 0.12, -0.12)
    cmd[80:275, 12, 0] = 0.1 * ((t[80:275] // 6) % 2)
    cmd[60:260, 16] = rng.choice([-1.0, 0.0, 1.0], (20, 3)).repeat(10, 0) * [
        0.1,
        0.06,
        0.4,
    ]
    cmd[:, 16, 0] = cmd[:, 16, 0].clip(-0.065, 0.1)
    cmd[:, 17] = [0.1, 0.06, 0.4]
    weather = np.zeros((400, reps, n, 3))
    weather[:, :, :, 0] = 0.83
    for i in range(reps):
        a = weather[:, i]
        if i:
            a[:, :, 0] = rng.uniform(0.49, 1.2)
        a[:, 13, 0] = 0.04
        a[120:245, 14, 0] = 0.04
        a[245:320, 14, 0] = 1.24
        for j in [15, 16]:
            angle = t * 0.063 + rng.uniform(-np.pi, np.pi)
            a[:, j, 1:] = np.stack([np.cos(angle), np.sin(angle)], 1) * 0.14
            for k in range(40, 365, 48):
                a[k : k + 4, j, 1:] += rng.uniform(-0.72, 0.72, 2)
        a[::1, 16, 0] = np.repeat([0.83, 0.43, 0.04, 1.23, 0.22, 0.69, 0.04, 0.83], 50)
    return names, cmd, weather.reshape(400, -1, 3)


def grade(name, z, y, x):
    xy = z[:, 1:3]
    end = xy[-20:].mean(0)
    delta = np.diff(xy, axis=0, prepend=[[0, 0]])
    c, s = np.cos(y), np.sin(y)
    f, l = (
        np.sum(delta[:, 0] * c + delta[:, 1] * s),
        np.sum(delta[:, 1] * c - delta[:, 0] * s),
    )
    events = []
    for j in [0, 1]:
        m = np.diff(np.r_[0, (z[:, 11 + j * 2 : 13 + j * 2].sum(1) < 0.05), 0])
        for a, b in zip(np.flatnonzero(m == 1), np.flatnonzero(m == -1)):
            if a and b < len(z) and b - a >= 5 and z[a:b, 9 + j].max() > 0.002:
                events.append((b, j))
    seq = "".join("RL"[j] for _, j in sorted(events))
    slip = z[:, 15].mean()
    stepping = sum(a != b for a, b in zip(seq, seq[1:])) >= 3 and slip < 0.035
    bad = np.flatnonzero(z[:, 22])
    up = not len(bad)
    sign = 1 if name.endswith("L") else -1
    angle = y[-20:].mean()
    error = np.abs(y - np.cumsum(x[:, 2]) * 0.02).mean()
    clean = stepping and f > 0.35 and abs(l) < 0.24 and error < 0.45
    if name == "idle":
        clean = np.linalg.norm(xy, axis=1).max() < 0.035 and abs(angle) < 0.2
    elif name == "back":
        clean = stepping and f < -0.22 and abs(l) < 0.15 and error < 0.35
    elif name.startswith("strafe"):
        clean = stepping and sign * l > 0.18 and abs(f) < 0.14 and error < 0.35
    elif name.startswith("pivot"):
        clean = (
            stepping
            and 1.6 < angle * sign < 4.8
            and np.linalg.norm(xy, axis=1).max() < 0.12
        )
    elif name.startswith("arc"):
        clean = stepping and f > 0.32 and 1.6 < angle * sign < 4.8 and error < 0.65
    elif name.startswith("brake"):
        clean = (
            xy[210, 0] > 0.15
            and sign * y[210] > 0.16
            and np.linalg.norm(xy[211:] - xy[210], axis=1).max() <= 0.08
            and abs(angle - y[210]) <= np.deg2rad(15)
            and np.linalg.norm(xy[261:] - xy[261], axis=1).max() < 0.05
        )
    elif name in ("spam", "tap", "mixed"):
        clean = (
            stepping
            and np.linalg.norm(xy[-1] - xy[275]) > 0.11
            and error < 0.6
            and f > 0.2
        )
    elif name == "diagonal":
        clean = stepping and l > 0.12 and f > 0.3 and 1.6 < angle < 4.8
    return dict(
        case=name,
        **{"pass": bool(up and clean)},
        up=up,
        fall=None if up else (int(bad[0]) + 1) / 50,
        forward=round(float(f), 3),
        lateral=round(float(l), 3),
        yaw=round(float(angle), 3),
        mae=round(float(error), 3),
        footfalls=seq,
        slip=round(float(slip), 5),
        end=end.tolist(),
    )


class Legacy(torch.nn.Module):
    # Reproduce the commands the 06 interface can express. Unsupported axes are ignored.
    def __init__(self, actor):
        super().__init__()
        self.a = Handoff(
            actor, json.loads((ROOT / "viewer/public/drive/landing.json").read_text())
        )

    def forward(self, x, h):
        return self.a(x, h)


def evaluate(args):
    torch.set_num_threads(1)
    names, cmd, weather = suite(args.reps, args.seed)
    m = len(names)
    n = m * args.reps
    p = build()
    p.init(os.fsencode(ROOT / "simulation/Inertial.xml"), n, 8)
    args.out.mkdir(exist_ok=True, parents=True)
    print(names, flush=True)
    for path in args.paths:
        key = path.parent.name + "-" + path.stem
        weights = load(path)
        x = cmd.copy()
        if (
            "intent.weight" in weights or "adapter" in weights
        ) or "parent.head.weight" in weights:
            model = (
                omni_restore(weights)
                if ("intent.weight" in weights or "adapter" in weights)
                else restore(weights)
            )
        else:
            model = Legacy(decode(weights))
            x[:, :, 1] = 0
            x[:, :, 0] = 0.1 * (x[:, :, 0] > 0)
            x[:, :, 2] = np.sign(x[:, :, 2]) * 0.12 * (x[:, :, 0] > 0)
        z, y, state, u = native(
            p,
            model,
            "arc",
            args.seed,
            args.reps,
            None,
            profiles=x,
            weather=weather,
            course_feedback=True,
        )
        rows = [
            dict(rep=i // m, **grade(label, z[:, i], y[:, i], cmd[:, i % m]))
            for i, label in enumerate(names * args.reps)
        ]
        (args.out / (key + ".json")).write_text(json.dumps(rows, indent=2) + "\n")
        print(
            key,
            [sum(r["pass"] for r in rows[j::m]) for j in range(m)],
            "up",
            sum(r["up"] for r in rows),
            "/ ",
            len(rows),
            flush=True,
        )
        if args.save:
            np.savez_compressed(
                args.out / (key + ".npz"),
                metrics=z[:, :m],
                yaw=y[:, :m],
                state=state,
                commands=u,
                weather=weather,
                requests=x,
                tasks=names,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=70711)
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--save", action="store_true")
    evaluate(p.parse_args())
