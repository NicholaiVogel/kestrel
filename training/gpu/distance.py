"""Long native command assessment. Stay on course and keep walking in every 6 s block."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from course import unpack
from endurance import ROOT, build, native
from steering import load


def profiles(seconds):
    assert seconds >= 6 and seconds % 6 == 0
    t = np.arange(50 * seconds)
    names = ["straight", "left", "right", "weave", "mirror"]
    cmd = np.zeros((len(t), 5, 3), np.float32)
    cmd[:, :, 0] = 0.1
    cmd[:, 1:3, 2] = [0.12, -0.12]
    cmd[:, 3:, 2] = np.where((t[:, None] // 300) % 2, -1, 1) * np.array([0.12, -0.12])
    return names, cmd


def grade(z, yaw, cmd):
    assert len(z) % 300 == 0
    intended = np.cumsum(cmd[:, 2], dtype="d") / 50
    error = np.abs(np.unwrap(yaw) - intended)
    displacement = np.diff(z[:, 1:3], axis=0, prepend=[[0, 0]])
    progress = (displacement * np.stack([np.cos(yaw), np.sin(yaw)], 1)).sum(1)
    falls = np.flatnonzero(z[:, 22])
    n = int(falls[0]) if len(falls) else len(z)
    events = []
    for j in range(2):
        lift = z[:n, 11 + 2 * j : 13 + 2 * j].sum(1) < 0.05
        d = np.diff(np.r_[0, lift, 0])
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            if a and b < n and b - a >= 5 and z[a:b, 9 + j].max() > 0.002:
                events.append((int(b), "RL"[j]))
    events.sort()
    blocks = []
    for a in range(0, len(z), 300):
        b = a + 300
        seq = "".join(k for t, k in events if a <= t < b)
        mm = progress[a:b].sum() * 1000
        err = error[a:b].mean()
        alternations = sum(x != y for x, y in zip(seq, seq[1:]))
        blocks.append(
            dict(
                valid=bool(
                    b <= n and 270 <= mm <= 900 and err < 0.35 and alternations >= 3
                ),
                mm=round(float(mm), 2),
                mae_deg=round(float(np.degrees(err)), 2),
                feet=seq,
            )
        )
    return {
        "pass": all(b["valid"] for b in blocks),
        "blocks": blocks,
        "first_fall_s": (n + 1) / 50 if n < len(z) else None,
        "walk_m": round(float(progress[:n].sum()), 4),
        "peak_heat": round(float(z[: max(n, 1), 46:66].max()), 4),
        "contact_ticks": int((z[:n, 77] > 0).sum()),
        "slip_mm_s": round(float(z[: max(1, n), 15].mean() * 1000), 3),
        "clip_fraction": round(float(z[: max(1, n), 16].mean()), 5),
        "bus_limited": int((z[:n, 68] > 0).sum()),
        "end_xy_mm": (z[-1, 1:3] * 1000).round(2).tolist(),
    }


def evaluate(args):
    names, cmd = profiles(args.seconds)
    m = len(names)
    torch.set_num_threads(1)
    p = build()
    p.init(os.fsencode(ROOT / "simulation/Inertial.xml"), m * args.reps, 8)
    args.out.mkdir(exist_ok=True, parents=True)
    for path in args.paths:
        name = path.parent.name + "-" + path.stem
        z, y, x, u = native(
            p,
            unpack(load(path)),
            "arc",
            args.seed,
            args.reps,
            None,
            profiles=cmd,
            course_feedback=True,
        )
        rows = [
            dict(case=label, rep=i // m, **grade(z[:, i], y[:, i], cmd[:, i % m]))
            for i, label in enumerate(names * args.reps)
        ]
        (args.out / (name + ".json")).write_text(json.dumps(rows, indent=2) + "\n")
        if args.save:
            np.savez_compressed(
                args.out / (name + ".npz"),
                state=x,
                metrics=z[:, :m],
                yaw=y[:, :m],
                commands=u,
                requests=cmd,
                tasks=names,
            )
        print(
            name,
            [sum(r["pass"] for r in rows[j::m]) for j in range(m)],
            "blocks",
            sum(b["valid"] for r in rows for b in r["blocks"]),
            "nominal",
            [(r["first_fall_s"], r["walk_m"], r["peak_heat"]) for r in rows[:m]],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--seconds", type=int, default=30)
    p.add_argument("--seed", type=int, default=61803)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--save", action="store_true")
    evaluate(p.parse_args())
