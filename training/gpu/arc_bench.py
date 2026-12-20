"""Native MuJoCo steering checks. A spin, a fall or a sideways slip is not a turn."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from arc_net import restore
from endurance import ROOT, build, native
from steering import RATE, load


def suite(rate=RATE):
    names = [
        "straight",
        "left",
        "right",
        "late_left",
        "late_right",
        "pulse_left",
        "pulse_right",
    ]
    x = np.zeros((600, len(names), 3), dtype=np.float32)
    x[:, :, 0] = 0.1
    for j, sign in enumerate((1, -1)):
        x[:, 1 + j, 2] = sign * rate
        x[75:, 3 + j, 2] = sign * rate
        x[50:210, 5 + j, 2] = sign * rate
    return names, x


def grade(z, yaw, request):
    desired = np.cumsum(request[:, 2], dtype=np.float64) / 50
    n = len(yaw)
    travel = np.diff(z[:, 1:3], axis=0, prepend=[[0.0, 0.0]])
    progress = float((travel[:, 0] * np.cos(yaw) + travel[:, 1] * np.sin(yaw)).sum())
    bad = np.flatnonzero(z[:, 22])
    success = not len(bad)
    swing = []
    for foot in (0, 1):
        loads = z[:, 11 + 2 * foot : 13 + 2 * foot].sum(-1)
        edges = np.diff(np.r_[0, (loads < 0.05).astype(int), 0])
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            if a and b < n and b - a >= 5 and z[a:b, 9 + foot].max() > 0.002:
                swing.append((int(b), "RL"[foot]))
    seq = "".join(k for _, k in sorted(swing))
    target = float(desired[-1])
    actual = float(yaw[-20:].mean())
    err = float(np.abs(yaw - desired).mean())
    track = (
        abs(actual) < 0.35
        if abs(target) < 0.01
        else 0.5 <= actual / target <= 1.5 and np.sign(target) * z[-1, 2] > 0.025
    )
    success = (
        success
        and track
        and progress > 0.045 * n / 50
        and len(seq) >= 4
        and "L" in seq
        and "R" in seq
    )
    return dict(
        passed=bool(success),
        target_deg=round(float(np.degrees(target)), 2),
        yaw_deg=round(float(np.degrees(actual)), 2),
        mae_deg=round(float(np.degrees(err)), 2),
        forward_mm=round(progress * 1000, 1),
        xy_mm=(1000 * z[-1, 1:3]).round(1).tolist(),
        fall_s=round((int(bad[0]) + 1) / 50, 2) if len(bad) else None,
        self_contact_ticks=int((z[:, 77] > 0).sum()),
        unloads=seq,
    )


def main(args):
    names, requests = suite(args.rate)
    torch.set_num_threads(1)
    plant = build()
    m = len(names)
    n = args.reps * m
    plant.init(os.fsencode(ROOT / "simulation/Inertial.xml"), n, 8)
    args.out.mkdir(parents=True, exist_ok=True)
    for path in args.paths:
        key = path.parent.name + "-" + path.stem
        model = restore(load(path))
        z, yaw, state, actions = native(
            plant, model, "arc", args.seed, args.reps, None, profiles=requests
        )
        rows = []
        for i in range(n):
            for t in [300, 600]:
                rows.append(
                    dict(
                        case=names[i % m],
                        rep=i // m,
                        seconds=t // 50,
                        **grade(z[:t, i], yaw[:t, i], requests[:t, i % m]),
                    )
                )
        (args.out / (key + ".json")).write_text(json.dumps(rows, indent=2) + "\n")
        if args.save:
            np.savez_compressed(
                args.out / (key + ".npz"),
                state=state,
                metrics=z[:, :m],
                yaw=yaw[:, :m],
                commands=actions,
                requests=requests,
                tasks=names,
            )
        print(
            key,
            [
                (
                    t,
                    [
                        sum(
                            x["passed"]
                            for x in rows
                            if x["case"] == name and x["seconds"] == t
                        )
                        for name in names
                    ],
                )
                for t in [6, 12]
            ],
            "clean 6s",
            [
                (x["yaw_deg"], x["fall_s"])
                for x in rows
                if x["rep"] == 0 and x["seconds"] == 6
            ],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--reps", type=int, default=4)
    p.add_argument("--seed", type=int, default=40118)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rate", type=float, default=RATE)
    p.add_argument("--save", action="store_true")
    main(p.parse_args())
