"""Native held, delayed, released and reversed steering trials. No resets during a course."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from arc_bench import grade, suite
from course import RATE, Course, unpack
from endurance import ROOT, build, native
from steering import load


def courses():
    labels, cmd = suite(RATE)
    reverse = cmd[:, 1:3].copy()
    reverse[300:, :, 2] *= -1
    return labels + ["left_right", "right_left"], np.concatenate([cmd, reverse], axis=1)


def reversed_turn(yaw, sign):
    mid = sign * yaw[280:300].mean()
    end = sign * yaw[-20:].mean()
    return bool(0.36 <= mid <= 1.08 and 0.36 <= mid - end <= 1.08)


def evaluate(args):
    names, x = courses()
    torch.set_num_threads(1)
    plant = build()
    m = len(names)
    n = m * args.reps
    plant.init(os.fsencode(ROOT / "simulation/Inertial.xml"), n, 8)
    args.out.mkdir(parents=True, exist_ok=True)
    print(names, flush=True)
    for path in args.paths:
        name = path.parent.name + "-" + path.stem
        model = unpack(load(path))
        z, yaw, state, actions = native(
            plant,
            model,
            "arc",
            args.seed,
            args.reps,
            None,
            profiles=x,
            course_feedback=isinstance(model, Course),
        )
        rows = []
        for t in [300, 600]:
            for i in range(n):
                j = i % m
                result = grade(z[:t, i], yaw[:t, i], x[:t, j])
                if j >= 7 and t == 600:
                    result["passed"] = result["passed"] and reversed_turn(
                        yaw[:, i], np.sign(x[0, j, 2])
                    )
                rows.append(dict(case=names[j], rep=i // m, seconds=t // 50, **result))
        (args.out / (name + ".json")).write_text(json.dumps(rows, indent=2) + "\n")
        if args.save:
            np.savez_compressed(
                args.out / (name + ".npz"),
                state=state,
                metrics=z[:, :m],
                yaw=yaw[:, :m],
                commands=actions,
                requests=x,
                tasks=names,
            )
        for t in [6, 12]:
            r = [a for a in rows if a["seconds"] == t]
            print(
                name,
                t,
                "pass",
                [sum(a["passed"] for a in r[i::m]) for i in range(m)],
                "up",
                sum(a["fall_s"] is None for a in r),
                "nominal",
                [round(a["yaw_deg"]) if a["fall_s"] is None else "F" for a in r[:m]],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--reps", type=int, default=4)
    p.add_argument("--seed", type=int, default=50121)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--save", action="store_true")
    evaluate(p.parse_args())
