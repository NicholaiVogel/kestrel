"""Matched ice sensitivities. Fixed nominal ice is a single trajectory, not 16 trials."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from compass import restore as omni_restore
from endurance import ROOT, build, decode, native
from steering import load
from storm import restore
from storm_bench import Legacy, grade


def main(a):
    torch.set_num_threads(1)
    rng = np.random.default_rng(a.seed)
    n = 24
    m = 3
    p = build()
    p.init(os.fsencode(ROOT / "simulation/Inertial.xml"), n * m, 8)
    a.out.mkdir(exist_ok=True, parents=True)
    cmd = np.zeros((400, m, 3), np.float32)
    cmd[:, :, 0] = 0.10
    weather = np.zeros((400, n, m, 3))
    weather[:, :, :, 0] = 0.83
    for i in range(n):
        mu = rng.uniform(0.025, 0.065)
        k = rng.integers(70, 156)
        h = rng.integers(65, 130)
        weather[:, i, 0, 0] = mu
        weather[k : k + h, i, 1, 0] = mu
        weather[k + h :, i, 1, 0] = rng.uniform(0.48, 1.38)
        angle = rng.uniform(-np.pi, np.pi) + np.arange(400) * rng.uniform(-0.1, 0.1)
        force = rng.uniform(0.01, 0.09) * np.stack([np.cos(angle), np.sin(angle)], 1)
        weather[:, i, :, 1:] = force[:, None]
    np.savez(a.out / "profiles.npz", weather=weather, cmd=cmd)
    for path in a.paths:
        w = load(path)
        actor = (
            omni_restore(w)
            if ("adapter" in w or "intent.weight" in w)
            else restore(w)
            if "parent.head.weight" in w
            else Legacy(decode(w))
        )
        z, y, _, _ = native(
            p,
            actor,
            "arc",
            a.seed,
            n,
            None,
            profiles=cmd,
            weather=weather.reshape(400, n * m, 3),
            course_feedback=True,
        )
        cases = ["slick", "crossing", "dry"]
        rows = [
            dict(rep=i // m, **grade(name, z[:, i], y[:, i], cmd[:, i % m]))
            for i, name in enumerate(cases * n)
        ]
        key = path.parent.name + "-" + path.stem
        (a.out / (key + ".json")).write_text(json.dumps(rows, indent=2) + "\n")
        print(
            key,
            {
                case: [
                    sum(r[k] for r in rows if r["case"] == case) for k in ("pass", "up")
                ]
                for case in cases
            },
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=717657)
    main(p.parse_args())
