"""Find cheap balance failures with matched timing, traction and inputs. No hardware."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from compass import restore
from endurance import ROOT, build, decode, native
from steering import load
from storm_bench import Legacy, grade


def bank(seed, reps):
    rng = np.random.default_rng(seed)
    cmd = []
    weather = []
    cases = []
    n = 320
    for j in range(reps):
        t = int(rng.integers(61, 154))
        angle = rng.uniform(-np.pi, np.pi)
        sign = rng.choice([-1, 1])
        mu = rng.uniform(0.63, 1.02)
        for mode, amount in [("clean", 0)] + [
            (k, l) for k in ["hit", "grip", "reverse"] for l in [1, 2, 3, 4, 5]
        ]:
            x = np.zeros((n, 3), "f")
            x[:, 0] = 0.1
            w = np.zeros((n, 3))
            w[:, 0] = mu
            if mode == "hit":
                w[t : t + 4, 1:] = np.array([np.cos(angle), np.sin(angle)]) * (
                    0.22 * amount
                )
            if mode == "grip":
                w[t : t + 45, 0] = mu + (0.04 - mu) * (amount / 5)
            if mode == "reverse":
                x[t : t + 6 * amount : 2, 0] = 0
                x[t : t + 6 * amount, 2] = (
                    sign * 0.12 * np.where(np.arange(6 * amount) % 4 < 2, 1, -1)
                )
            cmd.append(x)
            weather.append(w)
            cases.append((j, mode, amount, t))
    return np.stack(cmd, 1), np.stack(weather, 1), cases


def evaluate(a):
    torch.set_num_threads(1)
    x, w, cases = bank(a.seed, a.reps)
    p = build()
    n = len(cases)
    p.init(os.fsencode(ROOT / "simulation/Inertial.xml"), n, 8)
    a.out.mkdir(exist_ok=True, parents=True)
    for src in a.paths:
        state = load(src)
        name = src.parent.name + "-" + src.stem
        model = (
            restore(state)
            if "adapter" in state or "intent.weight" in state
            else Legacy(decode(state))
        )
        z, y, _, _ = native(
            p,
            model,
            "arc",
            a.seed,
            1,
            None,
            profiles=x,
            weather=w,
            course_feedback=True,
        )
        rows = []
        first = {k: [] for k in ["hit", "grip", "reverse"]}
        for j, (rep, mode, amount, t) in enumerate(cases):
            base = rep * 16
            assert np.array_equal(z[:t, j], z[:t, base])
            r = grade(mode, z[:, j], y[:, j], x[:, j])
            rows.append(dict(rep=rep, level=amount, tick=t, **r))
        for j in range(a.reps):
            start = j * 16
            row = rows[start : start + 16]
            if not row[0]["up"]:
                continue
            for k in first:
                first[k].append(
                    next(
                        (r["level"] for r in row if r["case"] == k and not r["up"]),
                        None,
                    )
                )
        print(name, "first failure levels; no failure = None", first, flush=True)
        (a.out / (name + ".json")).write_text(
            json.dumps(dict(first=first, rows=rows), indent=2) + "\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--reps", type=int, default=8)
    p.add_argument("--seed", type=int, default=890443)
    p.add_argument("--out", type=Path, required=True)
    evaluate(p.parse_args())
