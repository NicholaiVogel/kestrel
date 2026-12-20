"""Native repeated stop/hold and restart assessment; same instant of user intent for each method."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from endurance import ROOT, build, decode, native
from landing import Handoff
from steering import load


def evaluate(args):
    torch.set_num_threads(1)
    p = build()
    p.init(os.fsencode(ROOT / "simulation/Inertial.xml"), 12 * args.reps, 8)
    args.out.mkdir(exist_ok=True, parents=True)
    policy = json.loads(args.gate.read_text()) if args.gate else None
    rng = np.random.default_rng(args.seed)
    ticks = rng.integers(105, 309, 12).tolist()
    pairs = list(
        zip(rng.integers(100, 274, 12).tolist(), rng.integers(95, 155, 12).tolist())
    )
    pairs = [(a, a + b) for a, b in pairs]
    for path in args.paths:
        for mode in ("stop", "restart"):
            opts = {"stop_ticks": ticks} if mode == "stop" else {"restart_pairs": pairs}
            actor = decode(load(path))
            key = path.parent.name + "-" + path.stem + "-" + mode
            if policy:
                actor = Handoff(actor, policy)
                key += "-gate"
            result = native(
                p,
                actor,
                mode,
                args.seed,
                args.reps,
                args.out / (key + ".npz") if args.save else None,
                course_feedback=True,
                **opts,
            )
            delayed = np.sum(actor.delays, 0) if policy else np.zeros(len(result))
            for r, d in zip(result, delayed):
                r["delay_ms"] = int(d) * 20
            (args.out / (key + ".json")).write_text(json.dumps(result, indent=2) + "\n")
            print(
                key,
                sum(r["pass"] for r in result),
                len(result),
                sum(not r["first_fall"] for r in result),
                float(np.mean(delayed) * 20),
                int(max(delayed) * 20),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--gate", type=Path)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--seed", type=int, default=664391)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--save", action="store_true")
    evaluate(p.parse_args())
