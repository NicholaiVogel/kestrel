"""Pick direction weights on development trajectories, never on the report seeds."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from compass import inputs, restore
from steering import load

CASES = ["cruise", "back", "strafeL", "strafeR", "pivotL", "pivotR", "arcL", "arcR"]


def quality(r):
    if not r["up"]:
        return -10.0 + r["fall"] / 10
    name = r["case"]
    idx = CASES.index(name)
    f, l, y = r["forward"], r["lateral"], r["yaw"]
    v = np.array(inputs[idx]) * [0.8, 0.8, 8]
    seq = r["footfalls"]
    alts = sum(i != j for i, j in zip(seq, seq[1:]))
    err = np.hypot(f - v[0], l - v[1])
    angular = abs(y - v[2])
    return (
        5 * int(r["pass"])
        + min(1, alts / 4)
        - 5 * err
        - 0.65 * angular
        - 0.65 * r["mae"]
        - 10 * r["slip"]
    )


def choose(args):
    p = args.paths
    weights = [load(f) for f in p]
    data = [
        json.loads((args.bench / (f.parent.name + "-" + f.stem + ".json")).read_text())
        for f in p
    ]
    for w in weights:
        assert all(torch.equal(w[k], weights[0][k]) for k in w if k != "adapter")
    out = {k: v.clone() for k, v in weights[0].items()}
    report = {}
    for i, name in enumerate(CASES):
        scores = []
        for rows in data:
            v = [quality(r) for r in rows if r["case"] == name]
            assert len(v) == 2
            scores.append(float(0.6 * np.mean(v) + 0.4 * min(v)))
        j = int(np.argmax(scores))
        out["adapter"][i].copy_(weights[j]["adapter"][i])
        report[name] = dict(
            source=str(p[j]),
            score=scores[j],
            sha256=hashlib.sha256(p[j].read_bytes()).hexdigest(),
        )
    restore(out)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    torch.save(out, args.out)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: v["source"] for k, v in report.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    choose(p.parse_args())
