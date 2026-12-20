"""Select a small representative set of training walks by request features; keep every other take."""

import argparse
import json
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parents[1]


def describe(seq):
    # Current pose, joint speeds and short-horizon change from the Sense request.
    x = np.c_[seq[:, :38], seq[:, 152:172], seq[:, 114:134] - seq[:, :20]]
    return np.r_[
        x.mean(0), x.std(0), np.quantile(np.abs(np.diff(x, axis=0)), 0.9, axis=0)
    ]


def choose(x, k):
    if not 0 < k <= len(x):
        raise ValueError("invalid core size")
    x = ((x - x.mean(0)) / np.maximum(x.std(0), 0.02)).clip(-3, 3)
    dist = np.sqrt(
        np.maximum(
            0, np.square(x).sum(1)[:, None] + np.square(x).sum(1)[None, :] - 2 * x @ x.T
        )
        / x.shape[1]
    )
    np.fill_diagonal(dist, 0)
    # Greedily minimize total distance to nearest representative.
    best = np.full(len(x), np.inf)
    ids = []
    for _ in range(k):
        loss = np.minimum(best[:, None], dist).sum(0)
        loss[ids] = np.inf
        i = int(loss.argmin())
        ids.append(i)
        best = np.minimum(best, dist[:, i])
    rng = np.random.default_rng(44109)
    random = np.array(
        [
            dist[:, rng.choice(len(x), k, replace=False)].min(1).mean()
            for _ in range(256)
        ]
    )
    return (
        ids,
        dist[:, ids].argmin(1),
        dict(
            mean_distance=float(best.mean()),
            random_median=float(np.median(random)),
            p95=float(np.percentile(best, 95)),
        ),
    )


def build(k):
    data = json.loads((P / "qa/manifest.json").read_text())["records"]
    train = [r for r in data if r["partition"] == "train"]
    walk = [r for r in train if r["kind"] == "walk"]
    with np.load(P / "data/bank.npz") as z:
        f = z["f"]
    mat = np.stack([describe(f[r["offset"] : r["offset"] + r["frames"]]) for r in walk])
    assert np.isfinite(mat).all()
    ids, nearest, stats = choose(mat, k)
    core = [walk[i]["name"] for i in ids]
    keep = [r["name"] for r in train if r["kind"] != "walk" or r["name"] in core]
    assert len(set(keep)) == len(train) - len(walk) + k
    return dict(
        train=len(train),
        walks=len(walk),
        core=core,
        stats=stats,
        representative={r["name"]: core[j] for r, j in zip(walk, nearest)},
        proposed_training=keep,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--size", type=int, default=16)
    cli.add_argument("--out", type=Path, default=P / "runs/core.json")
    args = cli.parse_args()
    v = build(args.size)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(v, indent=2) + "\n")
    print(v["core"], v["stats"], len(v["proposed_training"]))
