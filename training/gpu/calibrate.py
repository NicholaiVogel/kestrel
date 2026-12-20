"""Native development sweep to select the two learned columns for a gentler command range."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from arc_bench import grade, suite
from arc_net import restore
from endurance import build, native
from steering import RATE, ROOT, load

TARGET = 0.12
GAINS = [0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.0, 1.1, 1.2, 1.35, 1.5]
N = 3


def sweep(plant, path):
    names, x = suite(TARGET)
    x = x[:, 1:]
    names = names[1:]
    commands = np.concatenate(
        [x * g * np.array([1 / g, 1 / g, RATE / TARGET], dtype="f") for g in GAINS],
        axis=1,
    )
    commands[:, :, 0] = 0.1
    z, y, _, _ = native(
        plant, restore(load(path)), "arc", 40433, N, None, profiles=commands
    )
    records = []
    for rep in range(N):
        for i, g in enumerate(GAINS):
            for j, label in enumerate(names):
                k = (rep * len(GAINS) + i) * len(names) + j
                for t in (300, 600):
                    stats = grade(z[:t, k], y[:t, k], x[:t, j])
                    records.append(
                        dict(
                            model=path.stem,
                            rep=rep,
                            side=j % 2,
                            gain=g,
                            task=label,
                            seconds=t // 50,
                            **stats,
                        )
                    )
    return records


def select(rows, side):
    def score(key):
        a = [r for r in lanes if (r["model"], r["gain"]) == key]

        def val(r):
            return (
                (
                    1.35 * r["passed"]
                    + 0.35 * (r["fall_s"] is None)
                    - min(r["mae_deg"], 60) / 95
                    - 0.002 * min(40, r["self_contact_ticks"])
                )
                * (1.8 if r["seconds"] == 6 else 1)
                * (1.6 if r["task"] in ("left", "right") else 1)
            )

        return sum(map(val, a))

    lanes = [r for r in rows if r["side"] == side]
    keys = sorted({(r["model"], r["gain"]) for r in lanes})
    return max(keys, key=score)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+")
    a = p.parse_args()
    torch.set_num_threads(1)
    folder = ROOT / "runs/cmd04-arc"
    out = ROOT / "runs/cmd04-dev"
    out.mkdir(exist_ok=True)
    plant = build()
    plant.init(
        os.fsencode(ROOT.parent / "simulation/Inertial.xml"), N * 6 * len(GAINS), 10
    )
    rows = []
    for name in a.models:
        path = folder / (name + ".pt")
        file = out / (name + ".json")
        digest = hashlib.sha256(
            path.read_bytes()
            + Path(__file__).read_bytes()
            + Path(__file__).with_name("arc_bench.py").read_bytes()
            + Path(__file__).with_name("endurance.py").read_bytes()
        ).hexdigest()
        if file.exists():
            data = json.loads(file.read_text())
            assert data["source"] == digest
        else:
            data = {"source": digest, "rows": sweep(plant, path)}
            file.write_text(json.dumps(data) + "\n")
        rows.extend(data["rows"])
        print(name, [select(rows, i) for i in (0, 1)], flush=True)
    chosen = [select(rows, i) for i in (0, 1)]
    state = load(folder / (chosen[0][0] + ".pt"))
    for i, (name, gain) in enumerate(chosen):
        other = load(folder / (name + ".pt"))
        assert all(
            torch.equal(state[k], v) for k, v in other.items() if k != "turn.weight"
        )
        sl = slice(i * 3, (i + 1) * 3)
        state["turn.weight"][:, sl] = other["turn.weight"][:, sl] * (
            gain * RATE / TARGET
        )
    (out / "selection.json").write_text(
        json.dumps(
            dict(parents=chosen, target=TARGET, models=a.models, dev_seed=40433),
            indent=2,
        )
        + "\n"
    )
    torch.save(state, out / "pilot.pt")
