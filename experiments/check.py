"""Verify reported foot swings against 1 kHz sole telemetry, not the 50 Hz landing counter."""

import csv
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
with (root / "swings.csv").open() as f:
    rows = list(csv.DictReader(f))
for path in sorted((root / "footfalls").glob("*.npz")):
    samples = np.load(path, allow_pickle=False)["samples"]
    assert samples.shape == (4020, 2, 3) and np.isfinite(samples).all()
    events = []
    for side, name in enumerate("RL"):
        gap, x, load = samples[:, side].T
        edges = np.flatnonzero(np.diff(np.r_[0, load < 0.01, 0].astype(int)))
        for start, end in edges.reshape(-1, 2):
            if (
                start
                and end < len(load)
                and end - start >= 100
                and x[end] - x[start - 1] > 0.005
            ):
                events.append((int(end), name))
    events.sort()
    recorded = [
        (int(r["touch_ms"]), r["foot"])
        for r in rows
        if r["step"] == path.stem and int(r["unloaded_ge_100ms_forward_gt_5mm"])
    ]
    assert events == recorded and "".join(s for _, s in events) == "RLRLRL"
    print(path.stem, events)
with (root / "clearance.csv").open() as f:
    checks = list(csv.DictReader(f))
assert len(checks) == 202 and all(int(v["pairs"]) == 0 for v in checks)
print("No flagged CAD overlaps in the 202 sampled poses of the featured walk.")
