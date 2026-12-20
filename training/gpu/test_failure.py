import os
import sys
from pathlib import Path

import numpy as np
import torch
from endurance import ROOT, build, native
from steering import load
from vector import restore

torch.set_num_threads(1)
p = build()
n = 3
p.init(os.fsencode(ROOT / "simulation/Inertial.xml"), n, 3)
x = np.zeros((120, n, 3), np.float32)
x[:, :, 0] = 0.10
actor = restore(
    load(
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else ROOT / "training/runs/cmd08-final/drive.pt"
    )
)


def run(availability):
    return native(
        p,
        actor,
        "arc",
        107,
        1,
        None,
        profiles=x,
        course_feedback=True,
        availability=availability,
    )


mask = np.ones((120, n, 20))
control = run(None)
intact = run(mask)
assert all(np.array_equal(a, b) for a, b in zip(control, intact))
mask[48:55, 1, 1] = 0
mask[48:55, 2, [2, 3]] = 0
z, _, pose, u = run(mask)
assert np.array_equal(control[0][:48], z[:48]) and np.array_equal(
    z[:, 0], control[0][:, 0]
)
assert np.array_equal(u[48], control[3][48])
assert not np.array_equal(pose[54, 1], pose[54, 0])
for lane, k in [(1, 1), (2, 2), (2, 3)]:
    load = z[:, lane, 26 + k]
    assert np.all(load[48:55] == load[47]) and load[60] > load[54]
    assert z[54, lane, 46 + k] < z[47, lane, 46 + k]
assert np.isfinite(z).all()
assert z[54, 1, 28] > z[47, 1, 28]
print(
    "PASS identical control, pre-cut actions, zero drive work, cooling, live adjacent channels and restoration"
)
