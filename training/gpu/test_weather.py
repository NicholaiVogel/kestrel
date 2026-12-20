"""Compare native constant weather against the original continuous tick path."""

import os

import numpy as np
import torch
from endurance import ROOT, build, decode, native
from steering import load

torch.set_num_threads(1)
p = build()
p.init(os.fsencode(ROOT / "simulation/Inertial.xml"), 3, 3)
actor = decode(load(ROOT / "training/runs/cmd06-range/actor-0006.pt"))
x = np.zeros((140, 3, 3), "f")
x[:, :, 0] = 0.1


def run(weather):
    return native(
        p, actor, "arc", 77, 1, None, profiles=x, course_feedback=True, weather=weather
    )


a = run(None)
u = np.zeros_like(x, dtype="d")
u[:, :, 0] = 0.83
b = run(u)
assert all(np.array_equal(i, j) for i, j in zip(a, b))
u[65:, 1, 0] = 0.04
u[65:, 2, 1] = 0.2
c = run(u)
assert np.array_equal(b[0][:65], c[0][:65]) and np.array_equal(b[0][:, 0], c[0][:, 0])
assert all(np.max(abs(b[0][65:, i, 1:4] - c[0][65:, i, 1:4])) > 0.0001 for i in [1, 2])
print(
    "nominal state/metrics/actions exact; friction-only and push-only change motion after tick 65"
)
