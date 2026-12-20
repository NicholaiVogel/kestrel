from rig import *
from functools import lru_cache
import ctypes as ct, time, sys, os, csv
import torch
from torch import nn

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
lib = ct.CDLL(str(P / "sim/batch.so"))
ptr = ct.c_void_p
lib.init.argtypes = [ct.c_char_p, ct.c_int, ct.c_int]
lib.reset.argtypes = [ptr] * 5 + [ct.c_int]
lib.tick.argtypes = [ptr] * 4 + [ct.c_int]
for fn in (lib.init, lib.reset, lib.tick):
    fn.restype = None
nom = np.array(
    [1.0, 1, 0.83, 0.0015, 1, 2.5, 1, 0, 0, 16, 999, 0, 500, 20, 1, 0, 0.25, 0, 35, 4]
)
holdout = test + ["02_02", "35_01"]
base = q0[qa]
ids = [5, 7, 12, 18, 20, 25, 30, 31, 34, 35, 37]
anchors = np.array(
    [[0, 0, -0.0849], [0, 0, -0.1659], [0.011, 0, -0.1848]] * 2
    + [
        [0, -0.068, 0.026],
        [0.008, -0.078, -0.043],
        [0, 0.068, 0.026],
        [0.008, 0.078, -0.043],
        [0.017, 0, 0.122],
    ]
)


def points(pos, quat):
    v = quat[..., 1:]
    p = np.cross(v, anchors)
    return pos + anchors + 2 * (quat[..., :1] * p + np.cross(v, p))


@lru_cache(None)
def source(c):
    with np.load(L / (c + ".npz")) as src:
        q = src["q"]
        vel = src["v"]
        f = src["frames"][:, ids]
        mom = src["momentum"]
        gap = src["gap"]
        t = src["t"]
        assert np.allclose(np.diff(t), 0.02)
    kin = np.c_[
        q[:, phys] * 1.65,
        q[:, 4:7] * 6,
        (q[:, 2] - 0.172) * 32,
        vel[:, :3] * 3,
        vel[:, 3:6] * 0.4,
        mom[:, :3] * 280,
        mom[:, 3:] * 3,
        gap * 50,
    ]
    n = len(t)
    future = np.minimum(np.arange(n)[:, None] + [0, 3, 9, 16], n - 1)
    score = np.c_[
        kin[future].reshape(n, -1),
        vel[:, [m.joint(k).dofadr[0] for k in names]] * 0.19,
        ((q[future, 0:3] - q[:, None, :3]) * 12).reshape(n, -1),
    ]
    return dict(
        q=q,
        v=vel,
        score=score,
        mom=mom,
        f=f,
        pt=points(f[:, :, :3], f[:, :, 3:]) - q[:, None, :3],
        gap=gap,
    )


def observation(ref, h, budget):
    # No measured world coordinates, simulator root quaternion, velocities or target phase.
    sensors = np.concatenate(
        [
            (h[:, 13:33] - base) * 2,
            h[:, 33:53] * 0.14,
            (h[:, 53:73] - base) * 2,
            h[:, 73:93] * 2,
            h[:, 94:97] * 8,
            h[:, 97:100] * 0.35,
            (h[:, 100:103] - [0, 0, 9.81]) * 0.07,
            h[:, 109:117] * 0.45,
            budget[:, None] / 16 - 1,
        ],
        1,
    )
    return torch.from_numpy(
        np.clip(np.concatenate([ref, sensors], 1), -5, 5).astype(np.float32)
    )
