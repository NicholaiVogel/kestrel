"""Independent native MuJoCo command replay with no motion, phase or teacher."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from course import Course, unpack as decode, wrap
from command_net import observe, heading

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simulation"))
from walk import build


@torch.no_grad()
def run(path, velocity, ticks, save=None):
    torch.set_num_threads(1)
    actor = decode(torch.load(path, map_location="cpu", weights_only=True))
    plant = build()
    plant.init(os.fsencode(ROOT / "simulation/Inertial.xml"), 1, 1)
    q = np.load(ROOT / "training/data/reset.npy")
    import mujoco as mj

    m = mj.MjModel.from_xml_path(str(ROOT / "simulation/Inertial.xml"))
    joint = m.actuator_trnid[:, 0]
    base = q[m.jnt_qposadr[joint]]
    width = np.array(
        [0.32, 0.32, 0.92, 1.15, 0.69, 0.69] * 2 + [0.85, 0.5, 0.84] * 2 + [0.65, 0.46]
    )
    cfg = np.array(
        [
            1.0,
            1.0,
            0.83,
            0.0015,
            1,
            2.5,
            1,
            0,
            0,
            16,
            999,
            0,
            500,
            20,
            0,
            0,
            0.25,
            0,
            35,
            4,
        ]
    )
    v = np.zeros(46)
    lane = np.zeros(1, "i")
    s = np.zeros(117)
    z = np.zeros(98)
    x = np.zeros(369)
    plant.selected(
        lane.ctypes.data,
        cfg.ctypes.data,
        q.ctypes.data,
        v.ctypes.data,
        s.ctypes.data,
        1,
    )
    import ctypes as ct

    plant.tick_continuous.argtypes = [ct.c_void_p] * 4 + [ct.c_int]
    plant.tick_continuous.restype = None
    h = torch.zeros(1, 1, 96)
    history = []
    controls = []
    metrics = []
    request = torch.tensor([velocity], dtype=torch.float32)
    desired = torch.zeros(1)
    for _ in range(ticks):
        j = np.r_[
            (s[13:33] - base) * 2, s[33:53] * 0.14, (s[53:73] - base) * 2, s[73:93] * 2
        ]
        obs = observe(
            *[
                torch.tensor(a[None], dtype=torch.float32)
                for a in [j, s[93:97], s[97:103], s[109:117]]
            ],
            request,
        )
        if isinstance(actor, Course):
            error = wrap(desired - heading(torch.Tensor(s[None, 93:97])))
            obs = torch.cat((obs, error[:, None]), dim=-1)
            desired += request[:, 2] * 0.02
        a, h = actor(obs[None], h)
        cmd = base + width * a[0, 0].numpy().clip(-1, 1)
        assert np.isfinite(cmd).all()
        plant.tick_continuous(
            cmd.ctypes.data, z.ctypes.data, s.ctypes.data, x.ctypes.data, 1
        )
        history.append(x.copy())
        metrics.append(z.copy())
        controls.append(cmd)
        if z[22]:
            break
    if save:
        save.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            save, state=history, metrics=metrics, commands=controls, request=velocity
        )
    return dict(
        model=path.stem,
        request=velocity,
        time=len(history) / 50,
        fallen=bool(z[22]),
        xy_mm=(x[:2] * 1000).round(2).tolist(),
        self_contact_ticks=int((np.array(metrics)[:, 77] > 0).sum()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("actor", type=Path)
    p.add_argument("--ticks", type=int, default=300)
    p.add_argument("--request", type=float, nargs=3, default=[0.1, 0.0, 0.0])
    p.add_argument("--save", type=Path)
    args = p.parse_args()
    print(json.dumps(run(args.actor, args.request, args.ticks, args.save)))
