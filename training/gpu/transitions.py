"""Sensor-conditioned command interactions. No reference data, clock or inference state machine."""

from copy import deepcopy

import numpy as np
import torch
from command_net import Actor
from torch import nn


class Transition(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.core = deepcopy(actor).requires_grad_(False)
        self.delta = nn.Sequential(
            nn.Linear(196, 96), nn.ELU(), nn.Linear(96, 64), nn.ELU(), nn.Linear(64, 20)
        )
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, x, h):
        z, m = self.core.cell(self.core.encoder(x), h)
        # Parameterize the difference from the proven cruise mapping. This term is
        # identically zero at 0.10 m/s. Only the network selects joint targets.
        y = self.core.out(z) + (1.0 - x[:, :, 97:98]) * self.delta(
            torch.cat((z, x), -1)
        )
        return y, m


def decode(weights):
    model = Transition(Actor()) if "core.out.weight" in weights else Actor()
    model.load_state_dict(weights)
    return model.eval()


def timeline(on, off, again, end):
    t = torch.arange(end + 1, device=on.device)[:, None]
    return 0.1 * (((t >= on) & (t < off)) | (t >= again)).float()


def tilted(model, rest, angles):
    import mujoco as mj

    d = mj.MjData(model)
    poses = []
    ids = np.flatnonzero((model.geom_bodyid > 0) & ((model.geom_conaffinity & 1) != 0))
    assert np.all(model.geom_type[ids] == mj.mjtGeom.mjGEOM_BOX)
    for degrees in angles:
        half = np.radians(degrees) / 2
        for axis, sign in [(2, 1), (2, -1), (1, 1), (1, -1)]:
            q = rest.copy()
            q[3:7] = 0
            q[3] = np.cos(half)
            q[3 + axis] = sign * np.sin(half)
            d.qpos[:] = q
            mj.mj_forward(model, d)
            bottom = (
                d.geom_xpos[ids, 2]
                - (np.abs(d.geom_xmat[ids, 6:]) * model.geom_size[ids]).sum(1)
            ).min()
            q[2] += 0.0004 - bottom
            poses.append(q)
    return np.stack(poses)
