"""Vector 09. Shared GRU, independently optimized sensor-conditioned directions."""

import torch
from compass import Compass, gates
from compass import restore as base_restore
from torch import nn


def sensors(x):
    # Sole load, pitch/roll rates, gravity, knee and hip differences. No global pose or clock.
    return torch.stack(
        [
            x[..., 89:93].sum(-1) / 3,
            x[..., 93:97].sum(-1) / 3,
            x[..., 80] * 3,
            x[..., 81] * 3,
            x[..., 83] * 2,
            x[..., 84] * 2,
            x[..., 3] - x[..., 9],
            x[..., 2] - x[..., 8],
        ],
        -1,
    ).clamp(-2, 2)


class Vector(Compass):
    def __init__(self, parent):
        super().__init__(parent)
        self.sense = nn.Parameter(torch.zeros(5, 20, 8))

    def forward(self, x, h):
        y, h = super().forward(x, h)
        g = gates(x[..., 97:100])[..., 1:6]
        w = (g @ self.sense.flatten(1)).unflatten(-1, (20, 8))
        return y + (w * sensors(x).unsqueeze(-2)).sum(-1), h


def extend(parent):
    if isinstance(parent, Vector):
        return parent
    m = Vector(parent.omni)
    m.adapter.data.copy_(parent.adapter)
    return m.eval()


def restore(data):
    if "sense" not in data:
        return base_restore(data)
    m = extend(base_restore({k: v for k, v in data.items() if k != "sense"}))
    m.load_state_dict(data)
    return m.eval()


def credit(alt, both, along, off, drift, angle, pivot, seconds, slip):
    # An indefinitely planted foot cannot score as an alternating gait.
    d = seconds * 0.044
    progress = along / d
    walk = (
        4 * progress.clamp(-1, 1.3)
        - 3 * (off / (0.025 + 0.015 * seconds)).clamp_max(3)
        - 1.8 * (angle / 0.4).clamp_max(2.0)
    )
    spin = 4 - 4 * (drift / 0.105).clamp_max(3) - 3 * (angle / 0.7).clamp_max(2.0)
    return (
        torch.where(pivot.bool(), spin, walk)
        + 1.35 * torch.minimum(alt, seconds * 1.35)
        + 2.1 * torch.minimum(both, seconds * 0.65)
        - 8 * slip
    )
