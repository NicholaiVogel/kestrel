"""Command-conditioned motor readout on the fully trained recurrent controller."""

import torch
from omni import restore as core
from torch import nn

inputs = [
    [1.0, 0, 0],
    [-0.65, 0, 0],
    [0, 0.6, 0],
    [0, -0.6, 0],
    [0, 0, 0.4],
    [0, 0, -0.4],
    [1, 0, 0.4],
    [1, 0, -0.4],
]


def gates(v):
    f, s, r = v.unbind(-1)
    f = f.relu().clamp_max(1)
    b = (-v[..., 0] / 0.65).clamp(0, 1)
    s = (s / 0.6).clamp(-1, 1)
    r = (r / 0.4).clamp(-1, 1)
    out = torch.stack(
        [
            f * (1 - r.abs()),
            b,
            s.relu(),
            (-s).relu(),
            (1 - f) * r.relu(),
            (1 - f) * (-r).relu(),
            f * r.relu(),
            f * (-r).relu(),
        ],
        -1,
    )
    return out / out.sum(-1, keepdim=True).clamp_min(1)


def features(model, y, x):
    p = nn.functional.linear(y - model.center, model.basis).clamp(-2, 2)
    p = torch.cat([torch.ones_like(p[..., :1]), p], -1)
    return torch.cat([p, p * (x[..., 100:101] * 4).tanh()], -1)


class Compass(nn.Module):
    def __init__(self, parent):
        super().__init__()
        self.omni = parent
        self.adapter = nn.Parameter(torch.zeros(8, 20, 6))

    def forward(self, x, h):
        y, h = self.omni(x, h)
        delta = features(self.omni, y, x)
        weights = gates(x[..., 97:100]) @ self.adapter.flatten(1)
        return y + (weights.unflatten(-1, (20, 6)) * delta.unsqueeze(-2)).sum(-1), h


def restore(data):
    if "adapter" not in data:
        return core(data)
    model = Compass(core({k[5:]: v for k, v in data.items() if k.startswith("omni.")}))
    model.load_state_dict(data)
    return model.eval()
