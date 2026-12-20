"""Command 05: sensor feedback for sustained course changes, without a motion clock."""

import torch
from arc_net import Arc, restore
from command_net import Actor
from torch import nn
from transitions import Transition

RATE = 0.12


def wrap(x):
    return torch.atan2(x.sin(), x.cos())


class Course(nn.Module):
    def __init__(self, parent):
        super().__init__()
        self.straight = parent.straight.requires_grad_(False)
        self.register_buffer("basis", parent.basis.clone())
        self.register_buffer("center", parent.center.clone())
        self.head = nn.Linear(9, 20, bias=False)
        # Initialize signed rate channel from the antisymmetric component of 04.
        left, right = parent.turn.weight.detach().chunk(2, dim=1)
        self.head.weight.data.zero_()
        self.head.weight.data[:, 3:6] = (left - right) * 0.25

    def features(self, u, rate, error):
        pc = nn.functional.linear(u - self.center, self.basis).clamp(-2, 2)
        z = torch.cat((torch.ones_like(pc[..., :1]), pc), -1)
        return torch.cat((z, z * (rate / RATE), z * torch.tanh(error * 4)), -1)

    def forward(self, x, h):
        rate = x[..., 99:100]
        u, h = self.straight(torch.cat((x[..., :99], torch.zeros_like(rate)), -1), h)
        return u + x[..., 97:98] * self.head(self.features(u, rate, x[..., 100:101])), h


def unpack(data):
    if "head.weight" not in data:
        return restore(data)
    model = Course(Arc(Transition(Actor())))
    model.load_state_dict(data)
    return model.eval()


def program(ticks, device):
    t = torch.arange(ticks, device=device)[:, None]
    a = torch.randint(40, 165, (3,), device=device)
    b = torch.randint(205, 355, (2,), device=device)
    turn = torch.ones_like(t, dtype=torch.float32)
    both = turn * turn.new_tensor([1, -1])
    late = both * (t >= a[0])
    pulse = both * (t >= a[1]) * (t < b[0])
    switch = both * torch.where(t < b[1], 1, -1)
    return RATE * torch.cat((turn * 0, both, late, pulse, switch), 1)


def merit(error, forward, lateral, alive):
    return alive * (
        0.6
        + 2.4 * torch.exp(-(error / 0.24).square())
        + 1.0 * torch.exp(-error.abs() / 0.58)
        + 0.85 * (forward / 0.10).clamp(-1, 1.1)
        + 0.15 * torch.exp(-lateral.abs() / 0.09)
    )
