"""Use the command actor's own learned movement features to condition steering."""

import torch
from steering import RATE, Pilot
from torch import nn
from transitions import decode


class Arc(Pilot):
    def __init__(self, model):
        super().__init__(model)
        self.register_buffer("basis", torch.zeros(2, 20))
        self.register_buffer("center", torch.zeros(20))
        self.turn = nn.Linear(6, 20, bias=False)
        nn.init.zeros_(self.turn.weight)

    def features(self, u):
        # No time index. Project current neural outputs into two principal components.
        y = nn.functional.linear(u - self.center, self.basis).clamp(-2, 2)
        return torch.cat((torch.ones_like(y[..., :1]), y), -1)

    def forward(self, x, h):
        v = x[:, :, 99:100] / RATE
        u, h = self.straight(torch.cat((x[:, :, :99], torch.zeros_like(v)), 2), h)
        z = self.features(u)
        return u + self.turn(torch.cat((v.relu() * z, (-v).relu() * z), -1)), h


def restore(data):
    if "turn.weight" not in data:
        return decode(data)
    straight = decode(
        {
            k.removeprefix("straight."): v
            for k, v in data.items()
            if k.startswith("straight.")
        }
    )
    model = (Arc if "basis" in data else Pilot)(straight)
    model.load_state_dict(data)
    return model.eval()
