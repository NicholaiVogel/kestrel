"""One tied-depth command transformer, one recurrent state, one linear projection."""

import sys
from pathlib import Path
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
from tied import Block


class One(nn.Module):
    def __init__(self):
        super().__init__()
        self.limb = nn.Linear(20, 32)
        self.intent = nn.Linear(3, 32)
        self.joints = nn.Linear(80, 32)
        self.body = nn.Linear(17, 32)
        self.tags = nn.Parameter(torch.randn(1, 7, 32) * 0.08)
        self.block = Block()
        self.norm = nn.LayerNorm(32)
        self.gru = nn.GRU(224, 64)
        self.readout = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 21))
        with torch.no_grad():
            self.readout[-1].bias.zero_()
            self.readout[-1].weight[20].zero_()

    def forward(self, x, h):
        # Same Sense token count. Four live proprioceptive groups replace four future reference poses.
        t, b, _ = x.shape
        x = x.reshape(t * b, 100)
        j = x[:, :80]
        extra = torch.stack(
            (self.intent(x[:, 97:]), self.joints(j), self.body(x[:, 80:97])), 1
        )
        z = torch.cat((self.limb(j.reshape(-1, 4, 20)), extra), 1) + self.tags
        for _ in range(3):
            z = self.block(z)
        y, h = self.gru(self.norm(z).reshape(t, b, 224), h)
        # Last scalar is the training baseline. No separate critic or other actor.
        return self.readout(y), h
