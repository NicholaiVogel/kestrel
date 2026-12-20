"""Command 07 experiment: normal locomotion, key chatter and changing traction."""

import numpy as np
import torch
from course import unpack
from torch import nn


def schedule(n, ticks, seed, level=1.0, device="cpu"):
    # Independent random streams for intent, force and floor; no clock or scenario ID in the actor.
    a, b, c = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    t = np.arange(ticks)[:, None]
    i = np.arange(n)
    group = a.permutation(i) % 10
    keys = np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1])).reshape(3, -1).T
    lo = np.choose(group, [90, 80, 50, 35, 20, 2, 1, 40, 90, 70])
    hi = np.choose(group, [180, 150, 130, 90, 70, 9, 6, 140, 160, 150])
    period = a.integers(lo, hi + 1)
    j = (t + a.integers(0, period)[None]) // period
    k = a.integers(0, 27, (ticks + 1, n))
    k[0] = a.permutation(i) % 27
    cmd = keys[k[j, i]].astype("f")
    s = group == 5
    cmd[:, s] = keys[a.integers(0, 27, s.sum())] * np.where(j[:, s, None] % 2, -1, 1)
    cmd[:, group == 0] = [1, 0, 0]
    cmd[:, group == 1] = [0, 0, 0]
    # Curved approach, full release, then a fresh request; teach mid-turn braking.
    stop = a.integers(65, 135, n)
    delay = a.integers(40, 96, n)
    s = group == 7
    cmd[:, s] = np.where(
        (t < stop[s])[..., None],
        np.stack([np.ones(n), np.zeros(n), a.choice([-1, 1], n)], -1)[s],
        np.where((t < stop[s] + delay[s])[..., None], 0, cmd[:, s]),
    )
    s = group == 8
    cmd[:, s] = keys[[4, 10, 12, 14, 16, 22]][a.integers(0, 6, s.sum())]
    cmd *= np.array([0.1, 0.06, 0.4], dtype="f")
    cmd[:, :, 0] = np.maximum(cmd[:, :, 0], -0.065)
    cmd[:, group == 4] *= a.uniform(0.15, 1, (1, (group == 4).sum(), 3))
    floor = b.permutation(i) % 10
    span = b.integers(28, 104, n)
    fj = (t + b.integers(0, span)[None]) // span
    mu = b.uniform(0.12, 1.45, (ticks // 28 + 3, n))[fj, i]
    mu[:, floor < 3] = 0.83
    mu[:, floor == 3] = 0.04
    for k in (4, 5):
        s = floor == k
        mu[:, s] = np.where(fj[:, s] % 2 == k - 4, 0.04, 0.83)
    mu = 0.83 + (mu - 0.83) * level
    mu[:, floor == 3] = 0.04
    # Independent, continuously changing planar force and intermittent impulses in Newtons.
    direction = c.uniform(-np.pi, np.pi, (1, n)) + t * c.uniform(-0.12, 0.12, (1, n))
    strength = c.uniform(0.025, 0.21, n) * level
    force = (
        np.stack([np.sin(direction), np.cos(direction)], -1) * strength[None, :, None]
    )
    width = c.integers(2, 8, n)
    period = c.integers(29, 99, n)
    j = t + c.integers(0, period)[None]
    hits = j % period < width
    phi = c.uniform(-np.pi, np.pi, (ticks // 29 + 3, n))[j // period, i]
    force += (
        hits[:, :, None]
        * np.stack([np.cos(phi), np.sin(phi)], -1)
        * c.uniform(0.25, 1.25, (1, n, 1))
        * level
    )
    force[:, c.permutation(i) % 8 == 0] = 0
    return {
        k: torch.as_tensor(v, dtype=torch.float32, device=device)
        for k, v in dict(cmd=cmd, mu=mu, force=force).items()
    }


def pack(x):
    return torch.cat(
        [
            x[..., :97],
            x[..., 97:98] * 2,
            x[..., 98:99] * 3,
            x[..., 99:100] * 5,
            x[..., 100:101].tanh() * 3,
        ],
        -1,
    )


class Storm(nn.Module):
    def __init__(self, parent):
        super().__init__()
        self.parent = parent.requires_grad_(False)
        self.head = nn.Sequential(
            nn.Linear(217, 128),
            nn.ELU(),
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Linear(64, 20),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def encode(self, x, h):
        # A frozen walking prior for any nonzero direction. No references, root forces or gait phase inputs.
        prior = x.clone()
        prior[..., 97] = (x[..., 97:100].abs().sum(-1) > 0.001).float()
        prior[..., 98] = 0
        prior[..., 99] = x[..., 99].clamp(-0.12, 0.12)
        speed = prior[..., 97:98]
        rate = prior[..., 99:100].clone()
        prior[..., 99] = 0
        net = self.parent.straight
        z, h = net.core.cell(net.core.encoder(prior[..., :100]), h)
        u = net.core.out(z) + (1 - speed) * net.delta(
            torch.cat([z, prior[..., :100]], -1)
        )
        base = u + speed * self.parent.head(
            self.parent.features(u, rate, x[..., 100:101])
        )
        return torch.cat([pack(x), z, base], -1), h

    def mean(self, features):
        return features[..., -20:] + self.head(features)

    def forward(self, x, h):
        features, h = self.encode(x, h)
        return self.mean(features), h


def restore(state):
    model = Storm(
        unpack({k[7:]: v for k, v in state.items() if k.startswith("parent.")})
    )
    model.load_state_dict(state)
    return model.eval()


def score(v, cmd, err, slip, impact):
    d = v - cmd
    track = torch.exp(-(d[:, :2] / 0.09).square().sum(1))
    turn = torch.exp(-(d[:, 2] / 0.43).square())
    progress = (v[:, :2] * cmd[:, :2]).sum(1) / cmd[:, :2].square().sum(1).clamp_min(
        0.0036
    )
    spin = (v[:, 2] * cmd[:, 2] / 0.16).clamp(-1, 1)
    return (
        0.35
        + 1.2 * track
        + 0.65 * turn
        + 0.55 * torch.exp(-(err / 0.31).square())
        + 0.58 * progress.clamp(-1, 1)
        + 0.48 * spin
        - 2.8 * slip.clamp(0, 0.25)
        - 0.005 * impact.clamp(0, 40)
    )
