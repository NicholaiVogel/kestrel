"""Omni 08. Signed intent conditions the recurrent core and the motor readout."""

import numpy as np
import torch
from course import Actor, Arc, Course, Transition
from storm import schedule
from torch import nn


class Omni(nn.Module):
    def __init__(self, parent):
        super().__init__()
        self.core = parent.straight.core.requires_grad_(True)
        self.delta = parent.straight.delta.requires_grad_(True)
        self.register_buffer("basis", parent.basis.clone())
        self.register_buffer("center", parent.center.clone())
        self.intent = nn.Linear(4, 128, bias=False)
        nn.init.normal_(self.intent.weight, std=0.009)
        self.mix = nn.Linear(21, 20, bias=False)
        self.mix.weight.data.zero_()
        with torch.no_grad():
            # Warm start from 06. Factor movement energy out of its old forward column.
            self.intent.weight[:, 0].copy_(self.core.encoder[0].weight[:, 97])
            self.core.encoder[0].weight[:, 97:].normal_(0, 0.008)
            self.delta[0].weight[:, 193:].zero_()
            self.mix.weight[:, :9].copy_(parent.head.weight)

    def forward(self, x, h):
        v = x[..., 97:100]
        c = torch.cat([v[..., :1], v[..., 1:2] / 0.6, v[..., 2:] / 0.4], -1)
        active = c.abs().amax(dim=-1, keepdim=True)
        energy = (active * 1.55).clamp_max(1)
        e = (4 * x[..., 100:101]).tanh()
        ctx = torch.cat([energy, e, c[..., 1:2], c[..., 2:]], -1)
        obs = torch.cat([x[..., :97], c], -1)
        z = self.core.encoder[0](obs) + self.intent(ctx)
        z = self.core.encoder[3](self.core.encoder[2](self.core.encoder[1](z)))
        z, h = self.core.cell(z, h)
        u = self.core.out(z) + (1 - energy) * self.delta(torch.cat([z, obs], -1))
        p = nn.functional.linear(u - self.center, self.basis).clamp(-2, 2)
        p = torch.cat([torch.ones_like(energy), p], -1)
        # Signed horizontal, turn and tracking features. No velocity multiplier on yaw.
        d = torch.cat(
            [
                energy,
                c[..., 2:],
                e,
                c[..., :1],
                c[..., 1:2],
                c[..., 1:2].abs(),
                c[..., 2:].abs(),
            ],
            -1,
        )
        return u + self.mix((d[..., None] * p[..., None, :]).flatten(-2)), h


def restore(state):
    model = Omni(Course(Arc(Transition(Actor()))))
    model.load_state_dict(state)
    return model.eval()


ATTACKS = ("shove", "crosswind", "ice", "flip", "stop", "gusts", "compound", "blast")


class Enemy:
    def __init__(self):
        self.loss = torch.zeros(8)

    def prob(self):
        return 0.56 * torch.softmax(self.loss * 5, 0) + 0.44 / 8

    def update(self, k, harm):
        ids = k.detach().cpu().long()
        v = harm.detach().cpu().float()
        mask = ids >= 0
        ids = ids[mask]
        v = v[mask]
        n = torch.bincount(ids, minlength=8)
        a = torch.zeros(8).scatter_add_(0, ids, v) / n.clamp_min(1)
        self.loss = torch.where(n > 0, 0.7 * self.loss + 0.3 * a, self.loss)


def scenarios(n, ticks, seed, level, enemy, device):
    rng = np.random.default_rng(seed + 17000)
    base = schedule(n, ticks, seed, level)
    cmd, force, mu = [base[k].numpy() for k in ("cmd", "force", "mu")]
    t = np.arange(ticks)[:, None]
    p = rng.permutation(n)
    ids = np.full(n, -1)
    pool = p[: int(n * (0.2 + 0.26 * level))]
    ids[pool] = rng.choice(
        8,
        len(pool),
        p=enemy.prob().double().numpy() / enemy.prob().double().numpy().sum(),
    )
    # Preserve isolated axes as a curriculum, not just a handful of random frames.
    axis = np.array(
        [
            [0.1, 0, 0],
            [-0.065, 0, 0],
            [0, 0.06, 0],
            [0, -0.06, 0],
            [0, 0, 0.4],
            [0, 0, -0.4],
            [0.1, 0, 0.4],
            [0.1, 0, -0.4],
            [0, 0, 0],
        ],
        "f",
    )
    a = p[int(0.56 * n) :]
    cmd[:, a] = axis[rng.permutation(len(a)) % len(axis)]
    force[:, a] = 0
    mu[:, a] = 0.83
    cmd[:, pool] = axis[rng.integers(0, 8, len(pool))]
    force[:, pool] = 0
    mu[:, pool] = rng.uniform(0.56, 1.24, len(pool))
    at = rng.integers(42, 143, n)
    age = t - at
    dur = rng.integers(2, 7, n)
    amp = rng.uniform(0.2, 1, n) * level
    direction = rng.uniform(-np.pi, np.pi, n) + t * rng.uniform(-0.04, 0.04, n)
    mask = np.isin(ids, [0, 1, 5, 6, 7])
    pulse = (age >= 0) & (age < dur)
    wind = (ids == 1) | (ids == 6)
    gust = (ids == 5) | (ids == 6)
    value = (
        pulse * ((ids == 0) + 3.4 * (ids == 7))
        + 0.22 * wind
        + gust * ((age % 41) < 4) * 0.94
    ) * amp
    force[:, mask] = (
        value[..., None] * np.stack([np.cos(direction), np.sin(direction)], -1)
    )[:, mask]
    ice = (ids == 2) | (ids == 6)
    mu[(age >= 0) & (age < 64) & ice] = 0.04
    chatter = (age >= 0) & (age < 98) & ((age // dur) % 2 == 0)
    cmd[chatter & ((ids == 3) | (ids == 6))] *= -1
    cmd[chatter & (ids == 4)] = 0
    np.clip(cmd[:, :, 0], -0.065, 0.1, out=cmd[:, :, 0])
    base.update(
        attack=torch.tensor(ids),
        cost=torch.tensor(amp, dtype=torch.float32),
        at=torch.tensor(at),
    )
    return {k: v.to(device) for k, v in base.items()}


def reward(v, c, err, slip, impact):
    scale = c.new_tensor([0.073, 0.058, 0.37])
    a = v / scale
    b = c / scale
    loss = ((a - b).square().clamp_max(8)).sum(1)
    proj = (a * b).sum(1) / b.square().sum(1).clamp_min(1)
    return (
        1.15
        + 1.3 * torch.exp(-loss * 0.75)
        + 1.45 * proj.clamp(-1, 1)
        - 0.12 * loss
        + 0.55 * torch.exp(-(err / 0.34).square())
        - 4 * slip.clamp(0, 0.2)
        - 0.004 * impact.clamp(0, 45)
    )
