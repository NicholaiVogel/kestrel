"""Learn when to hand off to idle from simulated stop and restart outcomes."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from endurance import ROOT, build, decode, native
from steering import load
from torch import nn


class Observe(nn.Module):
    def __init__(self, actor, when):
        super().__init__()
        self.actor = actor
        self.when = torch.tensor(when)
        self.features = torch.zeros(len(when), 97)
        self.i = 0

    def forward(self, x, h):
        mask = self.when == self.i
        self.features[mask] = x[0, mask, :97]
        self.i += 1
        return self.actor(x, h)


def collect(source, out, seed):
    rng = np.random.default_rng(seed)
    state = load(source)
    if "adapter" in state:
        from compass import restore

        actor = restore(state)
    elif "parent.head.weight" in state:
        from storm import restore

        actor = restore(state)
    else:
        actor = decode(state)
    torch.set_num_threads(1)
    p = build()
    n = 48
    p.init(os.fsencode(ROOT / "simulation/Inertial.xml"), n, 8)
    allx = []
    ally = []
    for batch in range(8):
        t = np.arange(505)[:, None]
        stop = rng.integers(76, 253, size=n)
        go = stop + rng.integers(90, 144, size=n)
        sign = rng.choice([-1, 0, 0, 1], size=n)
        request = np.zeros((len(t), n, 3), np.float32)
        request[:, :, 0] = ((t < stop) | (t >= go)) * 0.1
        request[:, :, 2] = 0.12 * sign * (t < stop)
        model = Observe(actor, stop)
        z, y, _, _ = native(
            p, model, "arc", seed, 1, None, profiles=request, course_feedback=True
        )
        xy = z[:, :, 1:3]
        idx = np.arange(n)
        anchor = xy[stop - 1, idx]
        settled = xy[stop + 50, idx]
        drift = np.linalg.norm(xy - settled, axis=2)
        hold = (
            ((drift * ((t >= stop + 50) & (t < go))).max(0) < 0.04)
            & (np.linalg.norm(settled - anchor, axis=1) < 0.085)
            & ~((t < go) & (z[:, :, 22] > 0)).any(0)
        )
        resume = (
            hold
            & ~z[:, :, 22].any(0)
            & (np.linalg.norm(xy[-1] - xy[go, idx], axis=1) > 0.001 * (len(t) - go))
        )
        allx.append(model.features.numpy())
        ally.append(0.4 * hold + 0.6 * resume)
        print(batch, int(hold.sum()), int(resume.sum()), flush=True)
        np.savez(out, x=np.concatenate(allx), y=np.concatenate(ally))


def fit(x, y):
    torch.manual_seed(61547)
    torch.set_num_threads(1)
    # Standardize once and fold into the first affine layer before exporting.
    mu = x.mean(0)
    scale = x.std(0).clamp_min(0.07)
    z = (x - mu) / scale
    net = nn.Sequential(nn.Linear(97, 24), nn.Tanh(), nn.Linear(24, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.012, weight_decay=0.04)
    for _ in range(125):
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(net(z).flatten(), y)
        loss.backward()
        opt.step()
    with torch.no_grad():
        w = net[0].weight / scale
        b = net[0].bias - w @ mu
        return dict(
            w=w.tolist(),
            b=b.tolist(),
            v=net[2].weight[0].tolist(),
            c=net[2].bias.item(),
            limit=16,
            threshold=0.80,
        )


def confidence(x, policy):
    a = nn.functional.linear(
        x[:, :97], x.new_tensor(policy["w"]), x.new_tensor(policy["b"])
    )
    return torch.sigmoid(a.tanh() @ x.new_tensor(policy["v"]) + policy["c"])


def decision(speed, age, p, threshold, limit):
    pending = (speed == 0) & (age >= 0) & (age < limit) & (p < threshold)
    return torch.where(pending, 1.0, speed), torch.where(
        speed > 0, 0, torch.where(pending, age + 1, -1)
    )


class Handoff(nn.Module):
    def __init__(self, actor, policy):
        super().__init__()
        self.actor = actor
        self.policy = policy
        self.age = None
        self.delays = []

    def forward(self, x, h):
        assert x.shape[0] == 1
        if self.age is None:
            self.age = torch.full((x.shape[1],), -1, dtype=torch.long)
        speed = x[0, :, 97]
        # Do not turn strafe, reverse, or a stationary yaw request into forward travel.
        pure_idle = (x[0, :, 97:100] == 0).all(-1)
        self.age = torch.where(pure_idle | (speed > 0), self.age, -1)
        p = self.policy
        if ((speed == 0) & (self.age >= 0)).any():
            prob = confidence(x[0], p)
        else:
            prob = torch.ones_like(speed)
        v, self.age = decision(speed, self.age, prob, p["threshold"], p["limit"])
        self.age = torch.where(speed < 0, -1, self.age)
        self.delays.append((v != speed).numpy())
        obs = x.clone()
        obs[0, :, 97] = v
        return self.actor(obs, h)


def learn(data, out):
    z = np.load(data)
    x = torch.Tensor(z["x"])
    y = torch.Tensor(z["y"])
    assert x.shape == (384, 97)
    model = fit(x, y)
    out.write_text(json.dumps(model, separators=(",", ":")) + "\n")
    print("training rows", len(x), "mean label", y.mean().item())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--fit", action="store_true")
    a = p.parse_args()
    if a.fit:
        learn(a.source, a.out)
    else:
        collect(a.source, a.out, 604411)
