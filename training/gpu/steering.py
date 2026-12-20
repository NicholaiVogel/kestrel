"""Command 04: a learned two-sided yaw projection, no new gait or state machine."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import torch
from command_net import heading
from torch import nn
from transitions import decode

RATE = 0.24
ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "runs/cmd03-switch/actor-0192.pt"


class Pilot(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.straight = model.requires_grad_(False)
        self.turn = nn.Linear(2, 20, bias=False)
        nn.init.zeros_(self.turn.weight)

    def forward(self, x, h):
        v = x[:, :, 99:100] / RATE
        u, h = self.straight(torch.cat((x[:, :, :99], torch.zeros_like(v)), 2), h)
        return u + self.turn(torch.cat((v, -v), 2).relu()), h


def score_arc(yaw, target, forward, lateral, up):
    error = (yaw - target).abs()
    return up * (
        1.65 * torch.exp(-error / 0.29)
        + 0.60 * (forward / 0.1).clamp(-1, 1.2)
        + 0.35 * torch.exp(-lateral.abs() / 0.075)
    )


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def policy(path):
    data = load(path)
    if "turn.weight" not in data:
        return decode(data)
    model = Pilot(
        decode(
            {
                k.removeprefix("straight."): v
                for k, v in data.items()
                if k.startswith("straight.")
            }
        )
    )
    model.load_state_dict(data)
    return model.eval()


@torch.no_grad()
def train(rounds):
    from command_train import save
    from field import XML, Field

    torch.backends.cudnn.allow_tf32 = False
    gen = 94421
    torch.manual_seed(gen)
    out = ROOT / "runs/cmd04-steer"
    out.mkdir(exist_ok=True, parents=True)
    lock = (out / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
    size = 128
    groups = 6
    n = size * groups * 2
    T = 320
    f = Field(n)
    w = f.w
    model = Pilot(decode(load(PARENT))).cuda().eval()
    tag = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (
            Path(__file__),
            PARENT,
            XML,
            ROOT / "data/reset.npy",
            *[
                ROOT / "gpu" / name
                for name in [
                    "transitions.py",
                    "command_net.py",
                    "field.py",
                    "plant.py",
                    "kernels.py",
                    "setup_gpu.py",
                ]
            ],
        )
    }
    target = out / "resume.pt"
    start = 0
    mean = torch.zeros(2, 20, device="cuda")
    best = mean.clone()
    if target.exists():
        ck = load(target)
        assert ck["tag"] == tag
        start = ck["round"]
        mean.copy_(ck["mean"])
        best.copy_(ck["best"])
        torch.cuda.set_rng_state(ck["rng"])
        assert (model.straight.core.out.weight.isfinite()).all()
    assert start <= rounds
    for iteration in range(start, rounds):
        # Matched disturbances within each group. No actor receives global pose.
        eps = torch.randn(2, size // 2, 20, device="cuda")
        sigma = max(0.002, 0.016 * 0.90**iteration)
        pop = mean[:, None, :] + torch.cat((eps, -eps), 1) * sigma
        pop[:, 0] = mean
        pop[:, 1] = best
        pop[:, 2] = 0.0
        delta = pop[None].expand(groups, -1, -1, -1).reshape(n, 20)
        sign = (
            torch.tensor([1.0, -1.0], device="cuda")
            .repeat_interleave(size)
            .repeat(groups)
        )
        begin = torch.randint(0, 90, (groups,), device="cuda")
        begin[0:2] = 0
        begin[2] = 50
        end = torch.full_like(begin, T)
        end[3] = 195
        end[4] = 245
        begin = begin.repeat_interleave(size * 2)
        end = end.repeat_interleave(size * 2)
        push = torch.randn(groups, 2, device="cuda") * 0.11
        push[:3] = 0
        push = push.repeat_interleave(size * 2, dim=0)
        f.reset(torch.zeros_like(w.i), torch.zeros_like(w.i))
        f.cmd.zero_()
        f.cmd[:, 0] = 0.1
        h = torch.zeros(1, n, 96, device="cuda")
        desired = torch.zeros(n, device="cuda")
        score = desired.clone()
        alive = w.all.clone()
        progress = desired.clone()
        horizon = desired.clone()
        last = desired.clone()
        for k in range(T):
            active = (k >= begin) & (k < end)
            if k == 119:
                f.external[:, 1, :2].copy_(push)
            if k == 122:
                f.external.zero_()
            base, h = model.straight(f.obs()[None], h)
            target_action = base[0] + delta * active[:, None]
            _, ok = f.advance(w.base + f.scale * target_action)
            desired += sign * RATE * 0.02 * active
            alive &= ok
            yaw = heading(w.pos[:, 3:7])
            last = torch.where(alive, yaw, last)
            progress += 0.02 * f.vel[:, 0] * alive
            horizon += alive
            score += (
                alive * score_arc(yaw, desired, f.vel[:, 0], f.vel[:, 1], ok.float())
                - 0.16 * (w.flags[:, 0] > 0).float()
                - 0.5 * f.change.square().mean(1)
            )
        w.check()
        assert w.vel.abs().max() < 1000 and (w.i == T).all() and score.isfinite().all()
        fit = (
            score / T
            + alive
            * (
                0.6
                + 0.65 * torch.exp(-(last - desired).abs() / 0.32)
                + 0.65 * (progress / 0.6).clamp(0, 1)
            )
            - 0.08 * (delta / 0.04).square().mean(1)
        )

        def pool(v):
            return v.view(groups, 2, size).float().mean(0)

        merit = pool(fit)
        ranks = merit.argsort(1, descending=True)[:, :12]
        elite = pop[torch.arange(2, device="cuda")[:, None], ranks]
        best.copy_(elite[:, 0])
        mean.lerp_(elite.mean(1), 0.72)
        stats = dict(
            round=iteration + 1,
            steps=(iteration + 1) * n * T,
            meanfit=merit[:, 0].tolist(),
            bestfit=merit.max(1).values.tolist(),
            mean_yaw=pool(last)[:, 0].tolist(),
            mean_dist=pool(progress)[:, 0].tolist(),
            survival=pool(alive)[:, 0].tolist(),
        )
        for kind, weight in [("actor", mean), ("elite", best)]:
            model.turn.weight.copy_(weight.T)
            save(out / f"{kind}-{iteration + 1:04d}.pt", model.state_dict())
        save(
            target,
            dict(
                tag=tag,
                mean=mean.cpu(),
                best=best.cpu(),
                rng=torch.cuda.get_rng_state(),
                **stats,
            ),
        )
        print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rounds", type=int)
    train(p.parse_args().rounds)
