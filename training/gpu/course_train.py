"""Matched scenarios per generation. Optimize the steering weights in closed-loop physics."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import torch
from arc_net import restore
from course import Course, merit, program, wrap
from steering import ROOT, heading, load


@torch.no_grad()
def train(rounds, source):
    from command_train import save
    from field import XML, Field

    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(508804)
    out = ROOT / "runs/cmd05-course"
    out.mkdir(exist_ok=True, parents=True)
    lock = (out / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
    model = Course(restore(load(source))).eval().cuda()
    m = 128
    g = 9
    n = m * g
    f = Field(n)
    w = f.w
    tag = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            source,
            Path(__file__),
            XML,
            ROOT / "data/reset.npy",
            *[
                ROOT / "gpu" / s
                for s in [
                    "course.py",
                    "arc_net.py",
                    "steering.py",
                    "transitions.py",
                    "command_net.py",
                    "field.py",
                    "plant.py",
                    "kernels.py",
                    "setup_gpu.py",
                ]
            ],
        ]
    }
    target = out / "resume.pt"
    start = steps = 0
    mean = model.head.weight.clone()
    champ = mean.clone()
    if target.exists():
        ck = load(target)
        assert ck["tag"] == tag
        start, steps = ck["round"], ck["steps"]
        mean, champ = ck["mean"].cuda(), ck["elite"].cuda()
        torch.cuda.set_rng_state(ck["rng"])
    spread = mean.new_tensor([0.40, 0.52, 0.52, 0.75, 1, 1, 1, 1.3, 1.3])
    for i in range(start, rounds):
        ticks = 460 if i < 6 else 640 if i < 20 else 800
        sigma = max(0.00075, 0.004 * 0.935**i)
        eps = torch.randn(m // 2, 20, 9, device="cuda") * sigma * spread
        pop = mean + torch.cat((eps, -eps), 0)
        pop[0] = mean
        pop[m // 2] = champ
        weights = pop.repeat(g, 1, 1)
        rates = program(ticks, "cuda").repeat_interleave(m, 1)
        push = torch.randn(g, 2, device="cuda") * 0.13
        push[:3] = 0
        push = push.repeat_interleave(m, dim=0)
        f.reset(torch.zeros_like(w.i), torch.zeros_like(w.i))
        f.cmd.zero_()
        f.cmd[:, 0] = 0.1
        h = torch.zeros(1, n, 96, device="cuda")
        desired = torch.zeros(n, device="cuda")
        total = desired.clone()
        alive = w.all.clone()
        progress = desired.clone()
        last = desired.clone()
        errsum = desired.clone()
        for t in range(ticks):
            if t == 142:
                f.external[:, 1, :2].copy_(push)
            if t == 145:
                f.external.zero_()
            base, h = model.straight(f.obs()[None], h)
            error = wrap(desired - heading(w.imu[:, :4]))
            feat = model.features(base[0], rates[t, :, None], error[:, None])
            delta = (feat[:, None, :] * weights).sum(-1)
            prev = f.change
            _, ok = f.advance(w.base + f.scale * (base[0] + delta))
            desired += rates[t] * 0.02
            alive &= ok
            yaw = heading(w.pos[:, 3:7])
            last = torch.where(alive, yaw, last)
            progress += 0.02 * f.vel[:, 0] * alive
            err = wrap(yaw - desired)
            errsum += err.abs() * alive
            total += merit(err, f.vel[:, 0], f.vel[:, 1], alive) - alive * (
                0.20 * (w.flags[:, 0] > 0)
                + 0.005 * (w.flags[:, 2:].sum(1) - 12).relu()
                + 1.5 * f.change.square().mean(1)
                + 0.6 * (f.change - prev).square().mean(1)
                + 12 * delta.square().mean(1)
            )
        w.check()
        assert (
            w.vel.abs().max() < 1000 and (w.i == ticks).all() and total.isfinite().all()
        )
        fit = total / ticks + alive * (
            0.6
            + 1.1 * torch.exp(-(wrap(last - desired) / 0.34).square())
            + 0.5 * (progress / (0.0019 * ticks)).clamp(0, 1)
        )
        scores = fit.view(g, m)
        rank = 0.8 * scores.mean(0) + 0.2 * scores.min(0).values
        elite = pop[rank.topk(10).indices]
        champ = elite[0].clone()
        mean.lerp_(elite.mean(0), 0.85)
        steps += n * ticks
        stats = dict(
            round=i + 1,
            steps=steps,
            fitness=rank[0].item(),
            best=rank.max().item(),
            survived=int(alive[::m].sum()),
            degrees=(last[::m] * 57.29578).round().tolist(),
            meters=progress[::m].mean().item(),
            total_alive_error=(errsum[::m] / ticks).mean().item(),
        )
        for key, val in [("actor", mean), ("elite", champ)]:
            model.head.weight.copy_(val)
            save(out / f"{key}-{i + 1:04d}.pt", model.state_dict())
        save(
            target,
            dict(
                tag=tag,
                rng=torch.cuda.get_rng_state(),
                mean=mean.cpu(),
                elite=champ.cpu(),
                **stats,
            ),
        )
        print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rounds", type=int)
    p.add_argument("--source", type=Path, default=ROOT / "runs/cmd04-dev/pilot.pt")
    a = p.parse_args()
    train(a.rounds, a.source)
