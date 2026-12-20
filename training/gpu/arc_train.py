"""Cross-entropy search over a dynamic, two-sided steering layer."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import torch
from arc_net import Arc
from steering import RATE, ROOT, heading, load, policy


@torch.no_grad()
def search(rounds):
    from command_train import save
    from field import XML, Field

    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(88407)
    out = ROOT / "runs/cmd04-arc"
    out.mkdir(exist_ok=True, parents=True)
    lock = (out / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
    source = ROOT / "runs/cmd04-steer/actor-0016.pt"
    old = policy(source)
    model = Arc(old.straight).cuda().eval()
    g = 6
    m = 128
    n = g * 2 * m
    ticks = 352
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
    start = 0
    if target.exists():
        ck = load(target)
        assert ck["tag"] == tag
        start = ck["round"]
        mean = ck["mean"].cuda()
        champ = ck["elite"].cuda()
        model.center.copy_(ck["center"])
        model.basis.copy_(ck["basis"])
        torch.cuda.set_rng_state(ck["rng"])
    else:
        # Learn a two-dimensional projection from a fresh rollout, not from assessment traces.
        f.cmd[:, 0] = 0.10
        h = torch.zeros(1, n, 96, device="cuda")
        seq = []
        for _ in range(180):
            a, h = model.straight(f.obs()[None], h)
            f.advance(w.base + f.scale * a[0])
            seq.append(a[0, 0].clone())
        w.check()
        seq = torch.stack(seq)
        center = seq.mean(0)
        model.center.copy_(center)
        _, s, v = torch.linalg.svd(seq - center, full_matrices=False)
        model.basis.copy_(v[:2] * ((len(seq) - 1) ** 0.5 / s[:2, None]))
        mean = torch.zeros(2, 20, 3, device="cuda")
        mean[:, :, 0] = old.turn.weight.T
        champ = mean.clone()
    for iteration in range(start, rounds):
        sigma = max(0.0015, 0.009 * 0.905**iteration)
        eps = torch.randn(2, m // 2, 20, 3, device="cuda") * sigma
        eps[:, :, :, 0] *= 0.6
        pop = mean[:, None] + torch.cat((eps, -eps), 1)
        pop[:, 0] = mean
        pop[:, 1] = champ
        weights = pop[None].expand(g, -1, -1, -1, -1).reshape(n, 20, 3)
        sign = torch.tensor([1.0, -1.0], device="cuda").repeat_interleave(m).repeat(g)
        on = torch.randint(5, 93, (g,), device="cuda")
        on[:2] = 0
        on[2] = 75
        off = torch.full_like(on, ticks)
        off[3] = 210
        off[4] = 240
        on = on.repeat_interleave(m * 2)
        off = off.repeat_interleave(m * 2)
        push = torch.randn(g, 2, device="cuda") * 0.09
        push[:4] = 0
        push = push.repeat_interleave(m * 2, dim=0)
        f.reset(torch.zeros_like(w.i), torch.zeros_like(w.i))
        f.cmd.zero_()
        f.cmd[:, 0] = 0.1
        h = torch.zeros(1, n, 96, device="cuda")
        desired = torch.zeros(n, device="cuda")
        total = desired.clone()
        alive = w.all.clone()
        progress = desired.clone()
        last = desired.clone()
        effort = desired.clone()
        for t in range(ticks):
            active = (t >= on) & (t < off)
            if t == 119:
                f.external[:, 1, :2].copy_(push)
            if t == 122:
                f.external.zero_()
            base, h = model.straight(f.obs()[None], h)
            delta = (model.features(base[0])[:, None, :] * weights).sum(-1) * active[
                :, None
            ]
            _, ok = f.advance(w.base + f.scale * (base[0] + delta))
            desired += sign * RATE * 0.02 * active
            alive &= ok
            yaw = heading(w.pos[:, 3:7])
            last = torch.where(alive, yaw, last)
            progress += 0.02 * f.vel[:, 0] * alive
            err = (yaw - desired).abs()
            effort += delta.square().mean(1)
            total += (
                alive
                * (
                    2.0 * (1.0 - err.clamp_max(1.6) / 1.6)
                    + 0.6 * torch.exp(-err / 0.20)
                    + 0.55 * (f.vel[:, 0] / 0.1).clamp(-1, 1.1)
                    + 0.15 * torch.exp(-f.vel[:, 1].abs() / 0.08)
                )
                - 0.1 * (w.flags[:, 0] > 0)
                - 0.3 * f.change.square().mean(1)
            )
        w.check()
        assert (
            w.vel.abs().max() < 1000 and (w.i == ticks).all() and total.isfinite().all()
        )
        fit = (total - 25 * effort) / ticks + alive * (
            0.55
            + 1.1 * (1.0 - (last - desired).abs().clamp_max(1.6) / 1.6)
            + 0.45 * (progress / 0.66).clamp(0, 1)
        )

        def pool(v):
            return v.view(g, 2, m).float().mean(0)

        merit = pool(fit)
        indices = merit.topk(9, dim=1).indices
        elite = pop[torch.arange(2, device="cuda")[:, None], indices]
        champ = elite[:, 0].clone()
        mean.lerp_(elite.mean(1), 0.8)
        stats = dict(
            round=iteration + 1,
            steps=(iteration + 1) * ticks * n,
            fitness=merit[:, 0].tolist(),
            survived=pool(alive)[:, 0].tolist(),
            mean_yaw=pool(last)[:, 0].tolist(),
            progress=pool(progress)[:, 0].tolist(),
        )
        for kind, weight in [("actor", mean), ("elite", champ)]:
            model.turn.weight.copy_(weight.permute(1, 0, 2).reshape(20, 6))
            save(out / f"{kind}-{iteration + 1:04d}.pt", model.state_dict())
        save(
            target,
            dict(
                tag=tag,
                rng=torch.cuda.get_rng_state(),
                center=model.center.cpu(),
                basis=model.basis.cpu(),
                mean=mean.cpu(),
                elite=champ.cpu(),
                **stats,
            ),
        )
        print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rounds", type=int)
    search(p.parse_args().rounds)
