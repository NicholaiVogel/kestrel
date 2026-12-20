"""Optimize command sensitivity by population search; export an ordinary 100-input GRU."""

import fcntl
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import torch
from command_net import Actor


def fold(model, delta):
    # Paired bias/weight updates preserve preactivation at normalized forward input 1.
    result = deepcopy(model)
    with torch.no_grad():
        result.encoder[0].bias.add_(delta)
        result.encoder[0].weight[:, 97].sub_(delta)
    return result


def candidate(model, x, h, delta):
    y = model.encoder[0](x) + delta * (1 - x[:, 97:98])
    z = model.encoder[1:](y)
    a, h = model.cell(z[None], h)
    return model.out(a), h


@torch.no_grad()
def run():
    from command_train import ROOT, save
    from field import Field

    path = ROOT / "runs/cmd02-walk/actor-0144.pt"
    out = ROOT / "runs/cmd02-brake"
    out.mkdir(exist_ok=True)
    lock = (out / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.backends.cudnn.allow_tf32 = False
    n = 1536
    groups = 12
    size = n // groups
    f = Field(n)
    w = f.w
    policy = Actor()
    policy.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    policy.cuda().eval()
    tag = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (
            path,
            Path(__file__),
            ROOT / "gpu/field.py",
            ROOT / "gpu/plant.py",
            ROOT / "gpu/command_net.py",
            ROOT / "gpu/kernels.py",
            ROOT.parent / "simulation/Inertial.xml",
        )
    }
    torch.manual_seed(9301)
    mean = torch.zeros(128, device="cuda")
    start = 0
    target = out / "resume.pt"
    if target.exists():
        state = torch.load(target, map_location="cpu", weights_only=True)
        assert state["tag"] == tag
        torch.cuda.set_rng_state(state["rng"])
        mean.copy_(state["delta"])
        start = state["round"]
    for i in range(start, 12):
        sigma = 0.060 * (0.9**i)
        eps = torch.randn(size // 2, 128, device="cuda")
        eps[0] = 0
        population = mean + torch.cat((eps, -eps), 0) * sigma
        delta = population.repeat(groups, 1)
        # Different stopping instants across a stride, two stationary and two delayed-start probes.
        times = torch.randint(90, 221, (groups,), device="cuda")
        times[:2] = 0
        times[2:4] = 320
        times[4:6] = torch.tensor([150, 200], device="cuda")
        times = times.repeat_interleave(size)
        on = torch.zeros_like(times)
        on[2 * size : 4 * size] = 65
        f.reset(torch.zeros_like(w.i), torch.zeros_like(w.i))
        f.cmd.zero_()
        h = torch.zeros(1, n, 96, device="cuda")
        anchor = torch.zeros(n, 2, device="cuda")
        reward = torch.zeros(n, device="cuda")
        alive = torch.ones(n, device="cuda", dtype=torch.bool)
        for t in range(320):
            f.cmd[:, 0] = 0.1 * ((t >= on) & (t < times))
            mu, h = candidate(policy, f.obs(), h, delta)
            _, ok = f.advance(w.base + mu[0] * f.scale)
            alive &= ok
            anchor = torch.where((times == t)[:, None], w.pos[:, :2], anchor)
            drift = (w.pos[:, :2] - anchor).norm(dim=1)
            stationary = (
                1.0
                + (-drift / 0.08).exp()
                + 0.5 * (-f.vel[:, :2].norm(dim=1) / 0.05).exp()
            )
            walking = 1.0 + (f.vel[:, 0] * 10).clamp(-1, 1.2)
            reward += alive * torch.where(
                f.cmd[:, 0] > 0, walking, stationary
            ) - 0.1 * (w.flags[:, 0] > 0)
        w.check()
        assert (
            torch.isfinite(reward).all()
            and w.vel.abs().max() < 1000
            and (w.i == 320).all()
        )
        fit = (reward / 320 + alive.float()).view(groups, size).mean(0)
        mean.lerp_(population[fit.topk(12).indices].mean(0), 0.85)
        stats = dict(
            round=i + 1,
            transitions=(i + 1) * n * 320,
            mean_score=float(fit[0]),
            peak=float(fit.max()),
            unperturbed_survival=int(alive.view(groups, size)[:, 0].sum()),
        )
        save(out / f"actor-{i + 1:04d}.pt", fold(policy, mean).state_dict())
        save(
            target,
            dict(**stats, tag=tag, delta=mean.cpu(), rng=torch.cuda.get_rng_state()),
        )
        print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    run()
