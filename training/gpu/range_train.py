"""Command 06. Matched cold and warm rollouts; fold both searches into a Course actor."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import torch
from course import merit, unpack, wrap
from steering import ROOT, heading, load

# Per-joint scale for sampling initial heat, estimated from the 12 s parent run.
WARM = [
    0.003,
    0.072,
    0.046,
    0.043,
    0.040,
    0.032,
    0.006,
    0.078,
    0.051,
    0.044,
    0.043,
    0.029,
    0.0015,
    0.0003,
    0.0002,
    0.0026,
    0.0003,
    0.0003,
    0.0,
    0.0,
]


def seed_vector(model):
    return torch.cat(
        (model.head.weight.detach().flatten(), model.center.new_full((20,), 0.085))
    )


def normalized(v):
    # Reparameterization of the two affine layers, not a change to Plant temperature.
    gain = v[..., 180:]
    return gain, (1 - gain) * gain.new_tensor(WARM) * 0.92


def projection(model):
    # Fixed orthonormal directions in the transition network's last feature layer.
    return (
        torch.linalg.qr(model.straight.delta[4].weight.detach().cpu()[:12].T)[0]
        .T.contiguous()
        .to(model.center.device)
    )


@torch.no_grad()
def adapt(model, v, stage):
    s = {k: t.detach().clone() for k, t in model.state_dict().items()}
    if stage == "range":
        gain, bias = normalized(v)
        for key, start in [("straight.core.encoder.0", 60), ("straight.delta.0", 156)]:
            w = s[key + ".weight"][:, start : start + 20]
            s[key + ".bias"] += w @ bias
            w.mul_(gain)
        s["head.weight"].copy_(v[:180].view(20, 9))
    else:
        u = v.view(20, 13)
        s["straight.delta.4.weight"] += u[:, 1:] @ projection(model)
        s["straight.delta.4.bias"] += u[:, 0]
    return {k: t.cpu() for k, t in s.items()}


def step(model, x, h, rate, error, v, stage, basis=None, affine=None):
    net = model.straight
    if stage == "range":
        a, b = normalized(v) if affine is None else affine
        x = x.clone()
        x[:, 60:80] = x[:, 60:80] * a + b
        u, h = net(x[None], h)
        u = u[0]
        turn = (
            model.features(u, rate, error)[:, None] * v[:, :180].reshape(-1, 20, 9)
        ).sum(2)
    else:
        z, h = net.core.cell(net.core.encoder(x[None]), h)
        latent = net.delta[:4](torch.cat((z[0], x), 1))
        coords = latent @ (projection(model) if basis is None else basis).T
        mat = v.view(-1, 20, 13)
        extra = mat[:, :, 0] + (mat[:, :, 1:] * coords[:, None]).sum(-1)
        u = net.core.out(z[0]) + (1 - x[:, 97:98]) * (net.delta[4](latent) + extra)
        turn = model.head(model.features(u, rate, error))
    return u + x[:, 97:98] * turn, h


def scenario(ticks, stage, device):
    t = torch.arange(ticks, device=device)[:, None]
    k = torch.arange(12, device=device)
    hot = torch.rand(12, device=device) * 2.6
    hot[:3] = 0
    direction = (k + 1) % 3 - 1
    on = (t >= 0).expand(-1, 12).clone()
    rates = (
        0.12
        * direction
        * torch.where(
            (k >= 6) & (t >= torch.randint(90, ticks - 80, (12,), device=device)),
            -1.0,
            1.0,
        )
    )
    if stage == "brake":
        end = torch.randint(95, 258, (12,), device=device)
        end[0] = 150
        wait = torch.randint(85, 155, (12,), device=device)
        on = (t < end) | ((k < 6) & (t >= end + wait))
        on[:, -1] = False
        rates[:, ::2] = 0
    return on, rates * on, hot


@torch.no_grad()
def train(stage, rounds, source, name):
    from command_train import save
    from field import XML, Field

    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(606113)
    out = ROOT / "runs" / name
    out.mkdir(exist_ok=True, parents=True)
    lock = (out / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
    model = unpack(load(source)).eval().cuda()
    m = 96
    n = m * 12
    f = Field(n)
    w = f.w
    basis = projection(model)
    tag = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            source,
            XML,
            ROOT / "data/reset.npy",
            Path(__file__),
            *[
                ROOT / "gpu" / fn
                for fn in (
                    "kernels.py",
                    "plant.py",
                    "command_net.py",
                    "field.py",
                    "course.py",
                    "transitions.py",
                    "setup_gpu.py",
                )
            ],
        ]
    }
    tag["stage"] = stage
    start = steps = live = 0
    mean = seed_vector(model) if stage == "range" else torch.zeros(260, device="cuda")
    champ = mean.clone()
    target = out / "resume.pt"
    if target.exists():
        ck = load(target)
        assert ck["tag"] == tag
        start, steps, live = ck["round"], ck["steps"], ck["active"]
        mean, champ = ck["mean"].cuda(), ck["elite"].cuda()
        torch.cuda.set_rng_state(ck["rng"])
    if stage == "range":
        spread = mean.new_tensor(
            [0.45, 0.55, 0.55, 0.75, 1, 1, 1, 1.25, 1.25] * 20 + [12] * 20
        )
    else:
        spread = mean.new_tensor([1] + [0.42] * 12).repeat(20)
    for i in range(start, rounds):
        ticks = (
            (510 if i < 10 else 825 if i < 20 else 1210) if stage == "range" else 490
        )
        sigma = (
            max(0.00065, 0.0034 * 0.92**i)
            if stage == "range"
            else max(0.002, 0.012 * 0.95**i)
        )
        noise = torch.randn(m // 2, len(mean), device="cuda") * sigma * spread
        pop = mean + torch.cat([noise, -noise])
        pop[0] = mean
        pop[m // 2] = champ
        if stage == "range":
            pop[:, 180:].clamp_(0.01, 0.5)
        v = pop.repeat(12, 1)
        affine = normalized(v) if stage == "range" else None
        on, rates, hot = scenario(ticks, stage, "cuda")
        on = on.repeat_interleave(m, 1)
        rates = rates.repeat_interleave(m, 1)
        push = torch.randn(12, 2, device="cuda") * 0.12
        push[:3] = 0
        push = push.repeat_interleave(m, 0)
        f.reset(torch.zeros_like(w.i), torch.zeros_like(w.i))
        f.cmd.zero_()
        w.temp.copy_(hot.repeat_interleave(m)[:, None] * mean.new_tensor(WARM))
        h = torch.zeros(1, n, 96, device="cuda")
        desired = torch.zeros(n, device="cuda")
        alive = w.all.clone()
        total = desired.clone()
        progress = desired.clone()
        duration = desired.clone()
        anchor = w.pos[:, :2].clone()
        maxv = desired.clone()
        for t in range(ticks):
            if t == 138:
                f.external[:, 1, :2].copy_(push)
            if t == 141:
                f.external.zero_()
            go = on[t]
            f.cmd[:, 0] = go * 0.1
            if t:
                anchor = torch.where((on[t - 1] & ~go)[:, None], w.pos[:, :2], anchor)
            error = wrap(desired - heading(w.imu[:, :4]))
            prev = f.change
            y, h = step(
                model,
                f.obs(),
                h,
                rates[t, :, None],
                error[:, None],
                v,
                stage,
                basis,
                affine,
            )
            _, ok = f.advance(w.base + f.scale * y.clamp(-1, 1))
            desired += rates[t] * 0.02
            duration += alive
            alive &= ok
            maxv = torch.maximum(maxv, w.vel.abs().amax(1))
            err = wrap(heading(w.pos[:, 3:7]) - desired)
            progress += 0.02 * f.vel[:, 0] * go * alive
            walk = merit(err, f.vel[:, 0], f.vel[:, 1], alive)
            hold = alive * (
                2
                + 2 * torch.exp(-f.vel[:, :2].norm(dim=1) / 0.06)
                + 1.3 * torch.exp(-(w.pos[:, :2] - anchor).norm(dim=1) / 0.055)
                + 0.6 * torch.exp(-err.abs() / 0.32)
            )
            total += torch.where(go, walk, hold) - alive * (
                0.25 * (w.flags[:, 0] > 0)
                + 0.006 * (w.flags[:, 2:].sum(1) - 12).relu()
                + 2 * f.change.square().mean(1)
                + 0.8 * (f.change - prev).square().mean(1)
            )
        w.check()
        assert maxv.max() < 1000 and (w.i == ticks).all() and total.isfinite().all()
        ratio = (progress / (0.0019 * on.sum(0).clamp_min(1))).clamp(0, 1)
        score = total / ticks + alive * (
            1.35 + torch.exp(-(err / 0.30).square()) + 0.85 * ratio
        )
        scores = score.view(12, m)
        rank = 0.85 * scores.mean(0) + 0.15 * scores.min(0).values
        elite = pop[rank.topk(9).indices]
        champ = elite[0].clone()
        mean.lerp_(elite.mean(0), 0.85)
        steps += n * ticks
        live += int(duration.sum())
        stats = dict(
            round=i + 1,
            steps=steps,
            active=live,
            parent=rank[0].item(),
            best=rank.max().item(),
            survived=int(alive[::m].sum()),
            advance=ratio[::m].mean().item(),
        )
        for key, vec in [("actor", mean), ("elite", champ)]:
            save(out / f"{key}-{i + 1:04d}.pt", adapt(model, vec, stage))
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
    p.add_argument("stage", choices=["range", "brake"])
    p.add_argument("rounds", type=int)
    p.add_argument("source", type=Path)
    p.add_argument("name")
    a = p.parse_args()
    train(a.stage, a.rounds, a.source, a.name)
