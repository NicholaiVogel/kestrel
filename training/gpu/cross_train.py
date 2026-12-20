"""Policy search: hard axes. Parent pool, sparse mutations, signed travel and verified alternating support."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import torch
from command_train import ROOT, save
from compass import features, inputs, restore
from course import wrap
from field import XML, Field
from steering import heading, load


@torch.no_grad()
def run(src, rounds):
    out = ROOT / "runs/cmd08-cross"
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    tag = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            src,
            Path(__file__),
            XML,
            ROOT / "data/reset.npy",
            *[
                ROOT / "gpu" / (k + ".py")
                for k in (
                    "omni",
                    "compass",
                    "field",
                    "plant",
                    "kernels",
                    "setup_gpu",
                    "command_net",
                )
            ],
        ]
    }
    torch.manual_seed(86436)
    torch.backends.cudnn.allow_tf32 = False
    net = restore(load(src)).cuda()
    m = 256
    n = 5 * m
    f = Field(n)
    w = f.w
    seed = net.adapter[1:6].clone()
    pool = seed[:, None].repeat(1, 16, 1, 1)
    dev = "cuda"
    start = live = steps = 0
    file = out / "resume.pt"
    if file.exists():
        ck = load(file)
        assert ck["tag"] == tag
        pool = ck["pool"].cuda()
        torch.cuda.set_rng_state(ck["rng"])
        start = ck["round"]
        live = ck["live"]
        steps = ck["steps"]
    cmd = seed.new_tensor(inputs[1:6]).repeat_interleave(m, 0) * seed.new_tensor(
        [0.1, 0.1, 1]
    )
    pad = torch.tensor(f.pads, device=dev)
    goal = cmd[:, :2]
    pivot = cmd[:, 2] != 0
    for i in range(start, rounds):
        ticks = 170 if i < 9 else 225 if i < 19 else 305 if i < 28 else 405
        parent = pool[:, torch.randint(0, 16, (m,), device=dev)]
        partner = pool[:, torch.randint(0, 16, (m,), device=dev)]
        p = parent.lerp(partner, torch.rand(5, m, 1, 1, device=dev) * 0.65)
        scale = seed.new_tensor([0.005, 0.014, 0.030, 0.072]).repeat_interleave(m // 4)[
            None, :, None, None
        ] * max(0.40, 0.982**i)
        noise = torch.randn_like(p) * scale
        noise[:, :, 12:] *= 0.18
        noise[:, :, :, 3:] *= 0.45
        noise *= (
            torch.rand(5, m, 20, 1, device=dev)
            < torch.rand(5, m, 1, 1, device=dev) * 0.65 + 0.09
        )
        p += noise
        p[:, :16] = pool
        p[:, 16] = seed
        weights = p.reshape(n, 20, 6)
        f.reset(torch.zeros_like(w.i), torch.zeros_like(w.i))
        f.cmd.copy_(cmd)
        f.friction[:, [0, 1, 2, 3] + f.pads, 0] = (
            0.83 if i % 3 == 0 else 0.62 + 0.56 * torch.rand(1, device=dev)
        )
        h = seed.new_zeros(1, n, 96)
        age = seed.new_zeros(n)
        total = age.clone()
        previous = seed.new_zeros(n, 2)
        disp = previous.clone()
        free = previous.clone()
        peak = previous.clone()
        last = age.clone() - 1
        alt = age.clone()
        alive = w.all.clone()
        badall = ~alive
        drift = age.clone()
        old = None
        for t in range(ticks):
            obs = torch.cat(
                [
                    f.obs(),
                    wrap(cmd[:, 2] * (t * 0.02) - heading(w.imu[:, :4]))[:, None],
                ],
                1,
            )
            y, h = net.omni(obs[None], h)
            y = y[0]
            extra = (features(net.omni, y, obs)[:, None] * weights).sum(2)
            _, ok = f.advance(w.base + f.scale * (y + extra).clamp(-1, 1))
            age += alive
            bad = (
                (w.over != 0) | (~w.vel.isfinite().all(1)) | (w.vel.abs().amax(1) > 900)
            )
            badall |= bad
            alive &= ok & ~bad
            yaw = heading(w.pos[:, 3:7])
            c = yaw.cos()
            s = yaw.sin()
            dx, dy = (w.pos[:, :2] - previous).unbind(1)
            previous = w.pos[:, :2].clone()
            disp += torch.stack([dx * c + dy * s, dy * c - dx * s], 1) * alive[:, None]
            e = wrap(yaw - cmd[:, 2] * (t + 1) * 0.02)
            xy = f.pos[:, pad, :2]
            F = w.flags[:, 2:]
            slip = (
                ((xy - old).norm(dim=2) * 50 * F).sum(1) / F.sum(1).clamp_min(0.5)
                if t
                else age * 0
            )
            old = xy
            contact = F.reshape(n, 2, 2).sum(-1)
            air = contact < 0.05
            heel = f.pos[:, pad, 2].reshape(n, 2, 2).amin(-1) - 0.00104
            landing = (free >= 5) & (peak > 0.002) & (contact > 0.05)
            peak = torch.where(air, torch.maximum(peak, heel), 0.0)
            free = torch.where(air, free + 1, 0.0)
            land = (landing.sum(1) == 1) & alive
            which = landing[:, 1].float()
            alt += land & (which != last)
            last = torch.where(land, which, last)
            along = (disp * goal).sum(1) / goal.norm(dim=1).clamp_min(0.01)
            off = torch.where(goal[:, 0] != 0, disp[:, 1], disp[:, 0]).abs()
            drift = torch.maximum(drift, w.pos[:, :2].norm(dim=1))
            time = (t + 1) * 0.02
            merit = torch.where(
                pivot,
                2.0 - 8 * drift.clamp_max(0.35) - 1.6 * e.abs(),
                (along * 1.45 - off) / (0.04 + 0.055 * time) * 3.0 - 1.8 * e.abs(),
            )
            total += torch.where(
                alive, merit - 4 * slip.clamp_max(0.35) - 0.4 * (w.flags[:, 0] > 0), 0.0
            )
            w.set(-torch.ones_like(w.i), ~alive)
            w.pos[:, 2].masked_fill_(~alive, 0.45)
            w.over.masked_fill_(bad, 0)
        w.check()
        assert badall.sum() <= 12 and (w.i[alive] == ticks).all()
        score = (
            total / ticks
            + age / ticks * 2
            + alive
            * (
                5.0
                + 1.3 * alt.clamp_max(5)
                + torch.where(
                    pivot,
                    3 * torch.exp(-(drift / 0.09).square()) - 2 * e.abs(),
                    (2 * along - off * 1.25) / (0.02 + 0.05 * time) * 5 - 1.8 * e.abs(),
                )
            )
        )
        score = score.masked_fill(badall, -100).view(5, m)
        assert score.isfinite().all()
        idx = score.topk(16, 1).indices
        pool = p[torch.arange(5, device=dev)[:, None], idx].clone()
        live += int(age[~badall].sum())
        steps += ticks * n
        for k, arr in [("elite", pool[:, 0]), ("actor", pool[:, :5].mean(1))]:
            net.adapter[1:6].copy_(arr)
            save(out / f"{k}-{i + 1:04d}.pt", net.state_dict())
        top = idx[:, 0] + torch.arange(5, device=dev) * m
        stats = dict(
            round=i + 1,
            steps=steps,
            live=live,
            bad=int(badall.sum()),
            mm=(disp[top] * 1000).round().tolist(),
            yaw=(yaw[top] * 57.296).round().tolist(),
            alt=alt[top].tolist(),
            up=alive[top].int().tolist(),
        )
        save(
            file,
            dict(tag=tag, rng=torch.cuda.get_rng_state(), pool=pool.cpu(), **stats),
        )
        print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("rounds", type=int)
    a = p.parse_args()
    run(a.source, a.rounds)
