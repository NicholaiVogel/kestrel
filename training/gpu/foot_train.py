"""Foot-contact curriculum on top of a Compass checkpoint."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import torch
from command_net import heading
from command_train import ROOT, save
from compass import features, inputs, restore
from course import wrap
from field import XML, Field
from range_train import WARM
from steering import load as load_ckpt


@torch.no_grad()
def run(a):
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(803155)
    out = ROOT / "runs" / a.name
    out.mkdir(exist_ok=True, parents=True)
    lock = (out / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    net = restore(load_ckpt(a.source)).eval().cuda()
    m = 80
    n = 2 * 8 * m
    f = Field(n)
    w = f.w
    dev = "cuda"
    path = out / "resume.pt"
    tag = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            a.source,
            Path(__file__),
            XML,
            ROOT / "data/reset.npy",
            *[
                ROOT / "gpu" / (k + ".py")
                for k in (
                    "omni",
                    "compass",
                    "command_net",
                    "field",
                    "kernels",
                    "plant",
                    "setup_gpu",
                    "range_train",
                )
            ],
        ]
    }
    mean = net.adapter.clone()
    elite = mean.clone()
    start = live = steps = 0
    if path.exists():
        c = load_ckpt(path)
        assert tag == c["tag"]
        mean = c["mean"].cuda()
        elite = c["elite"].cuda()
        start, live, steps = c["round"], c["live"], c["steps"]
        torch.cuda.set_rng_state(c["rng"])
        print("resume", start, flush=True)
    raw = mean.new_tensor(inputs).repeat_interleave(m, dim=0).repeat(2, 1)
    cmd = raw * mean.new_tensor([0.1, 0.1, 1])
    turn = cmd[:, 2]
    pad = torch.tensor(f.pads, device=dev)
    init_mu = mean.new_ones(8) * 0.83
    # Rank candidates on shared friction, temperature and force histories. One clean lane per anchor.
    for i in range(start, a.rounds):
        ticks = 155 if i < 12 else 240 if i < 26 else 345
        sd = max(0.0035, 0.019 * 0.95**i)
        scale = mean.new_tensor([0.68, 1, 1, 0.32, 0.5, 0.5])
        noise = torch.randn(8, m // 2, 20, 6, device=dev) * scale * sd
        noise[:, : m // 4] *= 0.27
        noise[:, m // 4 :] *= torch.rand(8, m // 4, 20, 1, device=dev) < 0.35
        noise[:, m // 4 :] *= 1.65
        noise[:, :, 12:] *= 0.42
        pop = mean[:, None] + torch.cat([noise, -noise], 1)
        pop[:, 0] = mean
        pop[:, m // 2] = elite
        param = pop.reshape(-1, 20, 6).repeat(2, 1, 1)
        f.reset(torch.zeros_like(w.i), torch.zeros_like(w.i))
        f.cmd.copy_(cmd)
        env = torch.rand(8, 4, device=dev)
        w.temp[n // 2 :] = mean.new_tensor(WARM) * (
            env[:, :1] * min(1.0, 0.2 + i / 18)
        ).repeat_interleave(m, 0)
        mu = torch.cat([init_mu, 0.57 + 0.60 * env[:, 1]]).repeat_interleave(m)
        f.friction[:, [0, 1, 2, 3] + f.pads, 0] = mu[:, None]
        h = mean.new_zeros(1, n, 96)
        total = mean.new_zeros(n)
        target = total.clone()
        alive = w.all.clone()
        last = total.clone()
        disp = mean.new_zeros(n, 2)
        previous = None
        sw = total.clone()
        free = mean.new_zeros(n, 2)
        last_leg = torch.full((n,), -1, device=dev)
        raised = free.clone()
        duo = free.clone()
        pattern = sw.clone()
        badall = ~alive
        prev = disp.clone()
        age = total.clone()
        for t in range(ticks):
            if t == 90:
                f.external[n // 2 :, 1, :2] = (
                    (env[:, 2:] * 2 - 1) * min(0.22, 0.01 * i)
                ).repeat_interleave(m, 0)
            if t == 93:
                f.external.zero_()
            obs = torch.cat([f.obs(), wrap(target - heading(w.imu[:, :4]))[:, None]], 1)
            y, h = net.omni(obs[None], h)
            y = y[0]
            feat = features(net.omni, y, obs)
            extra = (param * feat[:, None]).sum(2)
            _, ok = f.advance(w.base + f.scale * (y + extra).clamp(-1, 1))
            target += 0.02 * turn
            age += alive
            bad = (
                (w.over != 0) | (~w.vel.isfinite().all(1)) | (w.vel.abs().amax(1) > 900)
            )
            badall |= bad
            alive = alive & ok & ~bad
            theta = heading(w.pos[:, 3:7])
            delta = w.pos[:, :2] - prev
            prev = w.pos[:, :2].clone()
            c = theta.cos()
            s = theta.sin()
            dx, dy = delta.unbind(1)
            v = torch.stack([dx * c + dy * s, dy * c - dx * s], 1)
            disp += v * alive[:, None]
            err = wrap(theta - target)
            last = torch.where(alive, err, last)
            load = w.flags[:, 2:]
            pos = f.pos[:, pad, :2]
            slip = (
                (((pos - previous).norm(dim=2) * 50).clamp_max(0.5) * load).sum(1)
                / load.sum(1).clamp_min(0.5)
                if t
                else total * 0
            )
            previous = pos
            foot = load.reshape(n, 2, 2).sum(2)
            # Require a real unload, clearance and return under load. Reward
            # alternating transfer, not contact chatter or a scrape on one side.
            zpad = f.pos[:, pad, 2].reshape(n, 2, 2).amin(2) - 0.00104
            air = foot < 0.05
            landed = (free >= 5) & (foot > 0.15) & (raised > 0.002) & alive[:, None]
            free = torch.where(air, free + 1, 0.0)
            raised = torch.where(air, torch.maximum(raised, zpad), 0.0)
            leg = landed[:, 1].long()
            valid = landed.sum(1) == 1
            duo += landed.float()
            sw += valid & (leg != last_leg)
            last_leg = torch.where(valid, leg, last_leg)
            pattern += alive * (
                (air.sum(1) == 1) & (foot.max(1).values > 2) & (zpad.amax(1) > 0.002)
            )
            devxy = disp - cmd[:, :2] * ((t + 1) * 0.02)
            dist = devxy.norm(dim=1)
            per = dist / (0.045 + 0.0012 * t)
            angle = err.abs() / (0.22 + 0.001 * t)
            val = (
                1.0
                + 2.0 * (-per).exp()
                + 1.5 * (-angle).exp()
                - 0.85 * per.clamp_max(2.5)
                - 0.45 * angle.clamp_max(3)
                - 2.4 * slip
                - 0.3 * (w.flags[:, 0] > 0)
                - 2 * extra.square().mean(1)
            )
            total += torch.where(alive, val, 0.0)
            w.set(-torch.ones_like(w.i), ~alive)
            w.pos[:, 2].masked_fill_(~alive, 0.45)
            w.over.masked_fill_(bad, 0)
        w.check()
        assert badall.sum() <= 10 and (w.i[alive] == ticks).all()
        live += int(age[~badall].sum())
        steps += n * ticks
        goal = cmd[:, :2] * ticks * 0.02
        drift = (disp - goal).norm(dim=1) / (0.035 + 0.00125 * ticks)
        err = last.abs() / (0.3 + 0.0012 * ticks)
        score = (
            total / ticks
            + age / ticks * 0.8
            + alive
            * (
                1.4
                + 1.5 * (-drift).exp()
                + (-err).exp()
                - 1.3 * drift.clamp_max(2.5)
                - 0.65 * err.clamp_max(3)
                + 0.25 * sw.clamp_max(4)
            )
        )
        # Compare signed travel in both axes. Standing still cannot earn
        # distance credit. Include both directions of load transfer.
        advance = (disp * goal).sum(1) / goal.square().sum(1).clamp_min(0.003)
        sideways = goal[:, 1].abs() > 0
        back = goal[:, 0] < 0
        pivot = goal.norm(dim=1) < 0.001
        off = torch.where(sideways, disp[:, 0].abs(), disp[:, 1].abs())
        direction = 3.7 * advance.clamp(-0.8, 1) - 2 * (
            off / (0.04 + 0.0004 * ticks)
        ).clamp_max(2)
        turn_score = 2.5 * torch.exp(
            -(disp.norm(dim=1) / 0.08).square()
        ) - err.clamp_max(2.0)
        stepping = (
            1.25 * sw.clamp_max(ticks / 34)
            + 1.4 * duo.amin(1).clamp_max(ticks / 68)
            + 2.4 * (pattern / (0.4 * ticks)).clamp_max(1)
        )
        score += alive * (stepping + torch.where(pivot, turn_score, direction))
        score += alive * (sideways | back) * advance.clamp(-0.4, 1) * 3
        scores = score.masked_fill(badall, -50).view(2, 8, m)
        assert scores.isfinite().all()
        rank = 0.65 * scores.mean(0) + 0.35 * scores.min(0).values
        idx = rank.topk(7, dim=1).indices
        best = pop[torch.arange(8, device=dev)[:, None], idx]
        elite = best[:, 0].clone()
        # Independently retain each incumbent when a whole set of candidates fell.
        proposed = mean.lerp(best.mean(1), 0.81)
        mean = torch.where(
            (rank.max(1).values > rank[:, 0])[:, None, None], proposed, mean
        )
        for label, a0 in [("actor", mean), ("elite", elite)]:
            net.adapter.copy_(a0)
            save(out / f"{label}-{i + 1:04d}.pt", net.state_dict())
        stats = dict(
            round=i + 1,
            steps=steps,
            live=live,
            bad=int(badall.sum()),
            up=alive[::m].int().tolist(),
            forward=(disp[: n // 2 : m, 0] * 1000).round().tolist(),
            side=(disp[: n // 2 : m, 1] * 1000).round().tolist(),
            heading_error=(last[: n // 2 : m] * 57.3).round().tolist(),
            fitness=rank[:, 0].mean().item(),
            alt=sw[: n // 2 : m].int().tolist(),
        )
        save(
            path,
            dict(
                tag=tag,
                rng=torch.cuda.get_rng_state(),
                elite=elite.cpu(),
                mean=mean.cpu(),
                **stats,
            ),
        )
        print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("rounds", type=int)
    p.add_argument("--name", default="cmd08-foot")
    run(p.parse_args())
