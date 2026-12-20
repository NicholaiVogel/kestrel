"""PPO on Kestrel control ticks. Never give surface, planned commands or pushes to the actor."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import torch
from command_net import heading, local_motion, up_vector
from command_train import ROOT, save
from course import unpack, wrap
from field import XML, Field
from range_train import WARM
from steering import load
from storm import Storm, schedule, score
from torch import nn

T = 32
B = 256
E = 3
CH = 8
SEED = 705199


class Run:
    def __init__(self, src, n):
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.manual_seed(SEED)
        self.n = n
        self.f = Field(n)
        self.actor = Storm(unpack(load(src))).cuda()
        self.critic = nn.Sequential(
            nn.Linear(228, 160),
            nn.ELU(),
            nn.Linear(160, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        ).cuda()
        self.opt = torch.optim.Adam(
            [
                dict(params=self.actor.head.parameters(), lr=0.000105),
                dict(params=self.critic.parameters(), lr=0.001),
            ],
            fused=True,
        )
        self.count = torch.zeros(33, dtype=torch.long, device="cuda")
        self.i = 0
        self.ids = torch.tensor([0, 1, 2, 3] + self.f.pads, device="cuda")
        self.pads = self.ids[4:]
        self.sd = 0.041

    def begin(self):
        f = self.f
        w = f.w
        n = self.n
        level = min(1.0, 0.42 + 0.58 * self.i / 80)
        self.env = schedule(n, T * CH + 1, SEED + self.i, level, "cuda")
        self.level = level
        terrain = torch.randint(0, 10, (n,), device="cuda")
        terrain = torch.where(terrain < 3, terrain, 0)
        f.reset(torch.zeros_like(w.i), terrain, level * 0.75)
        self.h = torch.zeros(1, n, 96, device="cuda")
        self.yaw = torch.zeros(n, device="cuda")
        self.alive = w.all.clone()
        w.temp.copy_(torch.rand(n, 1, device="cuda") * w.temp.new_tensor(WARM) * 2.5)
        self.last = w.pos.new_zeros(n, 4, 2)
        self.motion = f.vel.clone()

    def features(self, t):
        f = self.f
        w = f.w
        f.cmd = self.env["cmd"][t]
        x = torch.cat([f.obs(), wrap(self.yaw - heading(w.imu[:, :4]))[:, None]], 1)
        y, h = self.actor.encode(x[None], self.h)
        s = torch.cat(
            [
                y[0],
                self.motion * 4,
                up_vector(w.pos[:, 3:7]),
                w.pos[:, 2:3] * 6,
                self.env["mu"][t, :, None],
                self.env["force"][t],
                self.alive[:, None],
            ],
            1,
        )
        return s, h

    @torch.no_grad()
    def rollout(self):
        if self.i % CH == 0:
            self.begin()
        f = self.f
        w = f.w
        start = self.i % CH * T
        traj = []
        rejected = torch.zeros_like(self.alive)
        self.sd = max(0.022, 0.041 - 0.00013 * self.i)
        for t in range(start, start + T):
            s, self.h = self.features(t)
            mu = self.actor.mean(s[:, :217])
            noise = torch.randn_like(mu)
            act = mu + self.sd * noise
            grip = self.env["mu"][t]
            f.friction[:, self.ids, 0] = grip[:, None]
            f.external[:, 1, :2].copy_(self.env["force"][t])
            prev = f.change
            _, ok = f.advance(w.base + f.scale * act.clamp(-1, 1))
            # A bad acceleration or per-world solver overflow invalidates the
            # entire lane of this rollout, never a fall reward or bootstrap.
            bad = (
                (w.over != 0)
                | (w.vel.abs().amax(1) > 900)
                | (~torch.isfinite(w.vel).all(1))
                | (~torch.isfinite(w.pos).all(1))
            )
            rejected |= bad
            ok &= ~bad
            self.yaw += 0.02 * f.cmd[:, 2]
            self.motion.lerp_(local_motion(w.pos[:, 3:7], w.vel), 0.075)
            pos = f.pos[:, self.pads, :2]
            load = w.flags[:, 2:]
            slip = (
                (((pos - self.last).norm(dim=2) * 50).clamp_max(0.6) * load).sum(1)
                / load.sum(1).clamp_min(0.5)
                if t
                else self.yaw * 0
            )
            self.last = pos
            err = wrap(heading(w.pos[:, 3:7]) - self.yaw)
            r = (
                score(self.motion, f.cmd, err, slip, (load.sum(1) - 12).relu())
                - 0.3 * (w.flags[:, 0] > 0)
                - 1.5 * f.change.square().mean(1)
                - 0.5 * (f.change - prev).square().mean(1)
            )
            r = torch.where(ok, r, -5.0) * 0.15
            traj.append(
                (
                    s,
                    act,
                    -0.5 * noise.square().sum(1),
                    r,
                    self.alive,
                    ok,
                    slip,
                    w.vel.abs().amax(1),
                )
            )
            self.alive = self.alive & ok
            # Keep terminal worlds out of subsequent solves on the floor. No
            # new live episode or reward is created until the next full reset.
            w.set(-torch.ones_like(w.i), ~self.alive)
            w.pos[:, 2].masked_fill_(~self.alive, 0.45)
            w.over.masked_fill_(bad, 0)
        if rejected.any():
            print(
                "rejected lanes", self.i, torch.where(rejected)[0].tolist(), flush=True
            )
        assert int(rejected.sum()) <= self.n // 100, "systemic simulator failure"
        self.count[32] += rejected.sum()
        w.check()
        s, act, lp, r, alive, ok, slip, peak = map(torch.stack, zip(*traj))
        alive[:, rejected] = False
        assert (w.i[self.alive] == start + T).all()
        for tensor in (s, act, lp, r, ok, slip, peak):
            tensor[:, rejected] = 0
        assert peak.max() < 1000
        assert torch.equal(f.friction[:, self.ids, 0], grip[:, None].expand(-1, 8))
        last = self.features(start + T)[0]
        last[rejected] = 0
        v = self.critic(torch.cat([s, last[None]])).squeeze(-1)
        adv = r + 0.985 * v[1:] * ok - v[:-1]
        for k in range(T - 2, -1, -1):
            adv[k] += 0.985 * 0.95 * adv[k + 1] * ok[k]
        target = adv + v[:-1]
        a = adv[alive]
        adv = ((adv - a.mean()) / a.std().clamp_min(1e-6)).clamp(-5, 5)
        assert (
            all(u.isfinite().all() for u in [s, act, adv, target, r, peak, slip])
            and a.numel() > B
        )
        cmd = self.env["cmd"]
        idx = (
            ((cmd[start : start + T].sign() + 1) * cmd.new_tensor([9.0, 3.0, 1.0]))
            .sum(-1)
            .long()
        )
        self.count[:27].scatter_add_(0, idx[alive], torch.ones_like(idx[alive]))
        u = slice(start, start + T)
        env = self.env
        self.count[27] += alive.sum()
        self.count[28] += ((env["mu"][u] <= 0.041) & alive).sum()
        self.count[29] += ((env["force"][u].norm(dim=2) > 0) & alive).sum()
        b = max(start, 1)
        e = start + T
        self.count[30] += (
            (env["mu"][b:e] != env["mu"][b - 1 : e - 1]) & alive[b - start :]
        ).sum()
        self.count[31] += (
            (cmd[b:e] != cmd[b - 1 : e - 1]).any(-1) & alive[b - start :]
        ).sum()
        return (
            (s[alive], act[alive], lp[alive], adv[alive], target[alive]),
            float(r[alive].mean()),
            int(self.alive.sum()),
        )

    def update(self):
        (s, a, old, adv, target), r, up = self.rollout()
        kl = []
        for epoch in range(E):
            for j in torch.randperm(len(s), device="cuda").chunk(self.n // B * T // 8):
                x = s[j]
                mu = self.actor.mean(x[:, :217])
                d = -0.5 * ((a[j] - mu) / self.sd).square().sum(1) - old[j]
                ratio = d.exp()
                if not kl:
                    assert (ratio - 1).abs().max() < 0.002
                kl.append((ratio.detach() - 1 - d.detach()).mean())
                critic = self.critic(x).squeeze(1)
                loss = (
                    -torch.minimum(
                        ratio * adv[j], ratio.clamp(0.8, 1.2) * adv[j]
                    ).mean()
                    + 0.5 * (critic - target[j]).square().mean()
                    + 2 * (mu.abs() - 1).relu().square().mean()
                    + 0.025 * (mu - x[:, 197:217]).square().mean()
                )
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                for net in (self.actor.head, self.critic):
                    nn.utils.clip_grad_norm_(
                        net.parameters(), 1, error_if_nonfinite=True
                    )
                self.opt.step()
        self.i += 1
        return dict(
            update=self.i,
            scheduled=self.i * T * self.n,
            live=int(self.count[27]),
            level=self.level,
            up=up,
            reward=r,
            kl=float(torch.stack(kl).mean()),
        )

    def check(self):
        assert self.i % CH == 0 and self.count[:27].sum() == self.count[27]
        assert all(
            int(v["step"]) == self.i * E * (self.n // B * T // 8)
            for v in self.opt.state.values()
        )


def main(a):
    out = ROOT / "runs" / a.name
    out.mkdir(exist_ok=True, parents=True)
    lock = (out / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert a.worlds % B == 0 and a.updates % CH == 0
    tag = {
        str(p.name): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            a.source,
            XML,
            ROOT / "data/reset.npy",
            *[
                ROOT / "gpu" / (k + ".py")
                for k in (
                    "storm",
                    "storm_train",
                    "field",
                    "plant",
                    "kernels",
                    "course",
                    "command_net",
                    "transitions",
                    "range_train",
                    "setup_gpu",
                    "command_train",
                )
            ],
        ]
    }
    tag["worlds"] = a.worlds
    run = Run(a.source, a.worlds)
    path = out / "resume.pt"
    if path.exists():
        z = load(path)
        assert z["tag"] == tag
        run.actor.load_state_dict(z["actor"])
        run.critic.load_state_dict(z["critic"])
        run.opt.load_state_dict(z["opt"])
        run.i = z["i"]
        run.count.copy_(z["count"])
        torch.cuda.set_rng_state(z["rng"])
        run.check()
        print("resume", run.i, flush=True)
    else:
        save(out / "actor-0000.pt", run.actor.state_dict())
    while run.i < a.updates:
        stats = run.update()
        if run.i % CH == 0:
            run.check()
            save(out / f"actor-{run.i:04d}.pt", run.actor.state_dict())
            save(
                path,
                dict(
                    tag=tag,
                    actor=run.actor.state_dict(),
                    critic=run.critic.state_dict(),
                    opt=run.opt.state_dict(),
                    i=run.i,
                    count=run.count.cpu(),
                    rng=torch.cuda.get_rng_state(),
                ),
            )
            stats["exposure"] = run.count.tolist()
        print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("updates", type=int)
    p.add_argument(
        "--source", type=Path, default=ROOT / "runs/cmd06-range/actor-0006.pt"
    )
    p.add_argument("--name", default="cmd07-live")
    p.add_argument("--worlds", type=int, default=1280)
    main(p.parse_args())
