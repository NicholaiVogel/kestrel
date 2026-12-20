"""Bounded transition and tilt-curriculum pilots from immutable checkpoints."""

import argparse
import fcntl
import hashlib
import json
import time

import torch
from command_net import heading, up_vector
from command_train import LANES, ROOT, SEED, T, Train, save
from continuation import load
from field import XML, ft, q0
from objectives import rising, tracking
from transitions import Transition, tilted, timeline

SOURCES = {"switch": "cmd02-brake/actor-0012.pt", "catch": "field-mixed/actor-0064.pt"}


class Runner(Train):
    def __init__(self, n, mode, parent):
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        super().__init__(n, mode)
        self.actor.load_state_dict(parent)
        self.switch = mode == "switch"
        self.period = 12 if self.switch else 4
        self.sd = 0.018 if self.switch else 0.065
        self.opt.param_groups[1]["lr"] = 0.0007
        if self.switch:
            self.actor = Transition(self.actor).cuda()
            self.opt.param_groups[0]["params"] = list(self.actor.delta.parameters())
            self.opt.param_groups[0]["lr"] = 0.00011
        else:
            self.opt.param_groups[0]["lr"] = 0.00023
            w = self.f.w
            w.bankq = torch.cat((w.bankq[:1], ft(tilted(w.cpu, q0, range(1, 91)))))
            w.bankv = torch.zeros(len(w.bankq), 46, device="cuda")
        original = self.actor.core if self.switch else self.actor
        assert all(
            torch.equal(v.cpu(), parent[k]) for k, v in original.state_dict().items()
        )

    def begin(self):
        f = self.f
        w = f.w
        n = self.n
        r = torch.rand(n, 9, device="cuda")
        self.h.zero_()
        f.cmd.zero_()
        if self.switch:
            field = torch.where(r[:, 0] < 0.75, 0, (r[:, 1] * 3).long() + 1)
            f.reset(torch.zeros_like(w.i), field, min(0.75, 0.10 + self.i / 256))
            off = (r[:, 2] * 185).long() + 73
            on = torch.where(r[:, 3] < 0.13, (r[:, 4] * 60).long(), 0)
            off = torch.where(r[:, 3] < 0.13, 450, off)
            off = torch.where(r[:, 3] > 0.94, 0, off)
            again = torch.where(
                (r[:, 3] > 0.48) & (r[:, 3] < 0.94),
                off + 35 + (r[:, 5] * 99).long(),
                450,
            )
            self.plan = timeline(on, off, again, T * self.period)
            self.push = (r[:, 6:8] - 0.5) * 0.46 * (r[:, 8:] < 0.24)
            self.anchor = torch.zeros_like(w.pos[:, :2])
            self.stop = off
        else:
            # Widen the cone without losing easier starts or excluding floor cases.
            cap = min(45, 8 + self.i // 4)
            degrees = torch.where(r[:, 0] < 0.08, 90, (r[:, 1] * cap).long() + 1)
            self.degrees = degrees
            poses = 1 + 4 * (degrees - 1) + (r[:, 2] * 4).long()
            f.reset(poses, torch.zeros_like(poses))
            w.i.zero_()
            w.vel[:, 3:6] = (r[:, 4:7] - 0.5) * 0.9

    @torch.no_grad()
    def roll(self):
        f = self.f
        w = f.w
        chunk = self.i % self.period
        if chunk == 0:
            self.begin()
        initial = self.h.clone()
        traj = []
        for k in range(T):
            t = T * chunk + k
            if self.switch:
                f.cmd[:, 0] = self.plan[t]
                self.anchor = torch.where(
                    (t == self.stop)[:, None], w.pos[:, :2], self.anchor
                )
                if t == 56:
                    f.external[:, 1, :2].copy_(self.push)
                if t == 59:
                    f.external.zero_()
            obs = f.obs()
            state = f.state(obs)
            mu, self.h = self.actor(obs[None], self.h)
            noise = torch.randn_like(mu[0])
            sample = mu[0] + self.sd * noise
            before = f.change
            _, ok = f.advance(w.base + f.scale * sample)
            up = up_vector(w.pos[:, 3:7])[:, 2]
            height = (w.pos[:, :3] * f.normal).sum(1)
            contact = (w.flags[:, 0] > 0).float()
            force = w.flags[:, 2:].sum(1)
            effort = f.change.square().mean(1) + 0.4 * (
                f.change - before
            ).square().mean(1)
            spin = w.vel[:, 3:6].norm(dim=1)
            if self.switch:
                active = ((height - 0.1) / 0.078).clamp(0, 1) * up.clamp(0, 1).square()
                drift = (w.pos[:, :2] - self.anchor).norm(dim=1)
                value = tracking(f.vel, f.cmd, active, heading(w.pos[:, 3:7]))
                value += (
                    active
                    * (f.cmd[:, 0] == 0)
                    * (
                        0.7
                        + 0.45 * (-drift / 0.08).exp()
                        + 0.35 * (-spin.square()).exp()
                    )
                )
            else:
                value = (
                    rising(height, up, force, spin)
                    + 0.4 * ok.float() * (-spin.square()).exp()
                )
            reward = 0.15 * (
                value
                - 0.10 * contact
                - 0.003 * (force - 12).clamp(0, 40)
                - 1.2 * effort
            )
            traj.append(
                (state, sample, -0.5 * noise.square().sum(-1), reward, ok, contact)
            )
        w.check()
        assert (
            w.vel.abs().max() < 1000
            and (w.pos[:, 2] > -0.4).all()
            and (w.i == T * (chunk + 1)).all()
        )
        s, act, lp, r, ok, contact = map(torch.stack, zip(*traj))
        if self.switch:
            f.cmd[:, 0] = self.plan[t + 1]
        val = self.critic(torch.cat((s, f.state(f.obs())[None]), 0)).squeeze(-1)
        adv = r + 0.99 * val[1:] - val[:-1]
        for j in range(T - 2, -1, -1):
            adv[j].add_(adv[j + 1], alpha=0.99 * 0.965)
        targets = adv + val[:-1]
        adv = ((adv - adv.mean()) / (adv.std() + 1e-6)).clamp(-4, 4)
        assert all(x.isfinite().all() for x in (s, act, r, adv, targets))
        self.exposure.scatter_add_(0, f.terrain, torch.full_like(f.terrain, T))
        if not self.switch:
            self.down += int((self.degrees == 90).sum()) * T
        return (
            initial,
            s,
            act,
            lp,
            adv,
            targets,
            [float(x.float().mean()) for x in (r, ok, contact)],
        )


def run(mode, updates, worlds):
    out = ROOT / "runs" / ("cmd03-" + mode)
    out.mkdir(exist_ok=True, parents=True)
    lock = (out / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    parent = ROOT / "runs" / SOURCES[mode]
    files = [parent, XML, ROOT / "data/reset.npy"] + [
        ROOT / "gpu" / x
        for x in (
            "phase3.py",
            "transitions.py",
            "continuation.py",
            "objectives.py",
            "command_train.py",
            "field.py",
            "plant.py",
            "command_net.py",
            "kernels.py",
            "setup_gpu.py",
        )
    ]
    tag = dict(
        mode=mode,
        worlds=worlds,
        seed=SEED,
        inputs={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    )
    assert worlds % LANES == 0
    agent = Runner(worlds, mode, load(parent))
    path = out / "resume.pt"
    assert updates % agent.period == 0
    if path.exists():
        agent.restore(load(path), tag)
    else:
        save(out / "initial.pt", agent.actor.state_dict())
    start = agent.i
    t = time.monotonic()
    print("start", mode, start, updates, flush=True)
    assert start <= updates and start % agent.period == 0
    while agent.i < updates:
        stats = agent.step()
        if agent.i % agent.period == 0:
            ck = agent.checkpoint(tag)
            save(out / f"actor-{agent.i:04d}.pt", ck["actor"])
            save(path, ck)
            stats.update(
                committed=ck["steps"], terrain=ck["exposure"].tolist(), down=ck["down"]
            )
        stats["sps"] = round((agent.i - start) * T * worlds / (time.monotonic() - t))
        print(json.dumps(stats), flush=True)
    assert load(path)["steps"] == updates * T * worlds


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=SOURCES)
    p.add_argument("updates", type=int)
    p.add_argument("--worlds", type=int, default=1536)
    args = p.parse_args()
    run(args.mode, args.updates, args.worlds)
