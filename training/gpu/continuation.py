"""Longer command-only rollouts with isolated locomotion and recovery specialists."""

import argparse
import fcntl
import hashlib
import json
import time

import torch
from command_net import heading, local_motion, up_vector
from command_train import LANES, ROOT, SEED, T, Train, save
from field import XML
from objectives import command_at, rising, tracking

PARENTS = {"walk": "transfer-01/actor-0006.pt", "rise": "field-mixed/actor-0064.pt"}


def load(p):
    return torch.load(p, map_location="cpu", weights_only=True)


class Specialist(Train):
    def __init__(self, n, mode, parent):
        # TF32 GRU kernels give different probabilities for one tick vs. BPTT.
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        super().__init__(n, mode)
        self.walk = mode == "walk"
        self.period = 12 if self.walk else 4
        self.actor.load_state_dict(parent)
        assert all(
            torch.equal(v.cpu(), parent[k]) for k, v in self.actor.state_dict().items()
        )
        self.sd = 0.017 if self.walk else 0.115
        self.opt.param_groups[0]["lr"] = 0.000027 if self.walk else 0.00038
        self.opt.param_groups[1]["lr"] = 0.00075

    def begin(self):
        f = self.f
        n = self.n
        r = torch.rand(n, 10, device="cuda")
        pose = torch.zeros_like(f.w.i) if self.walk else (r[:, 0] * 4).long() + 1
        terrain = torch.where(r[:, 1] < 0.52, 0, (r[:, 2] * 3).long() + 1)
        f.reset(pose, terrain, min(1.0, 0.2 + self.i / 200))
        # Plant.set initializes i from the pose bank index, not elapsed time.
        # Command rollouts have no motion clock. Count physical ticks from zero.
        if not self.walk:
            assert torch.equal(f.w.i, pose - 1)
            f.w.i.zero_()
        self.h.zero_()
        f.cmd.zero_()
        self.group = torch.bucketize(
            r[:, 3].contiguous(), r.new_tensor([0.54, 0.67, 0.81, 0.91])
        )
        self.speed = torch.where(r[:, 4] < 0.4, 0.1, 0.084 + 0.036 * r[:, 5])
        self.on = (r[:, 6] * 68).long() + 20
        self.off = (r[:, 7] * 108).long() + 161
        self.push = (r[:, 8:] - 0.5) * min(0.75, 0.08 + self.i / 220) * (r[:, :1] < 0.4)
        if not self.walk:
            # Small random initial angular velocities; no support forces or scripted poses.
            f.w.vel[:, 3:6] = (r[:, 1:4] - 0.5) * 1.2
        self.smooth = torch.zeros_like(f.cmd)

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
            if self.walk:
                f.cmd[:, 0] = command_at(self.group, self.speed, self.on, self.off, t)
                if t == 83:
                    f.external[:, 1, :2].copy_(self.push)
                if t == 86:
                    f.external.zero_()
            obs = f.obs()
            state = f.state(obs)
            mu, self.h = self.actor(obs[None], self.h)
            noise = torch.randn_like(mu[0])
            sample = mu[0] + self.sd * noise
            previous = f.change
            _, ok = f.advance(w.base + f.scale * sample)
            up = up_vector(w.pos[:, 3:7])[:, 2]
            height = (w.pos[:, :3] * f.normal).sum(1)
            contact = (w.flags[:, 0] > 0).float()
            force = w.flags[:, 2:].sum(1)
            effort = f.change.square().mean(1) + 0.4 * (
                f.change - previous
            ).square().mean(1)
            if self.walk:
                self.smooth.lerp_(local_motion(w.pos[:, 3:7], w.vel), 0.08)
                active = ((height - 0.10) / 0.078).clamp(0, 1) * up.clamp(0, 1).square()
                value = tracking(self.smooth, f.cmd, active, heading(w.pos[:, 3:7]))
            else:
                value = rising(height, up, force, w.vel[:, 3:6].norm(dim=1))
            reward = 0.23 * (
                value
                - 0.09 * contact
                - 0.002 * (force - 12).clamp(0, 40)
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
        if self.walk:
            f.cmd[:, 0] = command_at(self.group, self.speed, self.on, self.off, t + 1)
        val = self.critic(torch.cat((s, f.state(f.obs())[None]), 0)).squeeze(-1)
        adv = r + 0.99 * val[1:] - val[:-1]
        for j in range(T - 2, -1, -1):
            adv[j].add_(adv[j + 1], alpha=0.99 * 0.965)
        targets = adv + val[:-1]
        adv = ((adv - adv.mean()) / (adv.std() + 1e-6)).clamp(-4, 4)
        assert all(t.isfinite().all() for t in (s, act, r, adv, targets))
        self.exposure.scatter_add_(0, f.terrain, torch.full_like(f.terrain, T))
        self.down += int((f.pose > 0).sum()) * T
        self.extra = {
            "x_mm": round(float(w.pos[:, 0].mean()) * 1000, 2),
            "mean_height_mm": round(float(height.mean()) * 1000, 2),
            "last_upright": int(ok[-1].sum()),
        }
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
    out = ROOT / "runs" / ("cmd02-" + mode)
    out.mkdir(exist_ok=True, parents=True)
    lock = (out / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    parent = ROOT / "runs" / PARENTS[mode]
    files = [parent, XML, ROOT / "data/reset.npy"] + [
        ROOT / "gpu" / x
        for x in (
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
    agent = Specialist(worlds, mode, load(parent))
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
        stats.update(agent.extra)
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
    p.add_argument("mode", choices=PARENTS)
    p.add_argument("updates", type=int)
    p.add_argument("--worlds", type=int, default=1536)
    args = p.parse_args()
    run(args.mode, args.updates, args.worlds)
