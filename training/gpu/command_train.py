"""Train command-only recurrent PPO, without a gait clock or motion requests."""

import argparse
import fcntl
import hashlib
import json
import time
from pathlib import Path

import torch
from command_net import Actor
from field import XML, Field
from torch import nn

T = 32
CHUNKS = 4
EPOCHS = 4
LANES = 128
SEED = 31127
ROOT = Path(__file__).resolve().parents[1]


def save(path, data):
    tmp = path.with_suffix(".partial")
    torch.save(data, tmp)
    tmp.replace(path)


def requests(n):
    # Include stops, isolated axes and simultaneous translation and rotation.
    r = torch.rand(n, 4, device="cuda")
    v = (r[:, :3] * 2 - 1) * r.new_tensor([0.12, 0.075, 0.8])
    category = (r[:, 3] * 6).long()
    return v * (
        (category[:, None] == torch.arange(1, 4, device="cuda"))
        | (category[:, None] >= 4)
    )


class Train:
    def __init__(self, n, mode):
        self.f = Field(n)
        self.n = n
        self.mode = mode
        torch.manual_seed(SEED)
        self.actor = Actor().cuda()
        self.critic = nn.Sequential(
            nn.Linear(111, 192),
            nn.ELU(),
            nn.Linear(192, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        ).cuda()
        self.opt = torch.optim.Adam(
            [
                {"params": self.actor.parameters(), "lr": 0.00024},
                {"params": self.critic.parameters(), "lr": 0.001},
            ],
            fused=True,
        )
        self.i = 0
        self.sd = 0.075
        self.h = torch.zeros(1, n, 96, device="cuda")
        self.exposure = torch.zeros(4, dtype=torch.long, device="cuda")
        self.down = 0

    @torch.no_grad()
    def roll(self):
        f = self.f
        n = self.n
        w = f.w
        if self.i % CHUNKS == 0:
            pose = (
                torch.randint(1, 5, (n,), device="cuda")
                * (torch.rand(n, device="cuda") < 0.125)
            ).long()
            terrain = torch.randint(0, 4, (n,), device="cuda")
            if self.mode == "flat":
                terrain.zero_()
            f.reset(pose, terrain, min(1.0, 0.35 + self.i / 80))
            self.h.zero_()
            self.lag = torch.rand(n, 1, device="cuda") < 0.15
            self.prev = w.cmd.clone()
            self.push = (
                (torch.rand(n, 2, device="cuda") * 2 - 1)
                * 0.48
                * (torch.rand(n, 1, device="cuda") < 0.25)
            )
        if self.i % 2 == 0:
            f.cmd = requests(n)
            f.cmd[f.pose > 0] = 0
        initial = self.h.clone()
        traj = []
        for k in range(T):
            obs = f.obs()
            s = f.state(obs)
            mu, self.h = self.actor(obs[None], self.h)
            noise = torch.randn_like(mu[0])
            sample = mu[0] + self.sd * noise
            target = w.base + f.scale * sample
            if k == 0 and self.i % CHUNKS == 1:
                f.external[:, 1, :2].copy_(self.push)
            if k == 3:
                f.external.zero_()
            r, ok = f.advance(torch.where(self.lag, self.prev, target))
            self.prev = target
            traj.append(
                (s, sample, -0.5 * noise.square().sum(-1), r, ok, (w.flags[:, 0] > 0))
            )
        w.check()
        assert w.vel.abs().max() < 1000 and (w.pos[:, 2] > -0.4).all(), (
            "invalid dynamics"
        )
        s, act, lp, rewards, ok, contact = map(torch.stack, zip(*traj))
        values = self.critic(torch.cat((s, f.state(f.obs())[None]), 0)).squeeze(-1)
        # Time limits bootstrap the last physical state; no boundary cuts a sequence.
        delta = rewards + 0.99 * values[1:] - values[:-1]
        adv = delta.clone()
        for k in range(T - 2, -1, -1):
            adv[k].add_(adv[k + 1], alpha=0.99 * 0.95)
        targets = adv + values[:-1]
        adv = ((adv - adv.mean()) / (adv.std() + 1e-6)).clamp(-4, 4)
        assert all(t.isfinite().all() for t in (s, act, rewards, adv, targets))
        self.exposure.scatter_add_(0, f.terrain, torch.full_like(f.terrain, T))
        self.down += int((f.pose > 0).sum()) * T
        return (
            initial,
            s,
            act,
            lp,
            adv,
            targets,
            [float(x.float().mean()) for x in (rewards, ok, contact)],
        )

    def step(self):
        h, s, a, old, adv, targets, stats = self.roll()
        divergences = []
        for epoch in range(EPOCHS):
            for idx in torch.randperm(self.n, device="cuda").split(LANES):
                batch = s[:, idx]
                mu, _ = self.actor(batch[:, :, :100], h[:, idx].contiguous())
                logp = -0.5 * ((a[:, idx] - mu) / self.sd).square().sum(-1)
                d = logp - old[:, idx]
                ratio = d.exp()
                if not divergences:
                    assert (ratio - 1).abs().max() < 0.002, "on-policy mismatch"
                divergences.append((ratio.detach() - 1 - d.detach()).mean())
                v = self.critic(batch).squeeze(-1)
                weight = adv[:, idx]
                loss = (
                    -torch.minimum(
                        ratio * weight, ratio.clamp(0.8, 1.2) * weight
                    ).mean()
                    + 0.5 * (v - targets[:, idx]).square().mean()
                    + 5 * (mu.abs() - 1).relu().square().mean()
                )
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                for model in (self.actor, self.critic):
                    nn.utils.clip_grad_norm_(
                        model.parameters(), 1.0, error_if_nonfinite=True
                    )
                self.opt.step()
        self.i += 1
        return dict(
            update=self.i,
            transitions=self.i * T * self.n,
            reward=stats[0],
            upright_fraction=stats[1],
            contact_fraction=stats[2],
            kl=float(torch.stack(divergences).mean()),
        )

    def checkpoint(self, tag):
        assert self.i % CHUNKS == 0 and int(self.exposure.sum()) == self.i * T * self.n
        assert all(
            int(v["step"]) == self.i * EPOCHS * (self.n // LANES)
            for v in self.opt.state.values()
        )
        return dict(
            tag=tag,
            actor=self.actor.state_dict(),
            critic=self.critic.state_dict(),
            opt=self.opt.state_dict(),
            i=self.i,
            steps=self.i * T * self.n,
            rng=torch.cuda.get_rng_state(),
            exposure=self.exposure.cpu(),
            down=self.down,
        )

    def restore(self, ck, tag):
        assert tag == ck["tag"]
        self.actor.load_state_dict(ck["actor"])
        self.critic.load_state_dict(ck["critic"])
        self.opt.load_state_dict(ck["opt"])
        self.i = ck["i"]
        self.exposure.copy_(ck["exposure"])
        self.down = ck["down"]
        torch.cuda.set_rng_state(ck["rng"])
        self.checkpoint(tag)


def run(args):
    assert args.worlds % LANES == 0 and args.updates % CHUNKS == 0 and args.updates > 0
    out = ROOT / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
    files = (
        [Path(__file__), XML]
        + [
            ROOT / "gpu" / p
            for p in (
                "field.py",
                "plant.py",
                "kernels.py",
                "command_net.py",
                "setup_gpu.py",
            )
        ]
        + [ROOT / "data/reset.npy"]
    )
    tag = dict(
        mode=args.mode,
        worlds=args.worlds,
        seed=SEED,
        files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    )
    trainer = Train(args.worlds, args.mode)
    path = out / "resume.pt"
    if path.exists():
        trainer.restore(torch.load(path, map_location="cpu", weights_only=True), tag)
    else:
        save(out / "initial.pt", trainer.actor.state_dict())
    start = trainer.i
    t = time.monotonic()
    print("START", tag["mode"], start, "goal", args.updates, flush=True)
    while trainer.i < args.updates:
        stats = trainer.step()
        stats["sps"] = round(
            (trainer.i - start) * T * args.worlds / (time.monotonic() - t)
        )
        if trainer.i % CHUNKS == 0:
            ck = trainer.checkpoint(tag)
            save(path, ck)
            save(out / f"actor-{trainer.i:04d}.pt", ck["actor"])
            stats.update(
                committed=ck["steps"], terrain=ck["exposure"].tolist(), down=ck["down"]
            )
        print(json.dumps(stats), flush=True)
    assert trainer.i == args.updates


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--mode", choices=["mixed", "flat"], required=True)
    parser.add_argument("--updates", type=int, default=32)
    parser.add_argument("--worlds", type=int, default=1536)
    run(parser.parse_args())
