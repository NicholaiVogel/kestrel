"""Continuous command PPO. One model and optimizer. Falls are observations, never resets."""

import argparse
import fcntl
import hashlib
import json
import time
from pathlib import Path

import torch
from command_net import local_motion, up_vector
from command_train import save
from curriculum import advance, gate, reward, schedule
from field import XML, Field
from one import ROOT, One
from one_bank import Motion

T = 32
H = 8 * T
DATA = ROOT / "runs/one-data"


def conditions(f, level, stage):
    """All draws and schedules stay on device. No schedule or fault flags enter the policy."""
    w = f.w
    n = f.n
    dev = w.pos.device

    def r(*size):
        return torch.rand(*size, device=dev)

    def k(high, *size):
        return torch.randint(high, size, device=dev)

    i = torch.arange(n, device=dev)
    t = torch.arange(H, device=dev)[:, None]
    j = torch.arange(20, device=dev)
    # Always include clean anchors, fallen starts, flights and overlapping stressors.
    u = r(n)
    stress, floor, steady = schedule(stage, n, H, dev)
    if len(f.pads) < 4:
        stress.fill_(True)
    down = (stress & (u > 0.70) & (u < 0.91)) | floor
    drop = stress & (u >= 0.91)
    pose = down * (1 + k(4, n))
    terrain = stress * k(4, n)
    f.reset(pose, terrain, level * 2)
    w.pos[:, 2] += drop * (0.02 + r(n) * (0.04 + 0.27 * level))
    w.vel[:, :6] += (
        (r(n, 6) * 2 - 1) * drop[:, None] * w.pos.new_tensor([1, 1, 1, 7, 7, 7]) * level
    )
    w.temp.copy_(stress[:, None] * r(n, 20) * (0.1 + 0.37 * level))
    # Independent signed inputs. Include diagonal, pivot, reverse, idle, analog, sprint, spam and release.
    axes = w.pos.new_tensor(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1], [0, 0, 0]]
    )
    tri = w.pos.new_tensor([1, 3, 9], dtype=torch.long)
    code = k(27, 34, n)
    code[0] = i % 27
    buttons = (code[..., None] // tri) % 3 - 1
    axis = axes[k(7, n)]
    mode = r(n)
    hold = torch.where(mode < 0.15, 8 + k(5, n), 35 + k(95, n))
    choice = torch.where(mode > 0.52, 0, t // hold)
    cmd = buttons[choice, i].float()
    cmd = torch.where((mode > 0.7)[None, :, None], axis[None], cmd)
    cmd = torch.where(down[None, :, None] & (t < 96)[..., None], 0.0, cmd)
    speed = torch.where(r(n) < 0.12, 2.2, 1.0)
    cmd *= w.pos.new_tensor([0.10, 0.065, 0.42])
    cmd[:, :, :2] *= speed[None, :, None]
    cmd *= torch.where((r(n) < 0.28)[:, None], 0.32 + 0.9 * r(n, 3), 1.0)
    # Pulse, gust, torque disturbance and upward shock. Impulses span three 20ms control ticks.
    at = 25 + k(145, n)
    pulse = (t >= at) & (t < at + 3)
    shock = (r(n) < 0.12) & stress
    force = (
        (r(n, 6) * 2 - 1)
        * w.pos.new_tensor([1.1, 1.1, 0.45, 0.035, 0.035, 0.035])
        * level
    )
    force[:, :3] *= 1 + 8 * shock[:, None]
    force[:, 2] = torch.where(shock, level * (14 + 15 * r(n)), force[:, 2])
    force = pulse[..., None] * force[None]
    force[:, :, :2] += 0.13 * level * torch.sin(t[..., None] * 0.079 + r(n, 2) * 6.28)
    force *= stress[None, :, None]
    ice = stress & (r(n) < 0.32)
    patch = (t >= at) & (t < at + 25 + k(76, n))
    grip = torch.where(
        patch & ice, 0.83 - level * (0.48 + 0.335 * r(n)), f.mu.clamp(0.1, 1.4)
    )
    # Failures drawn independently of direction, current contact or other perturbations.
    port = k(20, n)
    other = (port + 1 + k(19, n)) % 20
    kind = k(6, n)
    single = j == port[:, None]
    both = single | (j == other[:, None])
    group = torch.where(
        port[:, None] < 12,
        j // 6 == port[:, None] // 6,
        (j - 12) // 3 == (port[:, None] - 12) // 3,
    ) & (j < 18)
    targets = torch.where(
        (kind == 1)[:, None],
        both,
        torch.where((kind == 2)[:, None], group | single, single),
    )
    start = k(145, n) + 20
    age = t - start
    dur = 2 + k(5 + int(12 * level), n)
    on = (
        (age >= 0)
        & ((age < dur) | (kind == 3) | ((kind == 4) & (age >= 38) & (age < 38 + dur)))
        & stress
        & (r(n) < 0.3 + 0.39 * level)
    )
    power = torch.where((kind == 5)[:, None], 0.12 + 0.5 * r(n, 1), 0.0)
    power = torch.where(on[..., None] & targets[None], power[None], 1.0)
    cmd = torch.where(stress[None, :, None], cmd, steady)
    # A little adversity throughout, but never drown out the task being learned.
    force[:, :, 1] += pulse * (~stress) * (0.035 + 0.018 * stage) * (2 * r(n) - 1)
    return cmd, force, grip, power


class Train:
    def __init__(self, n, bridge):
        self.model = One().cuda()
        self.model.load_state_dict(
            torch.load(bridge, map_location="cpu", weights_only=True)
        )
        self.stage = 0
        self.opt = torch.optim.Adam(self.model.parameters(), lr=6e-6, fused=True)
        self.bank = Motion()
        self.n = n
        self.total = 0
        self.episode = 0
        self.updates = 0
        self.hist = torch.zeros(27, device="cuda", dtype=torch.long)
        self.count = self.hist.new_zeros(10)

    @torch.no_grad()
    def roll(self, f, start):
        w = f.w
        cmd, forces, grip, power = self.env
        traj = []
        h0 = self.h
        ids = self.ids
        mode = self.sd
        noise = torch.randn(T, f.n, 20, device="cuda")
        for t in range(start, start + T):
            f.cmd = cmd[t]
            f.external[:, 1] = forces[t]
            f.friction[:, ids, 0] = grip[t, :, None]
            w.availability.copy_(power[t])
            x = f.obs()
            pred, self.h = self.model(x[None], self.h)
            out = pred[0]
            eps = noise[t - start]
            a = out[:, :20] + mode * eps
            before = w.cmd.clone()
            w.tick(w.base + f.scale * a.clamp(-1, 1))
            delta = w.cmd - before
            pos = f.pos[:, self.feet, :]
            load = w.flags[:, 2:6].index_select(1, self.live)
            foot = load.view(f.n, -1, 2).sum(2)
            contact = foot > 0.15
            slip = (((pos - self.last).norm(dim=2) * 50).clamp_max(0.6) * load).sum(
                1
            ) / load.sum(1).clamp_min(0.5)
            self.last = pos
            if t == 0:
                slip.zero_()
            # Reward actual foot clearance followed by transfer. No clock, desired foot or command correction.
            self.air = torch.where(contact, 0, self.air + 1)
            height = (pos * f.normal[:, None]).sum(-1).reshape(f.n, -1, 2).amin(-1)
            swing = (self.air >= 4) & (height > 0.004)
            self.flew |= swing
            land = self.flew & contact
            self.flew &= ~contact
            which = land.int().argmax(1)
            transfer = land.any(1) & (which != self.side)
            self.side = torch.where(land.any(1), which, self.side)
            self.motion.lerp_(local_motion(w.pos[:, 3:7], w.vel), 0.085)
            z = (w.pos[:, :3] * f.normal).sum(1)
            up = up_vector(w.pos[:, 3:7])[:, 2]
            hand = w.contacts[:, 6] > 0
            trunk = w.contacts[:, 7] > 0
            moving = f.cmd.abs().sum(1) > 0.005
            upright = (z > 0.143) & (up > 0.77) & (w.flags[:, 1] == 0)
            standing = upright & contact.any(1)
            self.down |= ~upright
            self.streak = torch.where(standing, self.streak + 1, 0)
            recovered = self.down & (self.streak == 35)
            self.down &= ~recovered
            potential = (z / 0.18).clamp(0, 1) + up * 0.5
            rise = potential - self.potential
            self.potential = potential
            moving_again = moving | self.was_moving
            self.stop_xy = torch.where(
                moving_again[:, None], w.pos[:, :2], self.stop_xy
            )
            self.was_moving = moving
            rewards = reward(
                f.cmd,
                self.motion,
                z,
                up,
                load.sum(1),
                w.flags[:, 1] > 0,
                trunk,
                slip,
                transfer,
                rise,
                delta.square().mean(1),
                self.motion[:, 2].abs(),
                (load.sum(1) - 13).relu(),
                (w.pos[:, :2] - self.stop_xy).norm(dim=1),
                w.flags[:, 0] > 0,
            )
            bad = (
                (w.over != 0)
                | (~w.pos.isfinite().all(1))
                | (~w.vel.isfinite().all(1))
                | (w.vel.abs().amax(1) > 900)
            )
            stats = torch.stack(
                [
                    upright,
                    self.down,
                    hand,
                    recovered,
                    transfer & moving,
                    (power[t] == 0).any(1),
                    grip[t] < 0.25,
                    forces[
                        t,
                        :,
                    ].norm(dim=1)
                    > 4,
                    f.rough,
                    f.slope.abs() > 0.001,
                ],
                1,
            )
            traj.append(
                (
                    x,
                    a,
                    -0.5 * eps.square().sum(1),
                    rewards * 0.03,
                    out[:, 20],
                    bad,
                    stats,
                )
            )
        x, a, old, r, v, bad, stats = map(torch.stack, zip(*traj))
        broken = bad.any(0)
        if broken.any():
            print(
                "physics diagnostic",
                start,
                int(broken.sum()),
                int(w.over.sum()),
                float(w.vel.abs().max()),
                w.i[broken][:8].tolist(),
                f.pose[broken][:8].tolist(),
                flush=True,
            )
            assert int(broken.sum()) <= f.n // 50
            self.broken |= broken
            w.over.zero_()
            w.set(torch.full_like(w.i, -1), broken)
            self.h[:, broken] = 0
        valid = ~self.broken
        assert valid.sum() > 0.96 * f.n
        h0 = h0[:, valid].contiguous()
        x, a, old, r, v, stats = [z[:, valid] for z in (x, a, old, r, v, stats)]
        w.check()
        f.cmd = cmd[min(start + T, H - 1)]
        next_v = self.model(f.obs()[None], self.h)[0][0, valid, 20]
        adv = r + 0.99 * torch.cat((v[1:], next_v[None])) - v
        for i in range(T - 2, -1, -1):
            adv[i].add_(adv[i + 1], alpha=0.99 * 0.95)
        target = adv + v
        adv = ((adv - adv.mean()) / (adv.std() + 1e-6)).clamp(-5, 5)
        assert torch.isfinite(adv).all()
        self.count += stats.sum((0, 1))
        code = (
            ((cmd[start : start + T, valid].sign().long() + 1) * self.tri)
            .sum(-1)
            .flatten()
        )
        self.hist.scatter_add_(0, code, torch.ones_like(code))
        return h0, x, a, old, adv, target

    def step(self, f, start):
        h, x, a, old, adv, target = self.roll(f, start)
        div = []
        for _ in range(2):
            for j in torch.randperm(x.shape[1], device="cuda").chunk(f.n // 256):
                y = self.model(x[:, j], h[:, j].contiguous())[0]
                mu = y[:, :, :20]
                d = -0.5 * ((a[:, j] - mu) / self.sd).square().sum(-1) - old[:, j]
                ratio = d.exp()
                weight = adv[:, j]
                if not div:
                    assert (ratio - 1).abs().max() < 0.002, (
                        "on-policy mismatch",
                        float((ratio - 1).abs().max()),
                    )
                div.append((ratio.detach() - 1 - d.detach()).mean())
                loss = (
                    -torch.minimum(
                        ratio * weight, ratio.clamp(0.8, 1.2) * weight
                    ).mean()
                    + 0.25 * (y[:, :, 20] - target[:, j]).square().mean()
                    + 0.1 * (mu.abs() - 1).relu().square().mean()
                )
                # Rehearse human motions without another model or any teacher actions in the loop.
                bx, by = self.bank.batch(self.bank.sample(16))
                out = self.model(bx, bx.new_zeros(1, 16, 64))[0]
                loss += 0.16 * (out[:, :, :20] - by).square().mean()
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 0.7, error_if_nonfinite=True
                )
                self.opt.step()
                self.updates += 1
        self.total += x.shape[1] * T
        return torch.stack(div).mean()

    def run(self, f):
        w = f.w
        # The full batch still contains failures, launches, ground starts and mixed inputs.
        self.sd = (0.021, 0.025, 0.032, 0.036, 0.04, 0.04)[self.stage]
        self.env = conditions(f, 1.0, self.stage)
        self.stop_xy = w.pos[:, :2].clone()
        self.was_moving = torch.zeros_like(w.all)
        self.h = w.pos.new_zeros(1, f.n, 64)
        self.motion = torch.zeros_like(f.cmd)
        self.last = f.pos[:, f.pads]
        self.feet = w.i.new_tensor(f.pads)
        self.ids = w.i.new_tensor([0, 1, 2, 3] + f.pads)
        self.live = (
            (w.present[:12].reshape(2, 6)[:, 0] > 0)
            .repeat_interleave(2)
            .nonzero()
            .flatten()
        )
        self.air = w.i.new_zeros(f.n, len(f.pads) // 2)
        self.flew = self.air.bool()
        self.side = torch.full_like(w.i, -1)
        self.streak = torch.zeros_like(w.i)
        self.broken = torch.zeros_like(w.all)
        self.down = f.pose != 0
        self.tri = w.i.new_tensor([1, 3, 9])
        self.potential = ((w.pos[:, :3] * f.normal).sum(1) / 0.18).clamp(
            0, 1
        ) + 0.5 * up_vector(w.pos[:, 3:7])[:, 2]
        kl = []
        for start in range(0, H, T):
            kl.append(self.step(f, start))
        self.episode += 1
        return float(torch.stack(kl).mean())


def main(a):
    torch.manual_seed(819317)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    out = ROOT / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    paths = [
        XML,
        ROOT / "data/reset.npy",
        ROOT / "sim/tied.py",
        a.bridge,
        DATA / "human.npz",
    ] + [
        ROOT / "gpu" / (k + ".py")
        for k in [
            "one",
            "one_bank",
            "one_train",
            "curriculum",
            "command_net",
            "field",
            "kernels",
            "plant",
            "setup_gpu",
        ]
    ]
    tag = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    tag["worlds"] = a.worlds
    assert a.worlds % 256 == 0
    r = Train(a.worlds, a.bridge)
    resume = out / "resume.pt"
    if resume.exists():
        ck = torch.load(resume, map_location="cpu", weights_only=True)
        assert ck["tag"] == tag
        r.model.load_state_dict(ck["model"])
        r.opt.load_state_dict(ck["opt"])
        r.count.copy_(ck["count"])
        r.hist.copy_(ck["hist"])
        r.stage = ck["stage"]
        r.total = ck["total"]
        r.episode = ck["episode"]
        r.updates = ck["updates"]
        assert all(int(x["step"]) == r.updates for x in r.opt.state.values())
        assert int(r.hist.sum()) == r.total
        print("restored", r.episode, r.total, r.updates, flush=True)
    fields = {}
    probe = Field(144, rows=288)

    def qualify():
        torch.cuda.manual_seed(411703)
        rates, detail = gate(r.model, probe)
        old = r.stage
        r.stage = advance(old, rates)
        print(
            json.dumps(dict(gate=r.episode, before=old, after=r.stage, rates=detail)),
            flush=True,
        )
        return detail

    if not r.episode:
        save(out / "initial.pt", r.model.state_dict())
        qualify()
    initial = r.episode
    while r.total < a.steps and r.episode < initial + a.slice:
        # True limb deletion uses a different physical topology, not a different policy.
        side = {6: "R", 13: "L"}.get(r.episode % 16) if r.stage >= 3 else None
        n = 512 if side else a.worlds
        if side not in fields:
            fields[side] = Field(n, side, rows=288)
        f = fields[side]
        torch.cuda.manual_seed(1919381 + r.episode)
        torch.cuda.synchronize()
        begin = time.monotonic()
        prev = r.count.clone()
        before = r.total
        kl = r.run(f)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - begin
        free = torch.cuda.mem_get_info()[0] // 2**20
        assert free > 12288 and int(r.hist.sum()) == r.total and abs(kl) < 0.25, (
            free,
            kl,
        )
        stage = r.stage
        rates = qualify() if r.episode % 4 == 0 else None
        ck = dict(
            stage=r.stage,
            tag=tag,
            total=r.total,
            episode=r.episode,
            model=r.model.state_dict(),
            opt=r.opt.state_dict(),
            count=r.count.cpu(),
            hist=r.hist.cpu(),
            updates=r.updates,
        )
        row = dict(
            stage=stage,
            gate=rates,
            next_stage=r.stage,
            episode=r.episode,
            total=r.total,
            missing=side,
            active=r.total - before,
            sps=round((r.total - before) / elapsed),
            kl=round(kl, 6),
            counts=(r.count - prev).tolist(),
            updates=r.updates,
            free=free,
            cmd_min=int(r.hist.min()),
        )
        save(resume, ck)
        save(out / f"actor-{r.episode:04d}.pt", ck["model"])
        print(json.dumps(row), flush=True)
        with (out / "run.jsonl").open("a") as fp:
            print(json.dumps(row), file=fp)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=225_000_000)
    p.add_argument("--worlds", type=int, default=2304)
    p.add_argument("--name", default="ladder")
    p.add_argument("--bridge", type=Path, default=ROOT / "runs/ladder/bridge.pt")
    p.add_argument("--slice", type=int, default=16)
    main(p.parse_args())