"""Bridge kinematic pretraining to contact physics using recorded actions, not a second actor."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from command_net import local_motion, up_vector
from command_train import save
from curriculum import reward
from field import Field, ft
from one import ROOT, One

TRACE = ROOT.parent / "experiments/sense-225.npz"
INIT = ROOT / "runs/one-data/init.pt"


@torch.no_grad()
def replay(f, net, cmds, round_id):
    w = f.w
    n = w.n
    ix = torch.arange(n, device="cuda")
    walk = ix % 2 == 0
    clean = ix < 4
    f.reset(ix * 0, ix * 0)
    f.cmd.zero_()
    f.cmd[walk, 0] = 0.1
    h = w.pos.new_zeros(1, n, 64)
    J = []
    live = w.all.clone()
    motion = f.cmd * 0
    length = len(cmds)
    cut = torch.randint(8, length, (n,), device="cuda")
    cut = torch.where((ix % 6 < 2) | (round_id == 0), length, cut)
    cut = torch.where((ix % 6 >= 4) | (ix < 2), 0, cut)
    # Always include both replay and full closed-loop controls.
    cut[2:4] = length
    onset = torch.randint(12, 80, (n,), device="cuda")
    force = (torch.rand(n, 2, device="cuda") - 0.5) * 0.16
    force[clean] = 0
    f.friction[:, [0, *f.pads], 0] = torch.where(
        clean, 0.83, 0.77 + 0.12 * torch.rand(n, device="cuda")
    )[:, None]
    for t, cmd in enumerate(cmds):
        f.external[:, 1, :2] = force * ((t >= onset) & (t < onset + 3))[:, None]
        x = f.obs()
        y, h = net(x[None], h)
        target = torch.where(walk[:, None], cmd, w.base)
        action = torch.where(
            (t < cut)[:, None], target, w.base + y[0, :, :20].clamp(-1, 1) * f.scale
        )
        w.tick(action)
        z = w.pos[:, 2]
        up = up_vector(w.pos[:, 3:7])[:, 2]
        ok = (z > 0.143) & (up > 0.77) & (w.flags[:, 1] == 0)
        live &= ok
        motion.lerp_(local_motion(w.pos[:, 3:7], w.vel), 0.085)
        J.append(
            (
                x,
                ((target - w.base) / f.scale).clamp(-1, 1),
                live.clone(),
                z.clone(),
                up,
                w.flags.clone(),
                motion.clone(),
                w.pos[:, :2].clone(),
                w.cmd.clone(),
                f.pos[:, f.pads].clone(),
                w.contacts[:, 7].clone(),
            )
        )
    w.check()
    x, y, valid, z, up, flags, motion, xy, motor, pos, trunk = map(torch.stack, zip(*J))
    assert x.isfinite().all()
    return x, y, valid, (z, up, flags, motion, xy, motor, pos, trunk)


@torch.no_grad()
def audit(f, data, valid):
    z, up, flags, motion, xy, motor, pos, trunk = data
    load = flags[:, :, 2:]
    total = load.sum(-1)
    contact = load.unflatten(-1, (2, 2)).sum(-1) > 0.15
    ok = (z > 0.143) & (up > 0.77) & (flags[:, :, 1] == 0)
    standing = ok & contact.any(-1)
    slip = (
        (pos.diff(dim=0, prepend=pos[:1]).norm(dim=-1) * 50).clamp_max(0.6) * load
    ).sum(-1) / total.clamp_min(0.5)
    delta = motor.diff(dim=0, prepend=f.w.base.expand(1, f.n, -1)).square().mean(-1)
    potential = (z / 0.18).clamp(0, 1) + up * 0.5
    rise = potential.diff(dim=0, prepend=potential.new_full((1, f.n), 1.5))
    air = torch.zeros_like(contact[0], dtype=torch.int)
    flew = contact[0] & False
    side = air[:, 0] - 1
    streak = side + 1
    down = side > 0
    events = []
    for c, p, s, o in zip(contact, pos, standing, ok):
        air = torch.where(c, 0, air + 1)
        swing = (air >= 4) & (p[:, :, 2].reshape(f.n, 2, 2).amin(-1) > 0.004)
        flew |= swing
        land = flew & c
        flew &= ~c
        which = land.int().argmax(1)
        transfer = land.any(1) & (which != side)
        side = torch.where(land.any(1), which, side)
        down |= ~o
        streak = torch.where(s, streak + 1, 0)
        recovered = down & (streak == 35)
        down &= ~recovered
        events.append((transfer, swing.any(1), recovered))
    transfer, swing, recovered = map(torch.stack, zip(*events))
    units = z.new_tensor([0.105, 0.075, 0.46])
    hit = flags[:, :, 0] > 0
    impact = (total - 13).relu()
    for speed in [0.0, 0.10]:
        req = torch.zeros_like(motion)
        req[:, :, 0] = speed
        track = (-((motion - req) / units).square().sum(-1)).exp()
        travel = ((motion / units) * (req / units)).sum(-1).clamp(-1, 1)
        old = (
            0.25 * potential
            + 3 * rise
            + ok * (0.45 + 1.8 * track + 0.4 * travel)
            + standing * (0.4 + (speed > 0) * (transfer * 4.0 + 0.3 * swing))
            + 6 * recovered
            - 0.22 * (trunk > 0)
            - 0.1 * hit
            - 3 * slip
            - 4 * delta
            - 0.012 * impact
        )
        new = reward(
            req,
            motion,
            z,
            up,
            total,
            flags[:, :, 1] > 0,
            trunk > 0,
            slip,
            transfer,
            rise,
            delta,
            motion[:, :, 2].abs(),
            impact,
            xy.norm(dim=-1),
            hit,
        )
        for name, val in [("original", old), ("proposed", new)]:
            for t in [32, 65, len(z)]:
                ret = (
                    val[:t, :4] * 0.99 ** torch.arange(t, device="cuda")[:, None]
                ).sum(0)
                print(
                    "audit",
                    speed,
                    name,
                    t,
                    "free-walk, free-idle, replay-walk, hold",
                    ret.tolist(),
                    flush=True,
                )
    print(
        "first loss of support",
        valid[:, :4].sum(0).tolist(),
        "final x",
        xy[-1, :4, 0].tolist(),
        "transfers",
        (valid & transfer)[:, :4].sum(0).tolist(),
        flush=True,
    )


def main(a):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(55239)
    folder = ROOT / "runs" / a.name
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert not (folder / "bridge.pt").exists()
    net = One().cuda()
    net.load_state_dict(torch.load(INIT, map_location="cpu", weights_only=True))
    f = Field(192, rows=288)
    w = f.w
    with np.load(TRACE) as z:
        assert (z["z"][:, 22] == 0).all() and z["q"][-1, 0] > 0.3
        cmds = ft(z["cmd"])
    opt = torch.optim.AdamW(net.parameters(), lr=0.00032, fused=True)
    bank = []
    records = []
    for k in range(a.rounds + 1):
        x, y, mask, data = replay(f, net, cmds, k)
        ticks = mask.sum(0)
        dx = data[4][-1, :, 0]
        if not k:
            audit(f, data, mask)
        ix = torch.arange(w.n, device="cuda")
        free = ix % 6 >= 4
        record = dict(
            round=k,
            clean=ticks[:4].tolist(),
            x=dx[:4].tolist(),
            walk=int((free & (ix % 2 == 0) & mask[-1] & (dx > 0.22)).sum()),
            idle=int((free & (ix % 2 == 1) & mask[-1] & (dx.abs() < 0.025)).sum()),
        )
        records.append(record)
        print(json.dumps(record), flush=True)
        if k == a.rounds:
            break
        # Only labels from intact replay prefixes, never imitate the tail of a fall.
        mask &= ix[None, :] >= 2
        bank.append((x, y, mask))
        net.train()
        for i in range(230 if not k else 100):
            x, y, mask = bank[k if i % 2 == 0 else i % len(bank)]
            j = torch.randint(w.n, (32,), device="cuda")
            b = x[:, j]
            pred, _ = net(b, b.new_zeros(1, len(j), 64))
            valid = mask[:, j]
            loss = (
                ((pred[:, :, :20] - y[:, j]).square().mean(-1)) * valid
            ).sum() / valid.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
        save(folder / f"rehearsal-{k + 1}.pt", net.state_dict())
    (folder / "bridge.json").write_text(
        json.dumps(
            dict(
                records=records,
                sha={
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [TRACE, INIT, Path(__file__)]
                },
            ),
            indent=2,
        )
    )
    save(folder / "bridge.pt", net.state_dict())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="ladder")
    p.add_argument("--rounds", type=int, default=4)
    main(p.parse_args())
