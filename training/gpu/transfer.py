"""Bounded teacher-to-command transfer: one practiced forward skill + learned idle."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from command_net import Actor
from command_train import ROOT, save
from field import Field, ft

N = 384
BASE = ROOT / "runs/field-mixed/actor-0064.pt"
SOURCE = ROOT.parent / "models/sense-225.pt"
OUT = ROOT / "runs/transfer-01"


@torch.no_grad()
def collect(f, teacher, idler, student, request, iteration):
    w = f.w
    lane = torch.arange(N, device="cuda")
    walk = lane % 5 != 4
    terrain = torch.where(lane % 3 == 0, torch.randint(1, 4, (N,), device="cuda"), 0)
    f.reset(torch.zeros_like(lane), terrain, 0.4)
    f.cmd.zero_()
    f.cmd[:, 0] = walk.float() * 0.1
    h = torch.zeros(1, N, 96, device="cuda")
    idle_h = h.clone()
    memory = torch.zeros(N, 64, device="cuda")
    # Vary the teacher handoff time. Pure student lanes reveal distribution drift.
    cut = torch.randint(0, 201, (N,), device="cuda")
    cut[lane % 4 == 0] = 0
    cut[lane % 4 == 1] = 201
    if not iteration:
        cut.fill_(201)
    valid = torch.ones_like(walk)
    items = []
    for i, frame in enumerate(request):
        x = f.obs()
        s = torch.cat(
            [
                x[:, :80],
                w.imu[:, 1:4] * 8,
                x[:, 83:86],
                (w.imu[:, 7:10] - w.gravity) * 0.07,
                x[:, 89:97],
                w.zero,
            ],
            1,
        ).clamp(-5, 5)
        target, memory = teacher(
            frame[:184].expand(N, -1), s, frame[184:].expand(N, -1), memory
        )
        idle, idle_h = idler(x[None], idle_h)
        y = torch.where(walk[:, None], (target - w.base) / f.scale, idle[0])
        pred, h = student(x[None], h)
        items.append((x, y, valid))
        action = torch.where((i < cut)[:, None], y, pred[0])
        noise = torch.randn_like(action) * 0.008 * (lane % 4 != 0)[:, None]
        _, up = f.advance(w.base + f.scale * (action + noise))
        valid = valid & up
    w.check()
    x, y, mask = map(torch.stack, zip(*items))
    assert x.isfinite().all() and y.isfinite().all()
    print(
        "collect",
        iteration,
        "valid",
        int(mask.sum()),
        "student upright",
        int((valid & walk & (cut == 0)).sum()),
        "student forward mm",
        float(w.pos[0, 0] * 1000),
        flush=True,
    )
    return x, y, mask


def train():
    OUT.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(5538)
    f = Field(N)
    teacher = torch.jit.load(str(SOURCE), map_location="cuda").eval()
    student = Actor().cuda()
    student.load_state_dict(torch.load(BASE, map_location="cuda", weights_only=True))
    idler = Actor().cuda()
    idler.load_state_dict(student.state_dict())
    idler.eval()
    with np.load(ROOT.parent / "simulation/request.npz") as data:
        request = ft(data["motion"])
    provenance = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [BASE, SOURCE, Path(__file__), ROOT.parent / "simulation/request.npz"]
    }
    (OUT / "source.json").write_text(json.dumps(provenance, indent=2))
    opt = torch.optim.Adam(student.parameters(), lr=0.002, fused=True)
    bank = []
    for i in range(6):
        bank.append(collect(f, teacher, idler, student, request, i))
        for group in opt.param_groups:
            group["lr"] = [0.002, 0.001, 0.0007, 0.0005, 0.0004, 0.00025][i]
        for j in range(520 if not i else 240):
            x, y, m = bank[i if j % 2 == 0 else (j // 2) % (i + 1)]
            ix = torch.randint(N, (48,), device="cuda")
            valid = m[:, ix]
            pred, _ = student(x[:, ix], torch.zeros(1, 48, 96, device="cuda"))
            cost = (pred - y[:, ix]).square().mean(-1)
            loss = (cost * valid).sum() / valid.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                student.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
        print("round", i + 1, "rmse", float(loss.detach().sqrt()), flush=True)
        save(OUT / f"actor-{i + 1:04d}.pt", student.state_dict())
    save(
        OUT / "final.pt",
        dict(actor=student.state_dict(), opt=opt.state_dict(), source=provenance),
    )


if __name__ == "__main__":
    train()
