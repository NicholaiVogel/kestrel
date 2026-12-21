"""Deterministic, closed-loop six-second probes. Never use train-time returns as success."""

import argparse
import json
from pathlib import Path

import torch
from arc_net import restore as decode
from command_net import heading, waypoint
from field import Field, ft
from one import One

CASES = [
    "idle",
    "forward",
    "back",
    "left",
    "right",
    "ccw",
    "cw",
    "waypoint",
    "face_down",
    "back_down",
    "side_a",
    "side_b",
]
REQUESTS = [
    [0, 0, 0],
    [0.10, 0, 0],
    [-0.08, 0, 0],
    [0, 0.06, 0],
    [0, -0.06, 0],
    [0, 0, 0.6],
    [0, 0, -0.6],
] + [[0, 0, 0]] * 5
ROOT = Path(__file__).resolve().parents[1] / "runs"


@torch.no_grad()
def evaluate(f, model):
    torch.manual_seed(84211)
    w = f.w
    ix = torch.arange(w.n, device="cuda")
    case = ix % len(CASES)
    terrain = (ix // len(CASES)) % 4
    pose = (case - 7).clamp_min(0)
    f.reset(pose, terrain)
    f.cmd = ft(REQUESTS)[case]
    # The same unseen perturbations for every checkpoint. The first set is unperturbed.
    force = (torch.rand(w.n, 2, device="cuda") * 2 - 1) * 0.5 * (ix[:, None] >= 48)
    goal = ft([[0.25, 0.09]])
    h = torch.zeros(1, w.n, 64 if isinstance(model, One) else 96, device="cuda")
    history = []
    for t in range(300):
        if t == 75:
            f.external[:, 1, :2].copy_(force)
        if t == 78:
            f.external.zero_()
        f.cmd = torch.where(
            (case == 7)[:, None], waypoint(goal - w.pos[:, :2], w.pos[:, 3:7]), f.cmd
        )
        mu, h = model(f.obs()[None], h)
        _, ok = f.advance(w.base + mu[0, :, :20] * f.scale)
        history.append(
            torch.stack(
                [
                    ok.float(),
                    w.pos[:, 0],
                    w.pos[:, 1],
                    heading(w.pos[:, 3:7]),
                    (w.flags[:, 0] > 0).float(),
                    (goal - w.pos[:, :2]).norm(dim=1),
                    *w.flags[:, 2:].view(-1, 2, 2).sum(-1).unbind(1),
                ],
                1,
            )
        )
    w.check()
    data = torch.stack(history)
    assert data.isfinite().all()
    alive = data[:, :, 0].bool().all(0)
    stable = data[-50:, :, 0].bool().all(0)
    dx = data[-1, :, 1]
    dy = data[-1, :, 2]
    yaw = data[:, :, 3].diff(dim=0)
    yaw = torch.atan2(yaw.sin(), yaw.cos()).sum(0)
    travel = torch.stack([dx, dy, yaw], 1)
    req = ft(REQUESTS)[case]
    fraction = (travel * req).sum(1) / (req.square().sum(1) * 6).clamp_min(1e-8)
    # Require a real change of support for translation; no credit for sliding or just leaning.
    unloaded = (data[10:, :, 6:] < 0.05).unfold(0, 5, 1).all(-1).any(0).all(1)
    success = alive & (fraction >= 0.5) & (fraction <= 1.5) & ((case >= 5) | unloaded)
    success[case == 0] = (
        alive & (data[:, :, 1:3].norm(dim=2).amax(0) < 0.025) & (yaw.abs() < 0.2)
    )[case == 0]
    success[case == 7] = (alive & (data[-25:, :, 5].amax(0) < 0.03))[case == 7]
    success[pose > 0] = stable[pose > 0]
    summary = {}
    for i, name in enumerate(CASES):
        m = case == i
        summary[name] = dict(
            n=int(m.sum()),
            success=int(success[m].sum()),
            upright_end=int(stable[m].sum()),
            no_fall=int(alive[m].sum()),
            clean_xy_mm=[round(v * 1000, 2) for v in travel[i, :2].tolist()],
            clean_yaw_rad=round(float(yaw[i]), 3),
            contact=int((data[:, m, 4].sum(0) > 0).sum()),
        )
    for i, name in enumerate(["flat", "slope", "bump", "friction"]):
        m = (case < 8) & (terrain == i)
        summary[name] = dict(
            n=int(m.sum()), no_fall=int(alive[m].sum()), success=int(success[m].sum())
        )
    return summary, data.cpu()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--updates", type=int, default=64)
    args = p.parse_args()
    f = Field(768, rows=288)
    for name in args.runs:
        folder = ROOT / name
        path = folder / (
            f"actor-{args.updates:04d}.pt" if args.updates else "initial.pt"
        )
        state = torch.load(path, map_location="cpu", weights_only=True)
        if "tags" in state:
            model = One()
            model.load_state_dict(state)
        else:
            model = decode(state)
        model.cuda().eval()
        summary, data = evaluate(f, model)
        torch.save(data, folder / f"probe-{args.updates}.pt")
        (folder / f"probe-{args.updates}.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        print(name, summary, flush=True)
