"""Paired recurrent PPO: identical schedules, with or without power-stage failures."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import torch
from blackout import draw
from omni_train import CH, ROOT, XML, B, Run, T, load, save
from vector import restore


class Fuse(Run):
    def __init__(self, path, n, enabled):
        super().__init__(path, n, actor=restore(load(path)))
        self.enabled = enabled
        self.drop = self.count.new_zeros(23)

    def exploration(self):
        return max(0.012, 0.021 - 0.000075 * self.i)

    def begin(self):
        # Do not let comparative arms diverge in exogenous schedules or terrain RNG.
        torch.cuda.manual_seed(920871 + self.i)
        self.enemy.loss.zero_()
        super().begin()
        d = draw(
            self.n, T * CH + 1, 921492 + self.i, min(1.0, 0.35 + self.i / 64), "cuda"
        )
        if not self.enabled:
            d.fill_(1.0)
        self.env["availability"] = d
        # Oversample continuous walking and command releases so faults reach a moving robot.
        k = self.n // 3
        self.env["cmd"][:, :k] = self.f.cmd.new_tensor([0.1, 0, 0])
        self.env["mu"][:, :k] = 0.83
        self.env["force"][:, :k] = 0
        self.env["cmd"][130:180, k : k + k // 5] = 0


def main(a):
    assert a.worlds % B == 0 and a.updates % CH == 0
    out = ROOT / "runs" / ("cmd09-" + a.arm)
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    files = [
        a.source,
        XML,
        ROOT / "data/reset.npy",
        Path(__file__),
        *[
            ROOT / "gpu" / (k + ".py")
            for k in (
                "blackout",
                "vector",
                "compass",
                "omni",
                "omni_train",
                "field",
                "plant",
                "kernels",
                "command_net",
                "command_train",
                "range_train",
                "storm",
                "setup_gpu",
            )
        ],
    ]
    tag = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    tag.update(worlds=a.worlds, arm=a.arm)
    r = Fuse(a.source, a.worlds, a.arm == "fuse")
    target = out / "resume.pt"
    if target.exists():
        ck = load(target)
        assert ck["tag"] == tag
        r.actor.load_state_dict(ck["actor"])
        r.critic.load_state_dict(ck["critic"])
        r.opt.load_state_dict(ck["opt"])
        r.i = ck["i"]
        r.count.copy_(ck["count"])
        r.drop.copy_(ck["drop"])
        r.check()
        print("resume", r.i, flush=True)
    else:
        save(out / "actor-0000.pt", r.actor.state_dict())
    while r.i < a.updates:
        stats = r.update()
        if r.i % CH == 0:
            r.check()
            assert (int(r.drop[20]) > 0) == r.enabled
            save(out / f"actor-{r.i:04d}.pt", r.actor.state_dict())
            save(
                target,
                dict(
                    tag=tag,
                    actor=r.actor.state_dict(),
                    critic=r.critic.state_dict(),
                    opt=r.opt.state_dict(),
                    i=r.i,
                    count=r.count.cpu(),
                    drop=r.drop.cpu(),
                ),
            )
            stats["faults"] = r.drop.tolist()
            stats["rejected"] = int(r.count[32])
            stats["gruDelta"] = float(
                (
                    r.actor.omni.core.cell.weight_hh_l0.detach()
                    - r.snapshot["omni.core.cell.weight_hh_l0"]
                ).norm()
            )
        print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["fuse", "intact"])
    p.add_argument("updates", type=int)
    p.add_argument(
        "--source", type=Path, default=ROOT / "runs/cmd09-vector/actor-0021.pt"
    )
    p.add_argument("--worlds", type=int, default=1280)
    main(p.parse_args())
