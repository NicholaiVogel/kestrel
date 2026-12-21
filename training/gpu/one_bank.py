"""One-time verification/staging of immutable CMU records; no samples generated here."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def stage():
    records = json.loads((ROOT / "qa/manifest.json").read_text())["records"]
    a = np.load(ROOT / "data/bank.npz")
    y = a["y"]
    c = a["clips"]
    s = a["starts"]
    rows = []
    meta = []
    lookup = np.full(len(records), -1)
    i = 0
    for j, r in enumerate(records):
        if r["partition"] not in ["train", "dev"]:
            continue
        with np.load(ROOT / "library" / (r["name"] + ".npz")) as b:
            assert hashlib.sha256(b["raw120"].tobytes()).hexdigest() == r["input_hash"]
            q = b["q"]
            v = b["v"]
            assert len(q) == r["frames"]
            off = r["offset"]
            lookup[j] = i - off
            rows.append(np.c_[q[:, :7], v[:, :6], y[off : off + len(q)]].astype("f"))
            i += len(q)
        recovery = bool(
            re.search(
                r"get up|stumble|roll |dive|fall|stand up|crawl|kneel", r["label"], re.I
            )
        )
        meta.append((j, r["partition"] == "dev", recovery))
    a, b, d = np.array(meta).T
    # -1 can also be a valid rebase; use explicit record membership.
    keep = np.isin(c, a)
    ix = c[keep]
    starts = s[keep] + lookup[ix]
    data = np.concatenate(rows)
    assert np.isfinite(data[starts[:, None] + np.arange(33)]).all()
    dest = ROOT / "runs/one-data"
    dest.mkdir(exist_ok=True)
    np.savez(
        dest / "human.npz",
        data=data,
        starts=starts,
        clip=ix,
        dev=np.isin(ix, a[b == 1]),
        recovery=np.isin(ix, a[d == 1]),
    )
    print(
        len(rows), len(data), len(ix), sum(b == 0), sum((d == 1) & (b == 0)), flush=True
    )


# The CPU reads and verifies files once; sampling, corruption and optimization stay on CUDA.
import fcntl
import time

import torch
from command_net import heading, up_vector
from one import One


class Motion:
    def __init__(self):
        path = ROOT / "runs/one-data/human.npz"
        if not path.exists():
            stage()
        a = np.load(path)
        self.d, self.starts, self.clip, dev, recover = [
            torch.as_tensor(a[k], device="cuda")
            for k in ("data", "starts", "clip", "dev", "recovery")
        ]
        self.base = torch.as_tensor(
            np.load(ROOT / "data/reset.npy")[
                [7, 8, 9, 10, 13, 14, 25, 26, 27, 28, 31, 32, *range(43, 51)]
            ],
            dtype=torch.float32,
            device="cuda",
        )
        self.width = self.d.new_tensor(
            [0.32, 0.32, 0.92, 1.15, 0.69, 0.69] * 2
            + [0.85, 0.50, 0.84] * 2
            + [0.65, 0.46]
        )
        # Direction in the pelvis frame over a complete window. Never use the next pose as input.
        d = self.d
        start = d[self.starts]
        end = d[self.starts + 32]
        a = heading(start[:, 3:7])
        b = heading(end[:, 3:7])
        turn = torch.atan2((b - a).sin(), (b - a).cos())
        m = a + 0.5 * turn
        x, y = ((end[:, :2] - start[:, :2]) / 0.64).unbind(-1)
        self.cmd = torch.stack(
            [
                (m.cos() * x + m.sin() * y) * 10,
                (m.cos() * y - m.sin() * x) * 10,
                turn / 0.64,
            ],
            1,
        ).clamp(-2, 2)
        self.cmd[recover] = 0
        strength = self.cmd.abs()
        strength[:, 2] *= 0.8
        k = strength.argmax(1)
        self.kind = torch.where(
            recover,
            7,
            torch.where(
                strength.amax(1) < 0.22,
                6,
                2 * k + (self.cmd.gather(1, k[:, None]).squeeze(1) < 0).long(),
            ),
        )
        self.train = (~dev).nonzero().flatten()
        self.dev = dev.nonzero().flatten()
        assert not torch.isin(self.clip[self.dev], self.clip[self.train]).any()
        count = torch.bincount(self.kind[self.train], minlength=8)
        assert (count > 0).all()
        self.cdf = (
            0.55 / count[self.kind[self.train]] + 0.45 * 8 / len(self.train)
        ).cumsum(0)
        self.cdf = self.cdf / self.cdf[-1]
        self.t = torch.arange(33, device="cuda")[:, None]
        print(
            "training windows +X -X +Y -Y +yaw -yaw quiet recovery",
            count.tolist(),
            "takes",
            self.clip[self.train].unique().numel(),
            flush=True,
        )

    def sample(self, n):
        return self.train[
            torch.searchsorted(self.cdf, torch.rand(n, device="cuda")).clamp_max(
                len(self.train) - 1
            )
        ]

    def batch(self, ids, noisy=True):
        data = self.d[self.starts[ids] + self.t]
        r = data[:-1]
        q = r[:, :, 3:7]
        g = up_vector(q)
        a = data[:, :, 13:]
        delta = torch.diff(a, dim=0)
        vel = torch.cat([torch.zeros_like(delta[:1]), delta[:-1]]) * 7
        j = (a[:-1] - self.base) * 2
        last = torch.cat([j[:1], j[:-1]])
        cmd = self.cmd[ids].expand(32, -1, -1)
        obs = torch.cat(
            [
                j,
                vel,
                last,
                torch.zeros_like(j),
                g * 2,
                r[:, :, 10:13] * 0.35,
                g * 0.6867,
                j[:, :, :8] * 0,
                cmd,
            ],
            -1,
        ).clamp(-5, 5)
        if noisy:
            n = len(ids)
            u = torch.rand(n, device="cuda")
            mask = (self.t[:-1] >= torch.randint(0, 21, (n,), device="cuda")) & (
                u < 0.46
            )
            joint = torch.randint(20, (n,), device="cuda")
            idx = torch.arange(20, device="cuda")
            lost = mask[:, :, None] & torch.where(
                (u < 0.13)[:, None],
                idx // 6 == joint[:, None] // 6,
                idx == joint[:, None],
            )
            obs[:, :, :60].masked_fill_(lost.repeat(1, 1, 3), 0)
            obs[:, :, :40] += torch.randn_like(obs[:, :, :40]) * 0.028
            obs[:, :, 80:89] += torch.randn_like(obs[:, :, 80:89]) * 0.05
        return obs, ((a[1:] - self.base) / self.width).clamp(-1, 1)


def pretrain(end):
    out = ROOT / "runs/one-data"
    out.mkdir(exist_ok=True)
    lock = (out / "train.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.manual_seed(41019)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    bank = Motion()
    net = One().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0006, fused=True)
    path = out / "pretrain.pt"
    i = 0
    best = float("inf")
    seen = torch.zeros_like(bank.starts)
    tag = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in (
            Path(__file__),
            ROOT / "gpu/one.py",
            ROOT / "sim/tied.py",
            out / "human.npz",
        )
    }
    if path.exists():
        ck = torch.load(path, map_location="cpu", weights_only=True)
        assert ck["tag"] == tag
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        torch.cuda.set_rng_state(ck["rng"])
        seen.copy_(ck["seen"])
        i = ck["i"]
        best = ck["best"]
        assert int(next(iter(opt.state.values()))["step"]) == i

    def loss(ids, train):
        x, y = bank.batch(ids, train)
        pred = net(x, x.new_zeros(1, len(ids), 64))[0][:, :, :20]
        return (pred - y).square().mean((0, 2))

    @torch.no_grad()
    def assess():
        vals = torch.cat([loss(ids, False) for ids in bank.dev.split(128)])
        group = bank.kind[bank.dev]
        return [
            round(float(vals[group == j].mean().sqrt()), 5)
            if (group == j).any()
            else None
            for j in range(8)
        ], float(vals.mean().sqrt())

    print("start", i, assess(), flush=True)
    start = time.monotonic()
    base = i
    while i < end:
        ids = bank.sample(192)
        opt.zero_grad(set_to_none=True)
        v = loss(ids, True).mean()
        v.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        seen.scatter_add_(0, ids, torch.ones_like(ids))
        i += 1
        if i % 200 == 0 or i == end:
            metrics, err = assess()
            assert (
                np.isfinite(err)
                and int(seen.sum()) == 192 * i
                and seen[bank.dev].sum() == 0
            )
            if err < best:
                best = err
                torch.save(net.state_dict(), out / "choice.tmp")
                (out / "choice.tmp").replace(out / "init.pt")
            torch.save(
                dict(
                    model=net.state_dict(),
                    opt=opt.state_dict(),
                    seen=seen.cpu(),
                    i=i,
                    best=best,
                    tag=tag,
                    rng=torch.cuda.get_rng_state(),
                ),
                out / "save.tmp",
            )
            (out / "save.tmp").replace(path)
            print(
                json.dumps(
                    dict(
                        i=i,
                        dev=err,
                        groups=metrics,
                        best=best,
                        takes=bank.clip[seen > 0].unique().numel(),
                        windows=int((seen > 0).sum()),
                        presentations=i * 192 * 32,
                        rate=int((i - base) * 192 * 32 / (time.monotonic() - start)),
                        peakMB=torch.cuda.max_memory_reserved() // 2**20,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    import sys

    pretrain(int(sys.argv[1]))
