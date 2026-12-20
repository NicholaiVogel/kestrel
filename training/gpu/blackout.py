"""Torque dropout training distribution and paired, independent native assessment."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from endurance import ROOT, build, native
from steering import load
from vector import restore


def draw(n, ticks, seed, level=1.0, device="cpu"):
    # Torque availability only. Never append this tensor to the observation.
    rng = np.random.default_rng(seed)
    k = rng.permutation(n) % 10
    t = np.arange(ticks)[:, None]
    j = np.arange(n)
    start = rng.integers(29, ticks // 2 + 20, n)
    duration = rng.integers(2, 5 + int(11 * level), n)
    end = start + duration
    a = rng.permutation(n) % 20
    b = (a + rng.integers(1, 20, n)) % 20
    out = np.ones((ticks, n, 20), np.float32)
    d = (t >= start) & (t < end)
    # Clean 30%, transient 30%, paired 10%, persistent 10%, weak 10%, repeat 10%.
    d |= (k == 7) & (t >= start)
    d |= (k == 9) & (t >= start + 40) & (t < end + 40)
    d &= k >= 3
    out[:, j, a] = np.where(d, np.where(k == 8, rng.uniform(0.15, 0.6, n), 0), 1)
    out[:, j, b] = np.where(d & (k == 6), 0, 1)
    return torch.as_tensor(out, device=device)


def suite(seed, reps):
    # Every channel sees the same onset and traction in each block. 08 and 09 share schedules.
    rng = np.random.default_rng(seed)
    cases = []
    n = 300
    for r in range(reps):
        start = int(rng.integers(64, 122))
        mu = float(rng.uniform(0.62, 1.16))
        phase = rng.uniform(0, 6.28)
        for name, length in [
            ("clean", 0),
            ("short", 4),
            ("long", 12),
            ("out", n),
            ("pair", 6),
        ]:
            for a in range(20) if length else [-1]:
                b = (a + int(rng.integers(1, 20))) % 20 if name == "pair" else -1
                cases.append((name, r, a, b, start, min(n, start + length), mu, phase))
    m = len(cases)
    x = np.zeros((n, m, 3), np.float32)
    x[:, :, 0] = 0.10
    weather = np.zeros((n, m, 3))
    availability = np.ones((n, m, 20), "f")
    for i, (_, r, a, b, start, end, mu, phase) in enumerate(cases):
        weather[:, i, 0] = mu
        if r % 2:
            weather[:, i, 1:] = 0.032 * np.stack(
                [
                    np.cos(np.arange(n) * 0.07 + phase),
                    np.sin(np.arange(n) * 0.07 + phase),
                ],
                1,
            )
        if a >= 0:
            availability[start:end, i, a] = 0
        if b >= 0:
            availability[start:end, i, b] = 0
    return cases, x, weather, availability


class Paired(torch.nn.Module):
    # BLAS may round differently for rows in the tail of a batch. Run the
    # common prefix once; split the hidden state before the first cut.
    def __init__(self, model, start):
        super().__init__()
        self.model = model
        self.start = start
        self.tick = 0

    def forward(self, x, h):
        self.tick += 1
        if self.tick <= self.start:
            assert torch.equal(x[..., :100], x[:, :1, :100].expand_as(x[..., :100]))
            # Vectorized atan2 and its scalar tail can differ by a float32 ulp.
            torch.testing.assert_close(
                x[..., 100], x[:, :1, 100].expand_as(x[..., 100]), atol=1e-7, rtol=1e-6
            )
            y, m = self.model(x[:, :1], h[:, :1])
            return y.expand(-1, x.shape[1], -1), m.expand_as(h).contiguous()
        return self.model(x, h)


def assess(args):
    torch.set_num_threads(1)
    p = build()
    cases, x, w, ok = suite(args.seed, args.reps)
    n = 81
    assert len(cases) == n * args.reps
    p.init(os.fsencode(ROOT / "simulation/Inertial.xml"), n, 8)
    args.out.mkdir(exist_ok=True, parents=True)
    for checkpoint in args.paths:
        model = restore(load(checkpoint))
        key = checkpoint.parent.name + "-" + checkpoint.stem
        rows = []
        for block in range(args.reps):
            subset = slice(block * n, (block + 1) * n)
            z, y, s, a = native(
                p,
                Paired(model, cases[block * n][4]),
                "arc",
                args.seed,
                1,
                None,
                profiles=x[:, subset],
                weather=w[:, subset],
                availability=ok[:, subset],
                course_feedback=True,
            )
            assert np.array_equal(
                z[: cases[block * n][4]],
                np.broadcast_to(
                    z[: cases[block * n][4], :1], z[: cases[block * n][4]].shape
                ),
            )
            for i, (kind, rep, j, k, start, end, mu, _) in enumerate(cases[subset]):
                m = z[:, i]
                bad = np.flatnonzero(m[:, 22])
                up = len(bad) == 0
                for q in [j, k]:
                    if q >= 0:
                        assert (m[start:end, 26 + q] == m[start - 1, 26 + q]).all()
                fwd = m[-1, 1] - m[0, 1]
                late = m[-1, 1] - m[-101, 1]
                slip = m[:, 15].mean()
                yaw = abs(y[-20:, i].mean())
                lateral = abs(m[-1, 2])
                events = []
                for leg in range(2):
                    unloaded = m[:, 11 + 2 * leg : 13 + 2 * leg].sum(1) < 0.05
                    d = np.diff(np.r_[0, unloaded, 0])
                    for u, v in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
                        if (
                            u >= start
                            and v < len(m)
                            and v - u >= 5
                            and m[u:v, 9 + leg].max() > 0.002
                        ):
                            events.append((int(v), leg))
                both = len({q for _, q in events}) == 2
                passed = (
                    up
                    and fwd > 0.27
                    and late > 0.08
                    and slip < 0.035
                    and lateral < 0.16
                    and yaw < 0.5
                    and both
                )
                rows.append(
                    dict(
                        case=kind,
                        rep=rep,
                        servo=j,
                        second=k,
                        on=start,
                        off=end,
                        grip=mu,
                        up=up,
                        fall=None if up else int(bad[0]) + 1,
                        pre=bool(len(bad) and bad[0] < start),
                        passed=bool(passed),
                        forward=float(fwd),
                        late=float(late),
                        heading=float(yaw),
                        side=float(lateral),
                        slip=float(slip),
                        steps=events,
                    )
                )
            if args.save and not block:
                np.savez_compressed(
                    args.out / (key + ".npz"),
                    metrics=z,
                    state=s,
                    cmd=a,
                    yaw=y,
                    mask=ok[:, subset],
                    weather=w[:, subset],
                )
            print(key, block, flush=True)
        (args.out / (key + ".json")).write_text(json.dumps(rows, indent=2) + "\n")
        print(
            key,
            {
                c: [
                    sum(r[q] for r in rows if r["case"] == c)
                    for q in ["up", "passed", "pre"]
                ]
                for c in dict.fromkeys(r["case"] for r in rows)
            },
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=933018)
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--save", action="store_true")
    assess(p.parse_args())
