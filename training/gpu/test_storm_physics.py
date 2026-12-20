"""GPU: same actions, change only the friction or push after tick 25."""

import torch
from field import Field

f = Field(96)
w = f.w
ids = [0, 1, 2, 3] + f.pads
for t in range(45):
    if t == 25:
        f.friction[32:64, ids, 0] = 0.04
        f.external[64:, 1, 0] = 0.20
    if 27 <= t < 31:
        f.external[:, 1, 1] = 0.65
    else:
        f.external[:, 1, 1] = 0
    f.advance(w.base.expand(f.n, -1))
    w.check()
    if t == 24:
        assert torch.allclose(w.pos, w.pos[0:1].expand_as(w.pos), atol=1e-4)
assert torch.equal(w.i, torch.full_like(w.i, 45))
assert (f.friction[32:64, ids, 0] == 0.04).all()
for a in [0, 32, 64]:
    print(a, w.pos[a, :3].tolist(), w.temp[a].max().item())
assert (w.pos[32:64, :3] - w.pos[:32, :3]).abs().max() > 0.0001
assert (w.pos[64:, :3] - w.pos[:32, :3]).abs().max() > 0.0001
