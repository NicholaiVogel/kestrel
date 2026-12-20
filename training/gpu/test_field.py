"""End-to-end CUDA test. Use the training interpreter."""

import torch
from field import Field

w = Field(96)
assert w.obs().shape == (96, 100)
assert w.w.cpu.geom("floor").id == 0
assert torch.all(w.w.pos[:, 2] > 0.17)
w.reset(torch.zeros_like(w.w.i), torch.arange(w.n, device="cuda") % 4)
assert w.slope.abs().max() > 0 and w.rough.any()
assert (w.mu.max() - w.mu.min()) > 0.3
assert not torch.equal(w.orientation[0, 0], w.orientation[1, 0])
for _ in range(20):
    w.advance(w.w.base.expand(w.n, -1))
w.w.check()
assert (w.w.pos[0] - w.w.pos[1]).abs().max() > 1e-4
assert w.orientation[1, 0, 1:3].abs().sum() > 0
w.reset(torch.arange(w.n, device="cuda") % 5, torch.zeros_like(w.w.i))
for _ in range(65):
    w.advance(w.w.base.expand(w.n, -1))
w.w.check()
assert w.w.i.min() == 65 and (w.w.pos[:, 2] < 0.12).any()
print("passed: terrain, sensors, no fall reset and solver integrity")
