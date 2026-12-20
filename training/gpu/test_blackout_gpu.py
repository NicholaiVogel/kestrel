import torch
from field import Field, wp

f = Field(96)
w = f.w
u = wp.to_torch(w.d.ctrl)
w.temp.fill_(0.04)
assert (w.availability == 1).all()
for k in range(18):
    if k == 10:
        w.availability[32:64, 1] = 0
        w.availability[64:, 2:4] = 0
        before = w.temp.clone()
    if k == 15:
        assert (w.temp[32:64, 1] < before[32:64, 1]).all()
        w.availability.fill_(1)
    target = w.base.expand(96, -1).clone()
    target[:, 1:4] += 0.13
    f.advance(target)
    w.check()
    if 10 <= k < 15:
        assert (
            (u[32:64, 1] == 0).all()
            and (u[64:, 2:4] == 0).all()
            and (u[:32, 1].abs().max() > 0)
        )
    if k == 15:
        assert u[32:64, 1].abs().max() > 0
w.availability.zero_()
f.reset(torch.zeros_like(w.i), torch.zeros_like(w.i))
assert (w.availability == 1).all()
print("PASS torque cut, restore, cooling, reset, adjacent lanes in captured Warp graph")
