import torch
from field import Field
from one import One

model = One().cuda().eval()
masses = []
with torch.no_grad():
    for side in [None, "R", "L"]:
        f = Field(128, side)
        w = f.w
        masses.append(w.cpu.body_subtreemass[1])
        print(side, masses[-1], w.cpu.nq, w.cpu.nu, w.cpu.neq, flush=True)
        assert w.cpu.nu == (14 if side else 20)
        assert w.cpu.neq == (3 if side else 6)
        f.reset(torch.arange(128, device="cuda") % 5, torch.zeros_like(w.i))
        h = torch.zeros(1, 128, 64, device="cuda")
        f.external[:, 1, 2] = 5.0
        for i in range(26):
            x = f.obs()
            assert x.shape == (128, 100)
            v, h = model(x[None], h)
            f.advance(w.base + v[0, :, :20] * f.scale)
            f.external.zero_()
        w.check()
        print(
            "up count",
            int((w.pos[:, 2] > 0.143).sum()),
            "mem",
            torch.cuda.mem_get_info()[0] // 2**20,
            flush=True,
        )
assert max(masses[1:]) < masses[0] - 0.08
