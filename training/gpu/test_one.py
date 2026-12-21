import torch
from one import One

torch.manual_seed(10)
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
m = One().cuda()
x = torch.randn(12, 48, 100, device="cuda")
h = x.new_zeros(1, 48, 64)
with torch.no_grad():
    out, last = m(x, h)
    assert out.shape == (12, 48, 21)
    a, mem = m(x[:5], h)
    b, end = m(x[5:], mem)
    torch.testing.assert_close(out, torch.cat((a, b)), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(last, end, atol=1e-5, rtol=1e-5)
    assert (b[0] - m(x[5:6], h)[0][0]).norm() > 0.01
calls = []
m.block.register_forward_hook(lambda *args: calls.append(True))
out, _ = m(x, h)
out.square().mean().backward()
assert len(calls) == 3 and all(
    p.grad is not None and p.grad.isfinite().all() for p in m.parameters()
)
print(
    "PASS tied depth, single output, temporal continuity, gradients",
    sum(p.numel() for p in m.parameters()),
)
