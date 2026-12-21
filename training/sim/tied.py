from torch import nn
from torch.nn.functional import scaled_dot_product_attention


class Block(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.pre = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.mix = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
        )

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = (
            self.qkv(self.pre(x)).view(b, n, 3, 4, 8).permute(2, 0, 3, 1, 4).unbind(0)
        )
        mix = scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d)
        x = x + self.mix(mix)
        return x + self.ff(x)
