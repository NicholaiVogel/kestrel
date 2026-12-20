"""Measure command retention under identical test observations without updating any weights."""

from extend import *
from varied import predict


class StaticTest:
    def __init__(self):
        pack = load(D / "sensors/test-0-0.pt")
        self.done = pack["done"].T
        with np.load(D / "bank.npz") as b:
            ix = pack["indices"].numpy()
            self.clips = b["clips"][ix]
            k = b["starts"][ix][None, :] + np.arange(32)[:, None]
            ft = torch.from_numpy(b["f"][k])
            goal = torch.from_numpy(b["y"][k + 1])
        jid = m.actuator_trnid[:, 0]
        limited = m.jnt_limited[jid].astype(bool)
        lo, hi = m.jnt_range[jid].T
        low = torch.Tensor(np.maximum(base - width, np.where(limited, lo, -np.inf)))
        high = torch.Tensor(np.minimum(base + width, np.where(limited, hi, np.inf)))
        sensors = pack["sensors"].transpose(0, 1)
        prior = sensors[:, :, 40:60] * 0.5 + torch.Tensor(base)
        self.x = torch.cat([ft[:, :, :184], sensors, ft[:, :, 184:]], -1)
        self.y = prior + (goal.clamp(low, high) - prior).clamp(-0.142, 0.142)

    def batch(self, ix):
        return self.x[:, ix], self.done[:, ix], self.y[:, ix]
