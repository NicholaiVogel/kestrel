"""Fresh supervised training. Use dev for selection, and test only after freezing a checkpoint."""

from extend import *
from collections import Counter
import argparse

OUT = S / "supervised"
SEED = 145913
BS = 64
TOTAL = 15000


def actor():
    e, g = make(96, 8, SEED)
    g.cuda()
    return g


class Dataset:
    def __init__(self, fold):
        info = json.loads((Q / "manifest.json").read_text())
        self.rows = info["records"]
        with np.load(D / "bank.npz") as bank:
            self.f = torch.from_numpy(bank["f"]).cuda()
            self.y = torch.from_numpy(bank["y"]).cuda()
            self.ids = bank["clips"]
            ws = bank["starts"]
        expected = np.flatnonzero(
            np.array([r["partition"] for r in self.rows])[self.ids] == fold
        )
        parts = sorted((D / "sensors").glob(f"{fold}-*.pt"))
        idx = []
        sen = []
        done = []
        for file in parts:
            data = load(file)
            idx.append(data["indices"])
            sen.append(data["sensors"].cuda())
            done.append(data["done"].cuda())
        ix = torch.cat(idx).numpy()
        assert np.array_equal(
            np.sort(ix), np.repeat(expected, 6 if fold == "train" else 1)
        )
        self.clips = self.ids[ix]
        self.ix = torch.from_numpy(ws[ix]).cuda()
        self.sen = torch.cat(sen)
        self.done = torch.cat(done)
        self.t = torch.arange(32, device="cuda")[:, None]
        self.count = len(ix)
        self.base = torch.Tensor(base).cuda()
        joint = m.actuator_trnid[:, 0]
        limited = m.jnt_limited[joint].astype(bool)
        lo, hi = m.jnt_range[joint].T
        self.lo = torch.Tensor(
            np.maximum(base - width, np.where(limited, lo, -np.inf))
        ).cuda()
        self.hi = torch.Tensor(
            np.minimum(base + width, np.where(limited, hi, np.inf))
        ).cuda()
        assert self.sen.shape == (len(ix), 32, 98) and self.done.shape == (len(ix), 32)
        assert self.y[self.ix[None, :] + self.t + 1].isfinite().all()
        print("split", fold, len(set(self.clips)), len(ix), flush=True)

    def batch(self, ix):
        frame = self.ix[ix][None, :] + self.t
        ft = self.f[frame]
        s = self.sen[ix].transpose(0, 1)
        end = self.done[ix].T
        x = torch.cat((ft[:, :, :184], s, ft[:, :, 184:]), -1)
        prior = s[:, :, 40:60] * 0.5 + self.base
        goal = self.y[frame + 1].clamp(self.lo, self.hi)
        target = prior + (goal - prior).clamp(-0.142, 0.142)
        return x, end, target


def predict(g, data, indices):
    x, end, target = data.batch(indices)
    z = g._model.unroll(
        g._obs_norm.normalize(x), x.new_zeros(len(indices), 64), end, 1.0
    )
    y = g._a_norm.unnormalize(g._model._action_dist(z).mode).reshape(
        32, len(indices), 20
    )
    return y - target


@torch.no_grad()
def assess(g, data, detail=False):
    g.eval()
    err = torch.cat(
        [
            predict(g, data, t)
            for t in torch.arange(data.count, device="cuda").split(128)
        ],
        1,
    )
    sq = torch.rad2deg(err).square().mean((0, 2)).cpu().numpy()
    stats = []
    for i in sorted(set(data.clips)):
        row = data.rows[i]
        stats.append(
            dict(
                name=row["name"],
                kind=row["kind"],
                subject=row["subject"],
                rmse_deg=float(np.sqrt(sq[data.clips == i].mean())),
            )
        )
    result = dict(
        rmse_deg=float(np.sqrt(sq.mean())),
        macro_deg=float(np.mean([r["rmse_deg"] for r in stats])),
        leg_rmse_deg=float(torch.rad2deg(err[:, :, :12].square().mean().sqrt())),
        clips=len(stats),
    )
    if detail:
        result["per_clip"] = stats
    return result


def packed(g):
    return {k: v.detach().cpu() for k, v in g.state_dict().items()}
