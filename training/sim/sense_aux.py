"""Training-only heads. No targets or auxiliary predictions enter the policy."""

from varied import *

F = nn.functional


class Corrected(Dataset):
    def __init__(self, fold):
        super().__init__(fold)
        self.pose = self.f[:, :24].clone()
        self.changed = 0
        if fold != "train":
            return
        bank = {r["name"]: r for r in self.rows}
        raw = json.loads((Q / "walk32.json").read_text())
        labels = np.load(D / "labels.npz")
        assert len(raw["clips"]) == 32
        for row in raw["clips"]:
            name = row["clip"]
            r = bank[name]
            assert r["partition"] == "train" and r["frames"] == row["frames"]
            u = r["offset"]
            i = row["offset"]
            n = r["frames"]
            s = slice(u, u + n)
            k = slice(i, i + n)
            assert torch.equal(self.y[s], torch.tensor(labels["old"][k], device="cuda"))
            with np.load(P / "clean" / (name + ".npz")) as z:
                pose = z["q"]
                angles = pose[:, phys]
                assert np.allclose(pose[:, qa], labels["motor"][k])
                corrected = np.c_[
                    angles * 1.65, pose[:, 4:7] * 6, (pose[:, 2] - 0.172) * 32
                ].clip(-5, 5)
            self.pose[s] = torch.as_tensor(
                corrected, device="cuda", dtype=torch.float32
            )
            self.changed += int(
                np.any(
                    np.abs(labels["motor"][k] - labels["old"][k]) > 1e-6, axis=1
                ).sum()
            )
            self.y[s] = torch.tensor(labels["motor"][k], device="cuda")
        assert self.changed > 0
        print("corrected motor frames", self.changed)
        last = np.array([r["offset"] + r["frames"] - 1 for r in self.rows])
        self.last = torch.as_tensor(last[self.clips], device="cuda")


def mlp(a, b):
    return nn.Sequential(nn.Linear(a, 128), nn.SiLU(), nn.Linear(128, b))


class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        self.forward_model = mlp(128 + 20, 57)
        self.inverse = mlp(128 + 57, 20)
        self.fall = mlp(128, 1)
        self.motion = mlp(224, 44)
        self.register_buffer(
            "scales",
            torch.tensor(
                [0.09] * 20
                + [0.22] * 20
                + [0.12] * 3
                + [0.25] * 3
                + [0.07] * 3
                + [0.36] * 8
            ),
        )
        self.register_buffer(
            "mask", (torch.arange(20)[None, :] % 4 == torch.arange(4)[:, None])
        )

    def losses(self, g, data, ix, mask_ix, probe=False):
        x, done, target = data.batch(ix)
        T, B = x.shape[:2]
        norm = g._obs_norm.normalize(x)
        z = g._model.unroll(norm, x.new_zeros(B, 64), done, 1.0)
        motor = g._a_norm.unnormalize(g._model._action_dist(z).mode).reshape_as(target)
        err = motor - target
        imit = err.square().mean() + 0.08 * (err / g._a_norm._std).square().mean()
        # Stored sensor measurements are from actual, possibly noisy, actuator transitions. The next prior-command tap gives the applied setpoint.
        h = z.view(T, B, 128)
        s = x[:, :, 184:282]
        observed = torch.cat([s[:, :, :40], s[:, :, 80:97]], 2)
        dstate = torch.diff(observed, dim=0) / self.scales
        action = torch.diff(s[:, :, 40:60], dim=0) / 0.284
        keep = (~done[:-1]).float().unsqueeze(-1)
        den = keep.sum().clamp_min(1.0)

        def err2(d):
            return (d.square().mean(-1, keepdim=True) * keep).sum() / den

        def forward(action):
            return self.forward_model(torch.cat((h[:-1], action), -1))

        pred = forward(action)
        inv = self.inverse(torch.cat((h[:-1], dstate), -1))
        phys = err2(pred - dstate)
        inverse = err2(inv - action)
        # A fall in the next five ticks, inclusive; stop at the first failure. The simulator's random restarts cannot supply next-state labels.
        risk = done.unfold(0, 5, 1).any(2).float()
        logits = self.fall(h[:-4]).squeeze(-1)
        fall = F.binary_cross_entropy_with_logits(logits, risk)
        if probe:
            return torch.stack(
                [
                    den,
                    phys,
                    err2(dstate),
                    err2(forward(action.roll(1, 1)) - dstate),
                    inverse,
                    err2(action),
                    fall,
                    risk.mean(),
                    err2((pred - dstate)[:, :, 40:]),
                    err2(dstate[:, :, 40:]),
                    err2((pred - dstate)[:, :, :40]),
                    err2(dstate[:, :, :40]),
                ]
            )
        # A separate masked pass: remove all future tokens, clock, velocities, prior command and sensor cues. No recurrent history in this branch.
        now = x[:, :, :38].clone()
        mask = self.mask[mask_ix]
        now[:, :, :20].masked_fill_(mask[None, :, :], 0.0)
        masked = torch.cat([now, torch.zeros_like(x[:, :, 38:])], 2)
        code = g._model.encode(g._obs_norm.normalize(masked).flatten(0, 1))
        p = self.motion(code).view(T, B, 44)
        k = data.ix[ix][None, :] + data.t
        future = torch.minimum(k + 16, data.last[ix][None, :])
        goal = data.pose[future]
        reconstruct = (
            (p[:, :, :20] - data.pose[k][:, :, :20]).square() * mask[None, :, :]
        ).sum() / (T * B * 5)
        forecast = (p[:, :, 20:] - goal).square().mean()
        motion = forecast + reconstruct
        cost = imit + 0.00055 * (phys + inverse + fall + motion)
        return cost, torch.stack(
            [cost, imit, phys, inverse, fall, forecast, reconstruct]
        ).detach()
