"""Measure learned effects on held-out teacher histories, excluding reset transitions."""

from sense_aux import *


@torch.no_grad()
def test(smoke=False):
    folder = S / ("smoke" if smoke else "supervised")
    pair = load(folder / "pair.pt")
    g = actor()
    g.load_state_dict(pair["actor"])
    g.eval()
    heads = Heads().cuda()
    heads.load_state_dict(pair["heads"])
    heads.eval()
    assert all(
        torch.equal(v, pair["actor"][k]) for k, v in load(folder / "ready.pt").items()
    )
    data = Dataset("dev" if smoke else "test")
    rows = []
    brier = []
    samples = []
    positive = []
    names = ["joints", "velocities", "imu", "soles"]
    axes = [slice(0, 20), slice(20, 40), slice(40, 49), slice(49, 57)]
    stats = []
    for ids0 in torch.arange(data.count, device="cuda").split(96):
        values = heads.losses(g, data, ids0, None, True)
        rows.append(values.cpu().numpy())
        x, done, target = data.batch(ids0)
        s = x[:, :, 184:282]
        state = torch.cat([s[:, :, :40], s[:, :, 80:97]], -1)
        action = torch.diff(s[:, :, 40:60], dim=0) / 0.284
        keep = ~done[:-1]
        assert action[keep].abs().max() < 1.0001
        h = g._model.unroll(
            g._obs_norm.normalize(x), x.new_zeros(len(ids0), 64), done, 1.0
        ).reshape(32, len(ids0), 128)
        risk = done.unfold(0, 5, 1).any(2).float()
        prediction = heads.fall(h[:-4]).squeeze(-1).sigmoid()
        brier.append(((prediction - risk) ** 2).sum().item())
        samples.append(risk.numel())
        positive.append(int(risk.sum()))
        nextstep = torch.diff(state, dim=0) / heads.scales

        def predict_state(rep):
            return heads.forward_model(torch.cat([rep[:-1], action], -1))

        pred = predict_state(h)
        swap = x.clone()
        swap[:, :, 264:281] = swap[:, :, 264:281].roll(1, 1)
        alt = g._model.unroll(
            g._obs_norm.normalize(swap), x.new_zeros(len(ids0), 64), done, 1.0
        ).reshape_as(h)
        sq = (
            torch.stack([nextstep, pred - nextstep, predict_state(alt) - nextstep], -1)[
                keep
            ]
            .square()
            .sum(0)
        )
        stats.append(np.stack([sq[k].mean(0).cpu().numpy() for k in axes]))
    arr = np.array(rows)
    w = arr[:, 0]
    avg = np.average(arr[:, 1:], weights=w, axis=0)
    count = int(w.sum())
    assert count == int((~data.done[:, :-1]).sum())
    positive_rate = sum(positive) / sum(samples)
    result = dict(
        selected=pair["i"],
        valid_transitions=count,
        drop_reset=int(data.count * 31 - count),
        forward_mse=float(avg[0]),
        persistence_mse=float(avg[1]),
        shuffled_command_mse=float(avg[2]),
        inverse_mse=float(avg[3]),
        no_change_inverse_mse=float(avg[4]),
        fall_brier=sum(brier) / sum(samples),
        constant_risk_brier=positive_rate * (1 - positive_rate),
        fall_rate=positive_rate,
        by_block={
            name: dict(zip(["persistence", "model", "shuffled_body"], map(float, row)))
            for name, row in zip(names, np.sum(stats, 0) / count)
        },
    )
    assert all(np.isfinite(arr.flatten()))
    print(result)
    dump(Q / ("head-smoke.json" if smoke else "heads.json"), result)


if __name__ == "__main__":
    test("--smoke" in sys.argv)
