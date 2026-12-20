"""Generate sensor trajectories for supervised learning. No gradient, no RL, no motion edits."""

from plant import *


@torch.no_grad()
def gather():
    torch.manual_seed(6551)
    np.random.seed(6551)
    n = 3072
    w = Plant(n)
    meta = json.loads((Q / "manifest.json").read_text())
    records = meta["records"]
    with np.load(D / "bank.npz") as b:
        starts = b["starts"]
        clips = b["clips"]
        target = ft(b["y"])
    part = np.array([r["partition"] for r in records])
    destination = D / "sensors"
    destination.mkdir(exist_ok=True)
    results = []

    def reset(mask=None):
        # Robot starts are independent of the requested animation. Restore the unmodified shared reset bank.
        s = w.valid[torch.randint(len(valid), (n,), device="cuda")]
        w.set(torch.where(torch.rand(n, device="cuda") < 0.5, s, -1), mask)
        w.i.zero_()

    for fold, passes in [("dev", 1), ("test", 1), ("train", 6)]:
        subset = np.flatnonzero(part[clips] == fold)
        assert len(subset) > 0
        for repeat in range(passes):
            scale = 0.013 if fold != "train" else (0.025 if repeat % 2 else 0.0)
            order = np.random.permutation(subset)
            resets = 0
            for offset in range(0, len(order), n):
                windows = order[offset : offset + n]
                size = len(windows)
                index = it(starts[np.resize(windows, n)])
                reset()
                sensors = []
                done = []
                for j in range(32):
                    sensors.append(w.obs()[:size, 184:282].clone())
                    label = target[index + j + 1].clamp(w.lo, w.hi)
                    action = w.cmd + (label - w.cmd).clamp(-0.142, 0.142)
                    w.tick(action + scale * torch.randn_like(action))
                    _, dones = w.reward()
                    mask = dones != 0
                    done.append(mask[:size].clone())
                    reset(mask)
                w.check()
                sen = torch.stack(sensors, 1)
                end = torch.stack(done, 1)
                assert sen.isfinite().all()
                resets += int(end.sum())
                # Previous commands are recoverable without saturation from the 98-sensor feature block.
                assert sen[:, :, 40:60].abs().max() < 5.0
                save(
                    destination / f"{fold}-{repeat}-{offset}.pt",
                    dict(
                        indices=torch.from_numpy(windows),
                        sensors=sen.cpu(),
                        done=end.cpu(),
                    ),
                )
            row = dict(
                fold=fold,
                rep=repeat,
                windows=len(order),
                noise=scale,
                labels=32 * len(order),
                resets=resets,
            )
            print(row, flush=True)
            results.append(row)
    dump(Q / "gather.json", results)
    print("COMPLETED", sum(v["labels"] for v in results if v["fold"] == "train"))


if __name__ == "__main__":
    gather()
