"""Compile immutable clip features, keeping subjects, skeletons and motion hashes disjoint."""

from agent_env import *
from primer_codec import close
from collections import Counter
from concurrent.futures import ProcessPoolExecutor


def label(c):
    with np.load(L / (c + ".npz")) as z:
        poses = z["q"]
    raw = np.full((len(poses), 20), np.nan)
    for i, u in enumerate(poses):
        try:
            raw[i] = close(u.copy())[qa]
        except ValueError:
            pass
    return raw


def build():
    records = json.loads((Q / "encoded.json").read_text())
    labels = {}
    seen = set()
    excluded = []
    with ProcessPoolExecutor(6) as pool:
        todo = [r["name"] for r in records if "error" not in r]
        for c, raw in zip(todo, pool.map(label, todo)):
            labels[c] = raw
    groups = ["train", "dev", "test"]
    seen = {}
    rows = []
    i0 = 0
    features = []
    targets = []
    windows = []
    which = []
    for r in records:
        c = r["name"]
        r["partition"] = {"102": "test", "105": "dev"}.get(r["subject"], r["partition"])
        if c not in labels:
            excluded.append((c, "codec or length"))
            continue
        if r["input_hash"] in seen:
            excluded.append((c, "duplicate"))
            continue
        seen[r["input_hash"]] = c
        raw = labels[c]
        n = len(raw)
        ok = np.isfinite(raw).all(1)
        options = np.flatnonzero(
            np.convolve(ok.astype("i"), np.ones(33, dtype="i"), mode="valid") == 33
        )
        if not len(options):
            excluded.append((c, "no 32-tick motor-label interval"))
            continue
        # 50% overlap, plus coverage for each disconnected tail. Never join motions.
        starts = []
        for region in np.split(options, np.flatnonzero(np.diff(options) != 1) + 1):
            starts.extend(region[::16])
            if starts[-1] != region[-1]:
                starts.append(region[-1])
        starts = np.array(starts, dtype=int)
        idx0 = starts[:, None] + np.arange(32)
        covered = len(np.unique(idx0))
        ph = deepmimic_env.compute_phase_obs(
            torch.arange(n, dtype=torch.float32) / (n - 1), 6
        ).numpy()
        a0 = source(c)
        source.cache_clear()
        f = np.c_[a0["score"].clip(-5, 5), ph].astype("f")
        assert f.shape == (n, 197) and np.isfinite(f).all()
        if c == "08_04":
            assert np.array_equal(ph, phase.numpy()) and np.allclose(
                raw, start_q[:, qa]
            )
        which.extend([len(rows)] * len(starts))
        windows.extend(starts + i0)
        features.append(f)
        targets.append(raw.astype("f"))
        r.update(
            offset=i0, windows=len(starts), covered=covered, bad_labels=int((~ok).sum())
        )
        rows.append(r)
        i0 += n
    from typing import Any

    splits: dict[str, dict[str, Any]] = {}
    for group in groups:
        members = [r for r in rows if r["partition"] == group]
        s = dict(
            takes=len(members),
            subject_ids=len(set(r["subject"] for r in members)),
            skeletons=len(set(r["skeleton"] for r in members)),
            seconds=sum(r["seconds"] for r in members),
            frames=sum(r["frames"] for r in members),
            covered=sum(r["covered"] for r in members),
            windows=sum(r["windows"] for r in members),
            categories=Counter(r["kind"] for r in members),
        )
        splits[group] = s
        print(group, s)
    for key in ("subject", "skeleton", "input_hash", "motion_hash"):
        parts = [{r[key] for r in rows if r["partition"] == g} for g in groups]
        assert len(set.union(*parts)) == sum(map(len, parts))
    assert splits["train"]["takes"] >= 200 and splits["test"]["takes"] >= 20
    bundle = dict(records=rows, excluded=excluded, splits=splits)
    expected = json.loads((Q / "manifest.json").read_text())
    assert not excluded and all(
        [r[k] for r in rows] == [r[k] for r in expected["records"]]
        for k in ["name", "frames", "windows", "offset", "covered"]
    )
    np.savez(
        D / "bank.npz",
        f=np.concatenate(features),
        y=np.concatenate(targets),
        starts=np.array(windows),
        clips=np.array(which),
    )
    print("excluded", len(excluded), excluded[:8])


if __name__ == "__main__":
    build()
