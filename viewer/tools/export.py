"""Extract bare float32 tensors, request clips and reference vectors. No pickled code in browser assets."""

import argparse, json, sys, shutil
from pathlib import Path
import numpy as np
import torch, mujoco

root = Path(__file__).resolve().parents[2]
public = root / "viewer/public"
parser = argparse.ArgumentParser()
parser.add_argument(
    "--checkpoints",
    type=Path,
    help="Optional directory containing <step>/actor.pt training exports",
)
args = parser.parse_args()
shutil.copyfile(root / "simulation/Inertial.xml", public / "robot.xml")
model = mujoco.MjModel.from_xml_path(str(root / "simulation/Inertial.xml"))
with np.load(root / "simulation/request.npz") as data:
    config = dict(
        pose=data["pose"].tolist(),
        neutral=data["neutral"].tolist(),
        bodies=[model.body(i).name for i in range(model.nbody)],
        pads=[model.geom(n).id for n in ("R_heel", "R_toe", "L_heel", "L_toe")],
    )
    motion = data["motion"]
meta = json.loads((root / "training/qa/walk32.json").read_text())
assets = public / "assets"
assets.mkdir(exist_ok=True)
clips = []
with np.load(root / "training/data/walk32.npz") as z:
    for i, c in enumerate(meta["clips"]):
        n = min(201, c["frames"] - 1)
        f = z["features"][c["offset"] : c["offset"] + n]
        assert np.isfinite(f).all()
        if i == 0:
            assert np.array_equal(motion, f)
        clips.append(dict(id=c["clip"], name=c["label"].capitalize(), ticks=n))
        f.astype("<f4").tofile(assets / (c["clip"] + ".bin"))
# Optional additional held-out recordings, after the full training data preparation.
extra = ["37_01", "39_03", "39_04", "39_05", "39_12", "82_15", "104_03", "104_44"]
if (root / "training/library/37_01.npz").exists():
    sys.path.insert(0, str(root / "training/sim"))
    from agent_env import source, deepmimic_env

    rows = {
        r["name"]: r
        for r in json.loads((root / "training/qa/manifest.json").read_text())["records"]
    }
    for name in extra:
        assert rows[name]["partition"] == "test"
        motion_data = source(name)["score"]
        n = len(motion_data)
        phase = deepmimic_env.compute_phase_obs(
            torch.arange(n, dtype=torch.float32) / (n - 1), 6
        ).numpy()
        values = np.c_[motion_data.clip(-5, 5), phase][: min(n - 1, 201)].astype("<f4")
        values.tofile(assets / (name + ".bin"))
        clips.append(
            dict(
                id=name,
                name="Unseen · " + rows[name]["label"].capitalize(),
                ticks=len(values),
            )
        )
elif (public / "lab.json").exists():
    clips.extend(
        r
        for r in json.loads((public / "lab.json").read_text())["clips"]
        if r["id"] in extra and (assets / (r["id"] + ".bin")).exists()
    )
config["clips"] = clips
checkpoints = {}
if args.checkpoints:
    for f in sorted(args.checkpoints.glob("[0-9]*/actor.pt")):
        checkpoints[round(int(f.parent.name) / 1e6)] = f
for tag in (225, 250):
    checkpoints[tag] = root / f"models/sense-{tag}.pt"
config["checkpoints"] = sorted(
    set(checkpoints) | {int(f.stem[5:]) for f in assets.glob("actor*.bin")}
)
torch.set_num_threads(1)
for tag, path in checkpoints.items():
    actor = torch.jit.load(str(path), map_location="cpu").eval()
    offsets = {}
    arrays = []
    i = 0
    for k, v in sorted(actor.state_dict().items()):
        a = v.detach().numpy().astype("<f4").ravel()
        assert np.isfinite(a).all()
        offsets[k] = [i, len(a)]
        i += len(a)
        arrays.append(a)
    assert config.setdefault("offsets", offsets) == offsets
    assert actor.depth == 3
    np.concatenate(arrays).tofile(assets / f"actor{tag}.bin")
config["weights"] = i
(public / "lab.json").write_text(json.dumps(config, indent=2) + "\n")
with torch.no_grad():
    h = torch.zeros(1, 64)
    gen = torch.Generator().manual_seed(55)
    vectors = []
    for step in range(8):
        x = torch.tensor(motion[step * 20, :184])[None]
        s = torch.randn(1, 98, generator=gen) * 0.5
        c = torch.tensor(motion[step * 20, 184:])[None]
        y, h = actor(x, s, c, h)
        vectors.append(
            [torch.cat([x, s, c], 1)[0].tolist(), torch.cat([y, h], 1)[0].tolist()]
        )
(root / "viewer/tests/vectors.json").write_text(json.dumps(vectors))
print(config["checkpoints"], len(clips), i)
