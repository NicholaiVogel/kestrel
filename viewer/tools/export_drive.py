"""Export a local experimental command actor. No clip features or rollouts in the asset."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training/gpu"))
from one import One
from arc_net import Arc
from course import Course, unpack, RATE as COURSE_RATE
from storm import Storm, restore
from compass import Compass
from vector import restore as load_compass
from steering import RATE
from transitions import Transition


@torch.no_grad()
def export(path, folder, landing=None, early=False, ladder=False):
    data = torch.load(path, map_location="cpu", weights_only=True)
    one = "tags" in data
    if ladder and not one:
        raise ValueError("Curriculum requires the single One actor")
    model = (
        One()
        if one
        else load_compass(data)
        if "adapter" in data
        else restore(data)
        if "parent.head.weight" in data
        else unpack(data)
    )
    if one:
        assert not early and not landing
        model.load_state_dict(data)
    assert isinstance(model, (Transition, Arc, Course, Storm, Compass, One))
    multi = isinstance(model, (Storm, Compass, One))
    folder.mkdir(exist_ok=True, parents=True)
    arrays = []
    offsets = {}
    start = 0
    for key, tensor in model.state_dict().items():
        if one:
            key = (
                key.removesuffix("_l0")
                .replace("limb.", "pose.")
                .replace("readout.2.", "out.")
            )
            if key.startswith("out."):
                tensor = tensor[:20]
        if isinstance(model, Storm):
            key = (
                key[7:] if key.startswith("parent.") else key.replace("head.", "storm.")
            )
        key = key.removeprefix("omni.").removeprefix("straight.")
        a = tensor.numpy().astype("<f4").ravel()
        assert np.isfinite(a).all()
        offsets[key] = [start, len(a)]
        start += len(a)
        arrays.append(a)
    scale = np.array(
        [0.32, 0.32, 0.92, 1.15, 0.69, 0.69] * 2
        + [0.85, 0.50, 0.84] * 2
        + [0.65, 0.46],
        dtype="<f4",
    )
    meta = json.loads((ROOT / "viewer/public/lab.json").read_text())
    neutral = np.array(meta["neutral"], dtype="<f4")
    offsets["neutral"] = [start, 20]
    offsets["scale"] = [start + 20, 20]
    arrays.extend((neutral, scale))
    if one:
        offsets["offset"] = offsets.pop("neutral")
        for key, array in [("high", neutral + scale), ("low", neutral - scale)]:
            offsets[key] = [sum(map(len, arrays)), len(array)]
            arrays.append(array)
    raw = np.concatenate(arrays).tobytes()
    digest = hashlib.sha256(raw).hexdigest()
    name = "command-" + digest[:12] + ".bin"
    (folder / name).write_bytes(raw)
    info = dict(
        weights=len(raw) // 4,
        offsets=offsets,
        asset=name,
        drive=True,
        source=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    if isinstance(model, Arc):
        info["yawRate"] = RATE
    if isinstance(model, Course):
        info.update(yawRate=COURSE_RATE, course=True)
    if isinstance(model, Storm):
        info.update(yawRate=COURSE_RATE, course=True, storm=True)
    variant = "storm192" if early else "storm"
    if isinstance(model, Compass):
        info.update(yawRate=0.4, course=True, omni=True)
        variant = "fuse" if "sense" in data else "omni"
    if one:
        variant = "ladder" if ladder else "one"
        info.update(one=True, omni=True, yawRate=0.42)
    if early:
        assert isinstance(model, Storm) and not landing
    if landing:
        params = json.loads(landing.read_text())
        assert (
            isinstance(model, (Course, Storm, Compass))
            and params.get("actor", name) == name
        )
        params["actor"] = name
        (folder / (variant + "-brake.json" if multi else "landing.json")).write_text(
            json.dumps(params, separators=(",", ":")) + "\n"
        )
        info["landing"] = True
    (folder / (variant + ".json" if multi else "drive.json")).write_text(
        json.dumps(info, indent=2) + "\n"
    )
    gen = torch.Generator().manual_seed(3167)
    h = torch.zeros(1, 1, 64 if one else 96)
    vectors = []
    for i in range(27 if multi else 12):
        x = torch.randn(1, 1, 100, generator=gen)
        x[0, 0, 97:] = torch.tensor([float(i % 2), 0.0, 0.0])
        if isinstance(model, Arc) and i % 2:
            x[0, 0, 99] = RATE * ((i % 3) - 1)
        if isinstance(model, Course):
            x[0, 0, 99] = COURSE_RATE * ((i % 3) - 1) if i % 2 else 0
            x = torch.cat((x, torch.randn(1, 1, 1, generator=gen) * 0.4), -1)
        if multi:
            x[0, 0, 97:] = torch.tensor(
                [[-0.65, 0.0, 1.0][i // 9], 0.6 * ((i // 3) % 3 - 1), 0.4 * (i % 3 - 1)]
            )
            x = torch.cat((x, torch.randn(1, 1, 1, generator=gen) * 0.4), -1)
        if one:
            x = x[:, :, :100]
        y, h = model(x, h)
        y = y[:, :, :20]
        expected = np.r_[neutral + scale * y[0, 0].numpy().clip(-1, 1), h[0, 0].numpy()]
        vectors.append([x.flatten().tolist(), expected.tolist()])
    (folder / (variant + "-vectors.json" if multi else "vectors.json")).write_text(
        json.dumps(vectors) + "\n"
    )
    print(name, len(raw), info["source"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--folder", type=Path, default=ROOT / "viewer/public/drive")
    p.add_argument("--landing", type=Path)
    p.add_argument(
        "--early", action="store_true", help="Export the 192-update comparison"
    )
    p.add_argument(
        "--ladder", action="store_true", help="Export the revised One curriculum"
    )
    a = p.parse_args()
    export(a.source, a.folder, a.landing, a.early, a.ladder)
