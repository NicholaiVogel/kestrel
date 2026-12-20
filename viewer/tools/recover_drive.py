"""Rebuild a PyTorch state dict from the tested browser arrays; no training data required."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training/gpu"))
from arc_net import Arc
from command_net import Actor
from course import Course
from storm import Storm
from transitions import Transition


def recover(output, parent=False, arc=False, course05=False, storm=False, early=False):
    folder = ROOT / "viewer/public/drive"
    meta = json.loads(
        (
            folder
            / (
                "storm192.json"
                if early
                else "storm.json"
                if storm
                else "arc.json"
                if arc
                else "course05.json"
                if course05
                else "drive.json"
            )
        ).read_text()
    )
    raw = (folder / meta["asset"]).read_bytes()
    if meta["asset"] != "command-" + hashlib.sha256(raw).hexdigest()[:12] + ".bin":
        raise ValueError("Weight file hash mismatch")
    data = np.frombuffer(raw, dtype="<f4")
    assert np.isfinite(data).all() and len(data) == meta["weights"]
    actor = Arc(Transition(Actor()))
    if meta.get("course"):
        actor = Course(actor)
    if storm:
        assert not parent
        actor = Storm(actor)
    state = actor.state_dict()
    for key, val in state.items():
        if storm:
            key = (
                key[7:] if key.startswith("parent.") else key.replace("head.", "storm.")
            )
        start, n = meta["offsets"][key.removeprefix("straight.")]
        assert val.numel() == n
        val.copy_(torch.from_numpy(data[start : start + n].copy()).reshape_as(val))
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("xb") as f:
        torch.save(actor.straight.state_dict() if parent else state, f)
    print("Restored", output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--parent", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--arc", action="store_true", help="Use Command 04")
    group.add_argument("--course05", action="store_true", help="Use Command 05")
    group.add_argument("--storm", action="store_true")
    group.add_argument("--early", action="store_true", help="Restore Storm 192")
    a = p.parse_args()
    recover(a.output, a.parent, a.arc, a.course05, a.storm or a.early, a.early)
