"""Stage SOMA BVH or Kimodo SOMA30 NPZ as an isolated Kestrel candidate. Never auto-enroll it."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from primer_codec import close, encode_pose
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

# Order in the Kimodo SOMA30 skeleton. Retain only joints shared with the full SOMA rig.
JOINTS = {
    "Hips": 0,
    "Chest": 3,
    "Neck1": 4,
    "Head": 6,
    "LeftEye": 8,
    "RightEye": 9,
    "LeftArm": 11,
    "LeftForeArm": 12,
    "LeftHand": 13,
    "RightArm": 17,
    "RightForeArm": 18,
    "RightHand": 19,
    "LeftLeg": 22,
    "LeftShin": 23,
    "LeftFoot": 24,
    "LeftToeBase": 25,
    "RightLeg": 26,
    "RightShin": 27,
    "RightFoot": 28,
    "RightToeBase": 29,
}


def bvh(src):
    text = src.read_text()
    header, body = text.split("\nMOTION\n", 1)
    rows = body.splitlines()
    dt = float(rows[1].split(":")[-1])
    data = np.loadtxt(io.StringIO("\n".join(rows[2:])))
    assert data.shape[0] == int(rows[0].split(":")[-1]) and dt > 0
    stack = []
    pos = {}
    rot = {}
    offset = None
    cursor = 0
    for raw in header.splitlines():
        line = raw.split()
        if not line:
            continue
        if line[0] in ("ROOT", "JOINT"):
            name = line[1]
        elif line[0] == "End":
            name = None
        elif line[0] == "{":
            stack.append(name)
        elif line[0] == "}":
            stack.pop()
        elif line[0] == "OFFSET":
            offset = np.array(line[1:], float)
        elif line[0] == "CHANNELS":
            n = int(line[1])
            cols = line[2:]
            a = data[:, cursor : cursor + n]
            cursor += n
            assert n in (3, 6) and all(k.endswith("rotation") for k in cols[-3:])
            if n == 6:
                assert cols[:3] == ["Xposition", "Yposition", "Zposition"]
            local = Rotation.from_euler(
                "".join(k[0] for k in cols[-3:]), a[:, -3:], degrees=True
            ).as_matrix()
            delta = np.broadcast_to(offset, (len(data), 3)) + (
                a[:, :3] if n == 6 else 0
            )
            if len(stack) == 1:
                pos[name] = delta
                rot[name] = local
            else:
                parent = stack[-2]
                pos[name] = pos[parent] + np.einsum("tij,tj->ti", rot[parent], delta)
                rot[name] = rot[parent] @ local
    assert not stack and cursor == data.shape[1]
    return {k: pos[k] * 0.01 for k in JOINTS}, 1 / dt


def normalize(a):
    n = np.linalg.norm(a, axis=1, keepdims=True)
    if np.any(n < 1e-7):
        raise ValueError("Degenerate landmark pair")
    return a / n


def axes(left, up):
    x = normalize(np.cross(left, up))
    y = normalize(left)
    return np.stack((x, y, np.cross(x, y)), axis=2)


def convert(src, out, fps):
    if out.exists() or out.suffix != ".npz":
        raise ValueError("Choose a new .npz output path")
    if src.suffix.lower() == ".bvh":
        points, fps = bvh(src)
    else:
        with np.load(src, allow_pickle=False) as data:
            xyz = data["posed_joints"]
        if xyz.ndim != 3 or xyz.shape[1:] != (30, 3) or not fps:
            raise ValueError("Expected SOMA30 (frames,30,3) and --fps")
        points = {k: xyz[:, i] for k, i in JOINTS.items()}
    t = np.arange(len(points["Hips"])) / fps
    grid = np.arange(0, t[-1] + 1e-8, 1 / 120)
    if not 40 <= len(grid) <= 120 * 300:
        raise ValueError("Clip duration out of range")
    points = {k: CubicSpline(t, a[:, [2, 0, 1]])(grid) for k, a in points.items()}
    p = {"root": points["Hips"]}
    hips = points["LeftLeg"] - points["RightLeg"]
    shoulders = points["LeftArm"] - points["RightArm"]
    R = {
        "root": axes(hips, points["Chest"] - p["root"]),
        "thorax": axes(shoulders, points["Neck1"] - points["Chest"]),
        "head": axes(
            points["LeftEye"] - points["RightEye"], points["Head"] - points["Neck1"]
        ),
    }
    for side, prefix, sign in [("Right", "r", -1), ("Left", "l", 1)]:
        for key, node in [
            ("hipjoint", "Leg"),
            ("femur", "Shin"),
            ("tibia", "Foot"),
            ("clavicle", "Arm"),
            ("humerus", "ForeArm"),
            ("wrist", "Hand"),
        ]:
            p[prefix + key] = points[side + node]
        # Estimate the foot frame from toe direction and shin. Twist about the toe axis is approximate.
        front = normalize(points[side + "ToeBase"] - points[side + "Foot"])
        leg = points[side + "Shin"] - points[side + "Foot"]
        left = normalize(np.cross(leg, front))
        basis = np.stack((front, left, np.cross(front, left)), axis=2)
        # Convert the downward toe vector to a foot axis, then undo the codec's CMU roll convention.
        R[prefix + "foot"] = (
            basis
            @ Rotation.from_euler("YX", [-30, -sign * 20], degrees=True).as_matrix()
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    encode_pose(src.stem, p, R, out)
    with np.load(out, allow_pickle=False) as z:
        q = z["q"]
        assert np.isfinite(q).all() and np.isfinite(z["v"]).all()
        bad = 0
        for pose in q:
            try:
                close(pose.copy())
            except ValueError:
                bad += 1
        report = dict(
            input_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
            source_fps=fps,
            frames=len(q),
            unreachable_ankle_frames=bad,
            automatic_training=False,
        )
    out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--fps", type=float)
    a = parser.parse_args()
    convert(a.src, a.out, a.fps)
