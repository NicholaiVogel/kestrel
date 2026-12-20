"""Decode CMU ASF/AMC to world joint endpoints and rotations, +X forward, +Y left, +Z up."""

from pathlib import Path
from scipy.spatial.transform import Rotation as Rot
import numpy as np, re, json, hashlib

P = Path(__file__).resolve().parents[1]
D = P / "data"
L = P / "library"
Q = P / "qa"
S = P / "runs"
S.mkdir(exist_ok=True)
clips = ["07_%02d" % j for j in range(1, 12)] + [
    "08_04",
    "08_05",
    "08_07",
    "08_10",
    "08_11",
    "02_01",
]
train = clips[:9] + clips[10:11]
dev = ["07_10"]
test = clips[11:]
xyz = lambda a: Rot.from_euler("xyz", a, degrees=True).as_matrix()


def parse(name):
    root = P / "raw"
    s = (root / (name.split("_")[0] + ".asf")).read_text()
    lines = (root / (name + ".amc")).read_text().splitlines()
    assert "axis XYZ" in s and ":DEGREES" in lines
    B = {}
    parent = {}
    channels = {}
    n = 0
    for bone in re.findall(
        r"\bbegin\s+(.*?)\s+end\b", s.split(":bonedata")[1].split(":hierarchy")[0], re.S
    ):
        z = {a.split()[0]: a.split()[1:] for a in bone.splitlines() if a.strip()}
        k = z["name"][0]
        assert z["axis"][3] == "XYZ"
        B[k] = (
            np.array(z["direction"], float) * float(z["length"][0]),
            xyz(np.array(z["axis"][:3], float)),
            z.get("dof", []),
        )
    for l in s.split(":hierarchy")[1].splitlines():
        seg = l.split()
        for c in seg[1:]:
            parent[c] = seg[0]
    for ln in lines:
        if not ln or ln[0] in "#:":
            continue
        if ln.strip().isdigit():
            n += 1
            assert int(ln) == n
            continue
        k, *a = ln.split()
        channels.setdefault(k, []).append(list(map(float, a)))
    assert len(parent) == len(B) == 30 and all(len(x) == n for x in channels.values())
    r = np.array(channels["root"])
    C = np.eye(3)[[2, 0, 1]]
    v = C @ (r[-1, :3] - r[0, :3])
    A = Rot.from_euler("z", -np.arctan2(v[1], v[0])).as_matrix() @ C
    pos = {"root": (r[:, :3] - r[0, :3] * [1, 0, 1]) @ A.T * 0.0254 / 0.45}
    R = {"root": A @ xyz(r[:, 3:])}
    for k, pa in parent.items():
        vec, basis, dof = B[k]
        ang = np.zeros((n, 3))
        for i, axis in enumerate(dof):
            ang[:, "xyz".index(axis[1])] = np.array(channels[k])[:, i]
        R[k] = R[pa] @ basis @ xyz(ang) @ basis.T
        pos[k] = pos[pa] + R[k] @ vec * 0.0254 / 0.45
    return pos, {k: w @ C.T for k, w in R.items()}, parent


if __name__ == "__main__":
    for c in clips:
        p, r, par = parse(c)
        print(
            c,
            len(p["root"]),
            p["root"][-1].round(3),
            np.percentile(p["rfoot"][:, 2], [0, 50, 100]).round(3),
            np.percentile(p["rtoes"][:, 2], [0, 50, 100]).round(3),
        )
