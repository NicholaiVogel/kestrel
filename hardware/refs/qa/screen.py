import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cad"))
from arm import *

meta = json.loads((C / "parts.json").read_text())
A.update(meta)
G.update({n: frommesh(tm.load(C / a["path"])) for n, a in meta.items()})
fixed = core() | {
    n: v
    for n, v in skin().items()
    if v.bounding_box()[2] > 75
    and abs(v.bounding_box()[1]) < 26
    and v.bounding_box()[4] < 26
}
HF.update({n: frommesh(tm.load(R / a["path"])) for n, a in hip.items() if n not in HF})
ref = h1()
print("stationary", len(fixed), len(ref), len(G))
assert not check(G) and not check(G, fixed) and not check(G, ref)


class Test:
    def __init__(self):
        self.memo = {}
        self.pairs = 0
        self.hits = {}
        self.rows = []

    def run(self, idx, x, q, base, film=False):
        L = list(x.items())
        T = L + list(base.items())
        ar = np.array([v.bounding_box() for n, v in T])
        m = len(L)
        c = np.minimum(ar[:m, None, 3:], ar[None, :, 3:]) - np.maximum(
            ar[:m, None, :3], ar[None, :, :3]
        )
        ij = np.argwhere(np.triu((c > 1e-5).all(2), 1))
        peak = 0
        bad = []
        for i, j in ij:
            n, g = T[i]
            b, h = T[j]
            u = ("fixed", "base", "swing", "upper", "lower")
            a = u.index(A[n]["group"])
            k = u.index(A[b]["group"]) if j < m else 1
            if a == k and (j < m or not film or "/" not in b):
                continue
            tag = (n, b, *q[min(a, k) - 1 : max(a, k) - 1])
            cache = not film
            if cache and tag in self.memo:
                v = self.memo[tag]
            else:
                v = (g ^ h).volume()
                self.pairs += 1
                if cache:
                    self.memo[tag] = v
            peak = max(v, peak)
            if v > 0.002:
                self.hits[n, b] = max(self.hits.get((n, b), (0, "")), (v, str(idx)))
                bad.append(n + ":" + b)
        self.rows.append([idx, *q, peak, ";".join(bad)])

    def end(self, name):
        with (Q / (name + ".csv")).open("w") as f:
            w = csv.writer(f)
            w.writerow(
                ["index", "pitch", "raise", "flex", "max_overlap_mm3", "conflicts"]
            )
            w.writerows(self.rows)
        print(
            name,
            "samples",
            len(self.rows),
            "bad",
            sum(bool(i[-1]) for i in self.rows),
            "checks",
            self.pairs,
            "max",
            max(r[-2] for r in self.rows),
            "hits",
            self.hits,
            flush=True,
        )


def grid():
    t = Test()
    base = fixed | ref
    for i, q in enumerate(
        itertools.product(
            range(-45, 71, 5),
            [0, 3, 6, 9, 12, 15, 20, 25, 30, 40, 50, 60, 65],
            range(0, 106, 5),
        )
    ):
        t.run(i, pose(q), q, base)
    t.end("grid")


def film():
    t = Test()
    f = json.loads((P / "sim/frames.json").read_text())
    angles = {
        s: np.loadtxt(P / ("sim/take-" + s + ".csv"), delimiter=",", skiprows=1)
        for s in "LR"
    }
    for j in range(150):
        legs = h1(j + 1)
        allparts = {}
        for s in "LR":
            m = np.diag([1, 1 if s == "L" else -1, 1])
            tf = {
                n: (
                    m @ Rot.from_quat(np.roll(v[3:], -1)).as_matrix(),
                    m @ np.array(v[:3]) * 1000,
                )
                for n, v in f[s][j].items()
            }
            x = {n: xf(g, *tf[A[n]["group"]]) for n, g in G.items()}
            t.run(s + str(j + 1), x, angles[s][j, 4:7], fixed | legs | allparts, True)
            allparts = {s + "/" + n: g for n, g in x.items()}
    t.end("replay")
    assert not t.hits


if __name__ == "__main__":
    for s in sys.argv[1:]:
        {"grid": grid, "film": film}[s]()
