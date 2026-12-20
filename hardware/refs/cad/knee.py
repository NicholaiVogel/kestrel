"""Relay K1. Knee-local mm; +x anterior, +y toward horn (inboard), +z proximal. No generated tooling offsets."""

from pathlib import Path
import numpy as np, manifold3d as md, trimesh as tm, csv, json

P = Path(__file__).resolve().parents[1]
C = P / "cad"
Q = P / "qa"
R = P / "refs"
M = md.Manifold
D = 48.0
offset = -2.6
radius = 10.0
clock = -36.0
origin = np.array([0.0, 22.8, 99.9])
d = np.load(R / "form.npz")


def frommesh(t):
    g = M(
        md.Mesh64(
            np.ascontiguousarray(t.vertices, dtype=np.float64),
            np.ascontiguousarray(t.faces, dtype=np.uint64),
        )
    )
    assert g.status() == md.Error.NoError
    return g


def ref(n):
    return frommesh(tm.Trimesh(d[n + "v"] - origin, d[n + "f"])).mirror((0, 1, 0))


def stock(n):
    return frommesh(
        tm.load(R / ("L_knee_" + n + ".stl")).apply_translation([0, -22.5, -69])
    )


def mesh(g):
    a = g.to_mesh64()
    return tm.Trimesh(a.vert_properties[:, :3], a.tri_verts, process=False)


def box(x, y, z, i, j, k):
    return M.cube((i, j, k), True).translate((x, y, z))


def cy(x, y, z, r, h):
    return M.cylinder(h, r, r, 48, True).rotate((-90, 0, 0)).translate((x, y, z))


def hull(*a):
    return M.batch_hull(list(a))


def union(*a):
    return M.batch_boolean(list(a), md.OpType.Add)


def tube(x, y, z, r, h, bore):
    return cy(x, y, z, r, h) - cy(x, y, z, bore, h + 1)


def spin(obj, q):
    return obj.rotate((0, q, 0))


def point(q):
    a = np.radians(q + clock)
    return radius * np.cos(a), -radius * np.sin(a)


def at(g, n, q):
    x, z = point(q)
    if n == "rod":
        return g.translate((x, 0, z))
    if n == "rotor":
        return spin(g, q + clock).translate((0, 0, D))
    if n == "calf":
        return spin(g, q)
    return g


A = {}
G = {}


def add(n, b, g, mat="carbon", density=1.15, kind="print", grams=None):
    g = g.simplify(0.0004)
    assert g.status() == md.Error.NoError and g.volume() > 0, (n, g.status())
    if kind == "print":
        assert len(g.decompose()) == 1, (n, [a.volume() for a in g.decompose()])
    G[n] = g
    A[n] = dict(
        group=b,
        material=mat,
        kind=kind,
        mass_g=round(grams if grams != None else g.volume() * density * 0.001, 4),
    )


def buy(n, b, g, mat="metal", rho=7.8, grams=None):
    add(n, b, g, mat, rho, "stock", grams)


def build():
    # Through-pin and two plain sleeves. 10 mm wide femoral tongue; thrust washers laterally retain the fork.
    t = cy(0, 0, 0, 7.4, 10) + hull(
        box(0, 0, 4, 11, 10, 3),
        box(0, 0, 19, 13.6, 10, 3),
        box(0, 0, 32.6, 16, 10, 2.6),
    )
    t -= cy(0, 0, 0, 2.56, 18)
    t -= hull(cy(0, 0, 24.2, 2.5, 30), cy(0, 0, 26.7, 3.1, 30))
    # MG90 slides in from +Y without the crank fitted. Two lug screws face +Y.
    motor = stock("MG").translate((0, offset, D))
    buy("MG90", "fixed", motor, "black", grams=13.4)
    for u in (-8, 19):
        block = box(0, offset - 6.0, D + u, 16.8, 14.8, 3.15) - cy(
            0, offset - 2, D + u, 0.85, 14
        )
        t += block
        buy(
            ("top" if u > 0 else "bottom") + "-lug",
            "fixed",
            cy(0, offset + 4.35, D + u, 1.85, 1.5)
            + cy(0, offset + 2.55, D + u, 0.98, 2.3)
            + cy(0, offset - 1.6, D + u, 0.8, 6),
            "metal",
        )
    for s in [-1, 1]:
        wall = box(s * 7.5, offset - 6, D + 5.5, 2.25, 14.8, 27) - hull(
            box(s * 7.5, offset - 6, D + 5.5, 6, 9.4, 14),
            box(s * 7.5, offset - 6, D + 5.5, 6, 5.4, 20),
        )
        t += wall
    # Buttresses stay on the back side of the case. Flat end of carrier is the bench clamp land.
    t += hull(box(0, 0, 31, 13.5, 10, 3), box(0, offset - 6.0, 39.6, 16.5, 14.8, 1.6))
    t -= cy(0, offset - 2, 40, 0.85, 14)
    for s in [-1, 1]:
        # Wire exit at the upper (long) end of the case, slot in back edge of crosspiece.
        t -= box(0, -15, 67, 7, 12, 12)
        buy(
            ("in" if s == 1 else "out") + "-bush",
            "fixed",
            tube(0, s * 3, 0, 2.5, 4, 1.52),
            "bronze",
            8.5,
        )
        buy(
            ("in" if s == 1 else "out") + "-shim",
            "calf",
            tube(0, s * 5.27, 0, 3.8, 0.45, 1.6),
            "metal",
            1.42,
        )
    # side rails extended above upper lug as bench datums
    for s in (-1, 1):
        t += box(s * 6.15, -6, 71, 4.6, 10, 9)
    t += box(0, -4, 74, 16.8, 6, 3)
    t -= box(0, 9.4, 53.5, 12.6, 21.2, 33.2)
    t -= box(0, 12, 40, 5, 23, 4.25)
    t -= box(0, -20, 52, 30, 11.8, 40)
    for x, z, seat, outer in [(0, 18, -8.25, -14.2), (-6, 71, -14.1, -19.9)]:
        t += cy(x, (seat - 3) / 2, z, 3.15, -3 - seat)
        t -= cy(x, seat + 3.6, z, 0.835, 8.6)
        buy(
            ("lower" if not x else "upper") + "-panel-screw",
            "fixed",
            cy(x, outer - 0.73, z, 1.87, 1.46) + cy(x, outer + 5, z, 0.815, 10),
            "metal",
        )
    add("01-carrier", "fixed", t)
    # Double shear yoke: one-piece crank, moving shin adapter and two cheeks, pivot flush.
    leg = box(0, 0, -15.4, 11, 18.2, 3.2)
    for s in (-1, 1):
        leg += hull(cy(0, s * 7.4, 0, 8.2, 3.4), box(0, s * 7.4, -14.8, 11, 3.4, 3.6))
    leg += spin(hull(cy(0, 7.4, 0, 6, 3.4), cy(10, 7.4, 0, 3.4, 3.4)), clock)
    leg += spin(tube(10, 11, 0, 3.35, 5.8, 0.69), clock)
    leg -= spin(cy(10, 10, 0, 0.70, 14), clock)
    leg -= cy(0, 0, 0, 1.55, 40)
    # Trial shank spar and a removable shield.
    leg += hull(box(-1.55, 0, -16.3, 8.2, 15, 3), box(-1.55, 0, -33, 8.0, 9, 3))
    leg += hull(box(-1, 0, -30, 9, 9, 7), box(-2, 0, -60, 8, 9, 6)) - hull(
        cy(-1, 0, -38, 2, 20), cy(-1.4, 0, -49, 2.05, 20)
    )
    for x, z, face, seat in [(0, -26, -13.55, -7.4), (-2, -56, -11.7, -6.1)]:
        leg += cy(x, (seat + 1) / 2, z, 3.25, 1 - seat)
        leg -= cy(x, seat + 3.5, z, 0.84, 8)
        buy(
            ("calf" if not x else "shin") + "-screw",
            "calf",
            cy(x, face - 0.73, z, 1.87, 1.46) + cy(x, face + 5, z, 0.815, 10),
            "metal",
        )
    sabre = ref("Sabre")
    inset = sabre.translate((6, 0, 0)).scale((0.9, 0.89, 1)).translate((-6, 0, 0))
    # Cutback for deep flexion. Open on rear/interior; local pads land against outer face of spar.
    cap = (sabre - inset) ^ box(0, -14, -45, 55, 32, 49)
    cap -= box(11, 3, -22, 18, 26, 8)
    # Raised, vented shin dart. Leave a rear return wrapping around the open inner face.
    dart = ref("Shin ridge") ^ box(11, 0, -36, 18, 15, 54)

    cap += dart
    cap += hull(box(10.1, 0, -28, 1.4, 4, 3), box(6.7, 0, -26, 2.4, 3.6, 3))
    cap -= hull(
        *[
            M.cylinder(15, r, r, 24, True).rotate((0, 90, 0)).translate((12, 0, z))
            for z, r in [(-18, 1.25), (-39, 1.2)]
        ]
    )
    for x, z, face, seat in [(0, -26, -13.55, -7.4), (-2, -56, -11.7, -6.1)]:
        cap += cy(x, (face + seat) / 2, z, 3.12, seat - face)
        cap -= cy(x, -10, z, 1.14, 23)
    add("08-sabre", "calf", cap, "opal", 1.21)
    lid = (sabre - inset) ^ box(0, 14.6, -45, 55, 24, 49)
    lid -= box(11, 3, -22, 18, 26, 8)
    lid -= hull(
        *[
            dart.translate(v)
            for v in [
                (0, 0.9, 0),
                (0, -0.6, 0),
                (-0.85, 0, 0),
                (0, 0, -0.9),
                (0, 0, 0.9),
            ]
        ]
    )
    for x, z, face, seat in [(0, -26, 13.55, 7.4), (-2, -56, 11.7, 6.1)]:
        leg += cy(x, (seat + 1) / 2, z, 3.25, seat - 1)
        leg -= cy(x, seat - 2.75, z, 0.84, 6.1)
        lid += cy(x, (face + seat) / 2, z, 3.12, face - seat)
        lid -= cy(x, 10, z, 1.14, 23)
        buy(
            ("medial-calf" if not x else "medial-shin") + "-screw",
            "calf",
            cy(x, face + 0.73, z, 1.87, 1.46) + cy(x, face - 4, z, 0.815, 8),
            "metal",
        )
    add("09-return", "calf", lid, "opal", 1.21)
    add("02-rocker", "calf", leg)
    buy("axle", "calf", cy(0, 0, 0, 1.50, 18))
    # Static pressed covers with simulated thrust retention: caps bond to yoke faces, not to pin or bearing.
    for s, n in [(-1, "outer"), (1, "inner")]:
        g = (
            cy(0, s * 9.85, 0, 7.5, 1.5)
            + cy(0, s * 10.78, 0, 4.85, 0.6)
            + tube(0, s * 10.92, 0, 6.5, 0.94, 5.45)
            - cy(0, s * 11.15, 0, 2.95, 1.26)
        )
        if s == 1:
            g -= spin(cy(10, 10, 0, 3.78, 18), clock)
        add(("03-" if s < 0 else "04-") + n + "-cap", "calf", g, "red", 1.21)
    horn = spin(stock("horn"), -90).translate((0, offset, 0)) - cy(10, 13, 0, 0.7, 9)
    buy("single-arm", "rotor", horn, "carbon", grams=0.65)
    buy("spline-screw", "rotor", cy(0, offset + 17.45, 0, 2.12, 1.6))
    # 2.0 mm link and replaceable 2.30 OD shoulder bushings; upper and lower lands engraved in notes.
    rod = hull(cy(0, 15.45, 0, 3.25, 2), cy(0, 15.45, D, 3.25, 2))
    for z, name, land in [(0, "knee", 13.9), (D, "horn", 14.0)]:
        rod -= cy(0, 15.45, z, 1.245, 6)
        buy(
            name + "-spacer",
            "rod",
            tube(0, (land + 16.76) / 2, z, 1.15, 16.76 - land, 0.842),
            "bronze",
            8.5,
        )
        buy(
            name + "-washer",
            "rod",
            tube(0, (land + 14.35) / 2, z, 2, (14.35 - land), 1.2),
            "metal",
            1.42,
        )
        buy(
            name + "-screw",
            "rod",
            cy(0, 17.31, z, 1.88, 1.1)
            + cy(0, 15.38, z, 0.8, 2.76)
            + cy(0, 13.22, z, 0.67, 1.58),
            "metal",
        )
    # Skin lifted from the approved mesh. Contract transverse sections without scaling their heights.
    outer = ref("Thigh shield")
    inner = outer.translate((0, 2, 0)).scale((0.915, 0.915, 1)).translate((0, -2, 0))

    # The scoop follows the servo entry side of the fairing. Narrow at the ends, full at midspan.
    def mask(table):
        return union(
            *[
                hull(
                    box(0, (a - 30) / 2, z, 60, 30 + a, 0.08),
                    box(0, (b - 30) / 2, w, 60, 30 + b, 0.08),
                )
                for (z, a), (w, b) in zip(table, table[1:])
            ]
        )

    window = mask(
        [
            (10.5, 1.2),
            (22, 6),
            (36, 9.5),
            (53, 9.5),
            (64, 5.1),
            (71, -0.5),
            (78, -5),
            (89, -10.3),
            (96, -13),
        ]
    )
    shell = (outer - inner) ^ window
    for x, z, seat, face in [(0, 18, -8.25, -14.2), (-6, 71, -14.1, -19.9)]:
        shell += cy(x, (face + seat) / 2, z, 3.05, seat - face)
        shell -= cy(x, -13, z, 1.16, 22)
        shell -= cy(x, face - 5, z, 2.3, 10)
    add("07-blade", "fixed", shell, "opal", 1.21)
    add("05-tie", "rod", rod, "metal", 1.56, "cut")
    add("06-trial-tie", "rod", rod, "carbon", 1.15, "alternate")


def export():
    (C / "print").mkdir(exist_ok=True)
    (C / "stock").mkdir(exist_ok=True)
    for n, a in A.items():
        g = G[n]
        t = mesh(g)
        path = ("stock" if a["kind"] == "stock" else "print") + "/" + n + ".stl"
        t.export(C / path)
        u = tm.load(C / path)
        assert u.is_volume, (n, u.is_watertight, u.euler_number)
        assert len(u.split(only_watertight=False)) == 1, n
        G[n] = frommesh(u)
        a["path"] = path
        a["bbox_zero_mm"] = list(at(G[n], a["group"], 0).bounding_box())
        a["center_local_mm"] = u.center_mass.tolist()
    (C / "assembly.json").write_text(json.dumps(A, indent=1))
    print(
        "assembled g", sum(a["mass_g"] for a in A.values() if a["kind"] != "alternate")
    )


if __name__ == "__main__":
    build()
    export()
