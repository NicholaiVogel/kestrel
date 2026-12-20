from knee import *
from scipy.spatial.transform import Rotation as Rot
from math import sin, cos, acos, atan2, sqrt, radians, degrees

I = np.eye(3)
O = np.zeros(3)
sides = [(-1, "A"), (1, "B")]


def ry(a):
    return Rot.from_euler("y", a, degrees=True).as_matrix()


def rx(a):
    return Rot.from_euler("x", a, degrees=True).as_matrix()


def xf(g, R=I, t=O):
    return g.transform(np.c_[R, t])


def cx(x, y, z, r, h):
    return cy(0, 0, 0, r, h).rotate((0, 0, 90)).translate((x, y, z))


def cz(x, y, z, r, h):
    return M.cylinder(h, r, r, 48, True).translate([x, y, z])


def ball(p, r):
    return M.sphere(r, 20).translate(p)


def Rto(v):
    v = v / np.linalg.norm(v)
    a = np.cross(I[2], v)
    return Rot.from_rotvec(
        a * acos(np.clip(v[2], -1, 1)) / max(np.linalg.norm(a), 1.0e-12)
    ).as_matrix()


SX = 1.0
sy = -1.65
rad = 10
rootY = 19.0
footY = 13.1
footX = -9.7
footZ = -4.1
Z = {-1: 34.0, 1: 51.0}


def shaft(s):
    return np.array([SX, s * rootY, Z[s]])


def anchor(s):
    return np.array([footX, s * footY, footZ])


def length(s):
    return np.linalg.norm(shaft(s) - [rad, 0, 0] - anchor(s))


def solve(p, r):
    pitch = ry(p)
    foot = pitch @ rx(r)
    tr = {"shin": (I, O), "cross": (pitch, O), "shoe": (foot, O)}
    angles = []
    for s, n in sides:
        a = foot @ anchor(s)
        u = shaft(s) - a
        c = (length(s) ** 2 - u @ u - rad**2) / (2 * rad)
        z = c / np.hypot(u[0], u[2])
        if abs(z) > 1:
            raise ValueError((p, r, n, z))
        ang = degrees(atan2(u[0], u[2]) + np.arcsin(z))
        angles.append(ang)
        rot = ry(ang)
        top = shaft(s) - rot[:, 0] * rad
        assert abs(np.linalg.norm(top - a) - length(s)) < 1e-7
        tr["horn" + n] = (rot, shaft(s))
        tr["tie" + n] = (Rto(top - a), a)
    return tr, np.array(angles)


def shoe():
    # Crossed axes use an uninterrupted pitch pin and two blind roll trunnions.
    g = box(0, 0, 0, 9.8, 10, 9.6) - cy(0, 0, 0, 1.55, 18)
    for s, n in sides:
        g -= cx(s * 4.9, 0, 0, 1.04, 5.6)
        buy(
            "roll-" + n,
            "cross",
            cx(s * 5.5, 0, 0, 1, 6.5) + cx(s * 9.23, 0, 0, 1.9, 0.98),
        )
    add("11-cross", "cross", g)
    buy("pitch-axle", "cross", cy(0, 0, 0, 1.5, 17.8))
    for s, n in sides:
        buy(
            "pitch-collar" + n,
            "cross",
            tube(0, s * 9.55, 0, 3.9, 1.3, 1.39) - cy(0, s * 9.8, 0, 1.5, 3),
            "red",
            1.35,
        )

    def plan(z, h, shrink=0):
        return hull(
            *[
                cz(x, y * s, z, r - shrink, h)
                for x, y, r in [
                    (-15, 5.4, 4.2),
                    (-7, 7, 4.3),
                    (16, 7.5, 4.45),
                    (31, 6.6, 4.4),
                    (37, 4.8, 4.3),
                ]
                for s in [-1, 1]
            ]
        )

    deck = plan(-16.05, 2.3)
    for s, n in sides:
        deck += hull(cx(s * 7, 0, 0, 4, 3), box(s * 7, 0, -15.1, 3, 11, 2))
        deck -= cx(s * 7, 0, 0, 1.14, 5)
        deck += hull(
            box(-10, s * 7.6, -15.15, 8, 6, 2), cy(footX, s * 6.65, footZ, 3.2, 3.9)
        )
        deck -= cy(footX, s * 7, footZ, 0.84, 7)
        buy(
            n + "-ball-foot",
            "shoe",
            ball(anchor(s), 1.95)
            + cy(footX, s * 10.1, footZ, 0.76, 3.5)
            + cy(footX, s * 6.7, footZ, 0.8, 3.9),
        )
    for x in [0, 13, 25]:
        deck -= hull(cz(x, -4, -16, 2.55, 6), cz(x, 4, -16, 2.55, 6))
    for s in (-1, 1):
        deck += box(19, s * 8, -14.35, 39, 2.4, 2.4)
    add("12-deck", "shoe", deck)
    pad = plan(-18.05, 1.7, 0.15) - box(0, 0, -18.6, 8, 28, 1.3)
    for x in [-16, -12, -8, 7, 11, 15, 19, 23, 27, 31, 35, 39]:
        pad -= box(x, 0, -18.87, 0.8, 32, 0.81)
    add("13-tread", "shoe", pad, "black", 1.16)
    # Thin bonded nose shell with shallow ribs supporting the toe skin.
    toe = ref("Toe wing").translate((0, 0, 81))
    cap = ref("Toe cap").translate((0, 0, 81))
    toe = (toe + cap) ^ box(29, 0, -6.9, 35, 32, 16)
    toe -= (
        toe.translate((-27, 0, 15)).scale((0.93, 0.87, 0.89)).translate((27, 0, -16.1))
    )
    toe -= box(20, 0, -17, 55, 32, 4.22)
    for s in (-1, 1):
        toe += box(21, s * 8, -12.15, 18, 2.35, 2)
    toe += box(34, 0, -14, 8, 14, 1.8)
    toe -= deck
    add("14-toe", "shoe", toe, "opal", 1.21)
    heel = ref("Heel guard").translate((0, 0, 81)) ^ box(-18, 0, -10, 7.6, 16, 10.2)
    heel -= box(-14, 0, -9, 6, 12, 10.1)
    heel += box(-16.8, 0, -13.3, 3.5, 14, 3.2)
    heel -= deck
    add("15-heel", "shoe", heel, "opal", 1.21)


def drive():
    # Offset, opposed spline faces. Original MG cases and ears.
    for s, n in sides:

        def motor(g):
            g = spin(g, -90)
            return (g if s == 1 else g.mirror((0, 1, 0))).translate((SX, s * sy, Z[s]))

        buy("motor-" + n, "shin", motor(stock("MG")), "black", grams=13.4)
        for x, label in [(-19, "aft"), (8, "fore")]:
            buy(
                n + "-" + label,
                "shin",
                cy(SX + x, s * (sy + 4.35), Z[s], 1.85, 1.5)
                + cy(SX + x, s * (sy + 2.55), Z[s], 0.98, 2.3)
                + cy(SX + x, s * (sy - 1.6), Z[s], 0.80, 6),
            )
        g = spin(stock("horn"), 90)
        g = (g if s == 1 else g.mirror((0, 1, 0))).translate((0, s * (sy - rootY), 0))
        g -= cy(-rad, -s * 4, 0, 0.84, 8)
        buy("arm-" + n, "horn" + n, g, "carbon", grams=0.65)
        buy("hub-" + n, "horn" + n, cy(0, s * (sy - rootY + 17.45), 0, 2.1, 1.6))
        buy(
            "ball-" + n,
            "horn" + n,
            ball((-rad, 0, 0), 1.95)
            + cy(-rad, -s * 2.8, 0, 0.79, 2.58)
            + cy(-rad, -s * 4.8, 0, 0.8, 1.58),
        )
        L = length(s)
        bar = cz(0, 0, L / 2, 0.95, L - 4.8)
        for z in (0, L):
            bar += (
                ball((0, 0, z), 3.04)
                - ball((0, 0, z), 2.05)
                - cy(0, -s * 2.25, z, 1.84, 4.5)
            )
        buy("pushrod-" + n, "tie" + n, bar, "red", 1.85)
    # Replace K1 test spar. Keep K1 fork geometry at upper end.
    fork = G["02-rocker"] ^ box(0, 0, 83, 45, 45, 38)
    for s, n in sides:
        fork += hull(cy(0, s * 7.4, 0, 5.25, 3), box(0, s * 7.4, 15, 8, 3, 3)) - cy(
            0, s * 7.4, 0, 1.6, 5
        )
    fork += box(0, 0, 15, 9, 17.8, 3)
    # Fore spine tied to aft rail via three cross members. Lug holes open from opposite sides.
    for z in [24, 42, 60]:
        fork += box(-5, 0, z, 26, 11, 2.65)
    for x in [9, -18]:
        for s, n in sides:
            fork += box(x, -s * 5.65, Z[s], 3.3, 10.80, 17.8) - cy(
                x, -s * 6, Z[s], 0.84, 16
            )
    fork += hull(box(0, 0, 15, 8, 9, 2), box(2, 0, 24, 13, 9, 2))
    fork += hull(box(1, 0, 60, 12, 11, 2), box(0, 0, 65, 10, 15, 2))
    # Split outer shroud. Station coordinates are ankle-local, ellipse with chamfered shoulders.
    fork += box(0, 0, 19, 10, 10, 8)

    def skin(k):
        def ring(z, x, w, b):
            tt = np.arange(48) * np.pi / 24
            u = np.column_stack((np.cos(tt), np.sin(tt)))
            u = np.sign(u) * abs(u) ** 0.68
            return M.hull_points(
                np.array(
                    [
                        [x + a * (w - k), c * (b - k), z + l]
                        for a, c in u
                        for l in [-0.06, 0.06]
                    ]
                )
            )

        rings = [
            ring(*row)
            for row in [
                (10, -2, 9, 9.5),
                (20, -3, 12, 11.5),
                (25, -4, 19.6, 18.4),
                (44, -5, 20.4, 18.65),
                (55, -5, 20.2, 18.55),
                (62, -4, 19, 17.8),
                (70, -4, 14, 15),
                (75, -5, 10, 13),
            ]
        ]
        return union(*[hull(a, b) for a, b in zip(rings, rings[1:])])

    shell = skin(0) - skin(1.4)
    shell -= box(-14, 0, 73, 29, 45, 22)
    shell -= box(0, 0, 76, 60, 50, 16)
    shell -= box(0, 0, 8, 55, 50, 17.5)
    shell -= box(-23, 0, 39, 24, 48, 59)
    for s, n in sides:
        cover = shell ^ box(0, s * 15.55, 40, 75, 29, 90)
        # Motion window with a rounded relief at the horn and an open rear edge.
        cover -= hull(cy(1, s * 17, Z[s], 5.55, 17), cy(-19, s * 17, Z[s] - 4, 8.1, 17))
        cover -= box(-13, s * 20, (Z[s] + 5.5) / 2, 23, 24, Z[s] + 5)
        cover -= box(-12, s * 16, 49, 19, 30, 30)
        cover -= hull(cx(12, s * 4, 32, 1.05, 9), cx(12, s * 4, 55, 1.05, 9))
        for z, seat, face in [(20, 7.5, 14.4), (61, 8.1, 18.4)]:
            fork += cy(0, s * seat / 2, z, 3.0, seat)
            fork -= cy(0, s * (seat - 2), z, 0.835, 6)
            cover += cy(0, s * (face + seat) / 2, z, 3, face - seat)
            cover -= cy(0, s * face, z, 1.12, 31)
            buy(
                "guard-" + n + str(z),
                "shin",
                cy(0, s * (face + 0.7), z, 1.85, 1.4)
                + cy(0, s * (seat - 1.8), z, 0.8, 3.6)
                + cy(0, s * (seat + face) / 2, z, 0.94, face - seat),
            )
        cover = max(cover.decompose(), key=lambda a: a.volume())
        add("16-blade" if s < 0 else "17-return", "shin", cover, "opal", 1.21)
    add("10-chassis", "shin", fork)


def init():
    build()
    for n in list(A):
        if (
            A[n]["group"] == "calf"
            and n != "02-rocker"
            and n not in ("axle", "03-outer-cap", "04-inner-cap", "out-shim", "in-shim")
            or A[n]["kind"] == "alternate"
        ):
            A.pop(n)
            G.pop(n)
        elif A[n]["group"] == "calf":
            A[n]["group"] = "shin"
            G[n] = G[n].translate((0, 0, 81))
    shoe()
    drive()
    A.pop("02-rocker")
    G.pop("02-rocker")


def parts(p=0, r=0, k=0):
    tr, ang = solve(p, r)
    tr.update({n: (ry(-k), np.array([0, 0, 81.0])) for n in ["fixed", "rod", "rotor"]})
    return {n: xf(at(g, A[n]["group"], k), *tr[A[n]["group"]]) for n, g in G.items()}


def save():
    (C / "stock").mkdir(exist_ok=True)
    (C / "print").mkdir(exist_ok=True)
    for n, g in list(G.items()):
        a = A[n]
        path = ("print/" if a["kind"] == "print" else "stock/") + n + ".stl"
        t = mesh(g)
        t.export(C / path)
        u = tm.load(C / path)
        assert u.is_volume and len(u.split(only_watertight=False)) == 1, (
            n,
            u.is_volume,
            len(u.split(only_watertight=False)),
        )
        G[n] = frommesh(u)
        a["path"] = path
        a["center_local_mm"] = u.center_mass.tolist()
    for n, g in parts().items():
        A[n]["bbox_zero_mm"] = list(g.bounding_box())
    (C / "assembly.json").write_text(json.dumps(A, indent=1))
    print("assembled g", sum(a["mass_g"] for a in A.values()), len(A))
    print("lengths", [length(s) for s, n in sides])
    print(
        {
            g: round(sum(a["mass_g"] for a in A.values() if a["group"] == g), 4)
            for g in sorted({a["group"] for a in A.values()})
        }
    )


if __name__ == "__main__":
    init()
    save()
