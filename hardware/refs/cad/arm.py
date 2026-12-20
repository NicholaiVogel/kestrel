"""Swing S1, left arm assembly mm in C1 datum, right is Y-reflected."""

from torso import *

Y = 68.0
Z = 73.0
E = 26.0
W = E - 43.0
shoulder = np.array([0.0, Y, Z])
elbow = np.array([0.0, Y, E])
p0 = np.array([0.0, 40.0, Z])
axes = {
    "P": (ry(180), p0),
    "R": (np.array([[0.0, 1, 0], [1, 0, 0], [0, 0, -1]]), shoulder + [-3, 0, 0]),
    "E": (I, elbow),
}


def Mpose(n, g):
    return xf(g, *axes[n])


def cradle(n, body, hgroup, turn=0):
    tr = lambda g: Mpose(n, g)
    buy(n + "-MG", body, tr(stock("MG")), "black", grams=13.4)
    mount = box(0, -5.1, 5.5, 13, 11.4, 29) - box(0, -4.8, 5.5, 15, 13.5, 23.6)
    for z, id in [(-8, "near"), (19, "far")]:
        mount += box(0, -4.2, z, 12.8, 11.2, 3.65)
        mount -= cy(0, -3, z, 0.84, 14)
        buy(
            n + "-" + id,
            body,
            tr(
                cy(0, 4.35, z, 1.85, 1.5)
                + cy(0, 2.55, z, 0.98, 2.3)
                + cy(0, -1.6, z, 0.8, 6)
            ),
        )
    for s in [-1, 1]:
        mount += box(s * 7.45, -5.4, 5.5, 2.1, 12, 28.5) - hull(
            box(s * 7, -5.2, 5.5, 5, 7.1, 15), box(s * 7, -5.2, 5.5, 5, 4, 20)
        )
        mount += box(s * 5.75, -5.0, 5.5, 3.2, 10.1, 28) - box(
            0, -5.3, 5.5, 13, 15, 23.6
        )
    # captive horn pocket; head access through bridge. One service screw through arm.
    hn = stock("horn") - cy(0, 15, -8, 0.715, 6)
    coupler = hull(cy(0, 17.36, 0, 6.1, 4.28), cy(0, 17.36, -9, 4.7, 4.28))
    coupler -= cy(0, 15, 0, 4.1, 4)
    coupler -= cy(0, 18, 0, 2.52, 6)
    coupler -= box(0, 15, -6.1, 5.05, 4, 12.4)
    coupler -= cy(0, 18, -8, 0.92, 6)
    horn = lambda g: tr(spin(g, turn))
    buy(n + "-horn", hgroup, horn(hn), "carbon", grams=0.65)
    buy(n + "-spline", hgroup, horn(cy(0, 17.45, 0, 2.12, 1.6)))
    buy(
        n + "-key",
        hgroup,
        horn(
            cy(0, 20.1, -8, 1.7, 1.2)
            + cy(0, 18.25, -8, 0.8, 2.5)
            + cy(0, 16, -8, 0.68, 2)
        ),
    )
    return tr(mount), horn(coupler)


def core():
    return {
        n: frommesh(tm.load(R / a["path"]))
        for n, a in json.loads((R / "parts.json").read_text()).items()
    }


def moving(q):
    p, r, e = q
    ap = ry(-p)
    ar = ap @ rx(r)
    ae = ar @ ry(-e)
    return {
        "base": (I, O),
        "swing": (ap, shoulder - ap @ shoulder),
        "upper": (ar, shoulder - ar @ shoulder),
        "lower": (ae, shoulder + ar @ (elbow - shoulder) - ae @ elbow),
    }


def pose(q):
    tf = moving(q)
    return {n: xf(g, *tf[A[n]["group"]]) for n, g in G.items()}


def pod(data):
    rr = [
        M.sphere(1, 28).scale((a, b, c)).translate((x, y, z))
        for x, y, z, a, b, c in data
    ]
    return union(*[hull(i, j) for i, j in zip(rr, rr[1:])])


def buildarm(hand=True):
    pa, ph = cradle("P", "base", "swing", 180)
    ra, rh = cradle("R", "swing", "upper", 180)
    ea, eh = cradle("E", "upper", "lower")
    # Bolt to the C1 shoulder before fitting the motor, with a saddle around the beam to resist rotation.
    pa += cy(0, 25.7, Z, 7, 1.8) + box(0, 25.75, 69, 16.8, 1.9, 17)
    for s in [-1, 1]:
        pa += box(7.5 * s, 27.9, 68, 2, 5.8, 21) + box(7.5 * s, 23.6, 72.3, 2, 3.8, 7)
    pa -= cy(0, 26, Z, 1.31, 12)
    pa -= cy(0, 27.5, Z, 2.55, 3.1)
    buy("pilot", "base", cy(0, 26.38, Z, 2.2, 0.86) + cy(0, 23.5, Z, 1.12, 4.9))
    add("50-clevis", "base", pa)
    # Horn pocket to abduction cradle. Leave both central screws accessible.
    ra += ph + box(-5.6, 59.7, 68.7, 6, 2.6, 16.2)
    ra -= cy(0, 61, 73, 2.55, 16)
    ra -= cy(0, 70, 65, 2.12, 27.6)
    add("51-swivel", "swing", ra)
    ea += rh + hull(
        box(14.9, Y, 63, 2.95, 8, 4),
        box(14.9, Y, 55, 3, 10, 4),
        box(8, Y - 3, 43, 3, 9, 4),
    )
    ea -= box(12.3, Y, 63, 3, 5.12, 5.1)
    ea -= cx(16, Y, 65, 1.95, 5)
    ea -= cx(16, Y, Z, 2.55, 8)
    ea += box(7.5, Y - 4.5, 43, 2, 10, 6) - box(0, Y, 40, 12.95, 35, 26)
    # Leading guard on the elbow case; sits outside the cradle rail.
    blade = pod(
        [
            (10.2, 67, 20, 1.1, 2.2, 2),
            (11, 66, 28, 2, 7, 6),
            (10.35, 65, 39, 1.65, 8.7, 6),
            (11.25, 64, 44.5, 1.55, 6.7, 4),
            (13.5, 66.5, 50, 1.5, 5.5, 3.2),
        ]
    )
    blade += box(9.6, 63, 33, 2.4, 8, 12)
    blade -= ea
    blade -= G["E-MG"]
    blade -= hull(cx(11, 64, 32, 0.82, 8), cx(11, 66, 43, 0.82, 8))
    add(
        "58-baffle",
        "upper",
        max(blade.decompose(), key=lambda i: i.volume()),
        "opal",
        1.17,
    )
    add("52-humerus", "upper", ea)
    ga = eh + hull(
        box(0, Y + 18, E - 11, 8, 2.8, 3),
        box(0, Y + 16, E - 20, 10, 4, 5),
        box(1, Y + 7, W + 4, 10, 7, 5),
    )
    ga += cz(1, Y + 7, W + 2, 6.8, 4)
    ga -= cy(0, Y + 20, E - 8, 2, 6)
    ga -= box(0, Y + 15.3, E - 10, 5.15, 3.45, 5.36)
    ga -= hull(cy(0, Y + 10, E - 21, 2.15, 30), cy(1, Y + 10, E - 30, 2.35, 30))
    add("53-radius", "lower", ga)
    if hand:
        m = tm.load(P / "hand/hand.stl")
        assert m.is_volume and len(m.split(only_watertight=False)) == 1
        add("56-hand", "lower", frommesh(m).translate((1, Y + 7, W)), "black")

    # Cap on shoulder motor, floating over the roll axis; remove before R access.
    def main(g):
        return max(g.decompose(), key=lambda h: h.volume())

    def loft(seq):
        sect = []
        for z, x, y, a, b in seq:
            t = np.arange(52) * np.pi / 26
            v = np.c_[np.cos(t), np.sin(t)]
            v = np.sign(v) * abs(v) ** 0.79
            sect.append(
                M.hull_points(
                    np.array(
                        [
                            [x + a * i, y + b * j, z + h]
                            for i, j in v
                            for h in [-0.04, 0.04]
                        ]
                    )
                )
            )
        return union(*[hull(i, j) for i, j in zip(sect, sect[1:])])

    def fair(seq, th):
        ins = [(z, x, y, a - th, b - th) for z, x, y, a, b in seq]
        ins[0] = (ins[0][0] - 2, *ins[0][1:])
        ins[-1] = (ins[-1][0] - th, *ins[-1][1:])
        return loft(seq) - loft(ins)

    sh = fair(
        [
            (54, -4, 72, 20, 15),
            (66, -3, 67, 22, 18),
            (77, -3, 64, 21, 18),
            (85, -3, 62, 19, 15),
            (91, -3, 61, 13, 10),
            (94, -3, 60, 6, 4.5),
        ],
        1.42,
    )
    # Tapered lower hem; keep outer blade over the drive and open underneath.
    sh -= box(0, 63, 50, 80, 86, 20).rotate((-0.0, 0, 0))
    sh -= box(12, 68, 59, 22, 48, 15)
    sh -= box(-2, 45, 63, 46, 21, 19)
    sh -= box(0, 67, 59, 39, 23, 10)
    sh -= box(0, 67, 77, 36, 23, 16)
    sh -= cy(0, 52, 73, 7.1, 18)
    sh -= cx(16, Y, 73, 7.3, 13)
    sh += hull(box(-8, 60.6, 81, 10, 2.2, 2.5), box(-6, 60, 92.3, 8, 3.8, 3.3))
    sh -= box(-7, 67.8, 81, 24, 12.6, 10)
    sh -= cy(0, 44, 73, 20, 13)
    sh -= box(16, 79, 62.8, 23, 39, 27.6)
    sh += hull(box(-10, 60.6, 81, 5, 2.3, 2), box(-9, 59.7, 90.5, 6, 3, 4))
    sh -= ra
    sh -= G["R-MG"]
    sh -= G["P-MG"]
    sh -= G["P-horn"]
    # Unbroken nose rib over the outer sweep of the R screw head.
    lip = pod(
        [
            (17.3, 59, 76, 1.4, 2.5, 1.4),
            (18.8, 64, 76.6, 1.7, 7.5, 4),
            (20.1, 70, 75.8, 1.7, 7.7, 6.8),
            (20, 74, 70.5, 1.55, 6.4, 5.7),
            (19.1, 78.6, 66.6, 1.35, 3.4, 2.7),
            (18.7, 81.5, 64.5, 1.2, 1.5, 1.5),
        ]
    )
    lip += pod(
        [
            (8, 62, 85, 2, 4, 2),
            (13, 64, 82.8, 3.5, 9.3, 3.2),
            (17, 65, 79.6, 2.2, 9.7, 3.6),
            (19.5, 70, 76, 1.5, 8.5, 3.5),
        ]
    )
    lip -= box(9, 68, 70, 18, 36, 14)
    lip -= cx(13.4, Y, Z, 7.05, 9.3)
    sh += lip
    sh += pod(
        [
            (-3, 84, 66, 1.6, 1.3, 2.4),
            (1.8, 83.6, 69, 4.5, 1.8, 5),
            (6, 82, 74, 4, 1.8, 5),
            (8, 79, 79, 3, 1.8, 3),
        ]
    ) - box(12, 81, 66, 15, 13, 22)
    add("54-mantle", "swing", main(sh), "opal", 1.17)
    # Open inner channel allows radius insertion. Datum wrist y75 z-17.
    cuff = fair(
        [
            (-15, 1, 75, 8.5, 9),
            (-8, 0, 76, 10.1, 11.2),
            (6, -2, 77, 12.4, 13),
            (16, -3, 78, 12.2, 13.7),
            (25, -5, 79, 10.6, 13.3),
            (34, -9, 81, 7, 9),
            (39, -10, 82, 4, 4.5),
        ],
        1.36,
    )
    cuff -= box(0, Y - 2, 30, 55, 29, 37)
    cuff -= box(0, 62, -3, 16, 20, 34)
    cuff -= cy(0, Y + 16, E, 7.55, 18)
    cuff -= cy(0, Y + 16, E - 8, 2.52, 24)
    cuff += hull(box(1, 83, -10, 5, 5, 2), box(1, 78, -14, 6, 5, 2))
    cuff += box(0, 87, 7, 6, 5.9, 4)
    cuff -= ga + ga.translate((0.035, 0, 0)) + ga.translate((-0.035, 0, 0))
    cuff -= box(0, 70, 24, 48, 21.8, 32)
    for i in range(3):
        cuff -= hull(cy(-8 + i * 3, 89, 7, 0.72, 13), cy(-10 + i * 3, 89, 14, 0.72, 13))
    cuff += pod(
        [
            (8.5, 77, -10, 1.2, 3, 1.4),
            (9, 77, -6, 1.45, 6, 4),
            (9.8, 78, 5, 1.6, 7, 6),
            (10.8, 78, 14, 1.55, 6, 5),
            (11.2, 79, 22, 1.3, 3, 2),
        ]
    ) - box(0, 68, 26, 32, 27, 33)
    add("55-vambrace", "lower", main(cuff), "opal", 1.17)
    # Clavicle airfoil, with twin flanges over the fixed pitch cradle.
    rail = pod(
        [
            (9, 29, 81, 1, 2, 2),
            (10.6, 35, 76, 1.6, 6, 6),
            (10, 38, 68, 2.1, 6, 7),
            (10.1, 37, 58, 1.6, 3, 2),
        ]
    )
    rail += box(9.5, 33, 70, 2, 6, 12)
    rail -= hull(cx(11, 36, 72, 1.1, 10), cx(11, 38, 66, 1.1, 10))
    add("57-clavicle", "base", main(rail - pa), "opal", 1.17)


def inspect(hand=False):
    buildarm(hand)
    fixed = core() | h1()
    print("nominal", check(G), check(G, fixed))
    print(
        [
            (n, round(a["mass_g"], 2), np.round(G[n].bounding_box(), 1).tolist())
            for n, a in A.items()
            if a["kind"] == "print"
        ]
    )
    for q in [
        [-35, 10, 20],
        [35, 10, 40],
        [0, 60, 92],
        [0, 5, 90],
        [0, 25, 0],
        [0, 10, 35],
        [70, 12, 80],
    ]:
        g = pose(q)
        print(q, check(g) + check(g, fixed))


if __name__ == "__main__":
    buildarm()
    export()
