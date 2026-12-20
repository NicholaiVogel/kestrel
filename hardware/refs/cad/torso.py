"""Core C1. All geometry in mm relative to H1 pitch datum; +X front."""

from vector import *
import itertools

up = np.load(R / "upper.npz")
low = json.loads((R / "lowdeck.json").read_text())
hip = json.loads((R / "hip.json").read_text())
B = 26
HF = {
    n: frommesh(tm.load(R / a["path"])) for n, a in hip.items() if a["bounds"][5] > -45
}
traces = json.loads((R / "frames.json").read_text())
stance = json.loads((R / "stance.json").read_text())


def h1(idx=0):
    gs = {}
    d = stance if not idx else {s: f[idx - 1] for s, f in traces.items()}
    for side, sg in [("L", -1), ("R", 1)]:
        m = np.diag([1, sg, 1])
        tf = {
            n: (
                m @ Rot.from_quat(np.roll(v[3:], -1)).as_matrix(),
                m @ (np.array(v[:3]) * 1000 - [0, B, 0]),
            )
            for n, v in d[side].items()
        }
        for n, g in HF.items():
            a = hip[n]
            k = a.get("original", a["group"])
            gs[side + "/" + n] = xf(g, *tf["thigh" if k == "fixed" else k])
    return gs


def skin():
    out = {}
    for name in up.files:
        n = name[:-1]
        stem = n.split(".")[0]
        if not name.endswith("v") or stem in [
            "Backbone",
            "Cable",
            "Channel",
            "Chest",
            "Spine bellows",
            "Inlay",
            "Intake mouth",
            "Stern fairing",
            "Side intake",
            "Waist guard",
            "Underplate",
            "Braided lead",
            "Neck",
        ]:
            continue
        t = tm.Trimesh(up[name], up[n + "f"])
        if not t.is_volume:
            continue
        out[n] = frommesh(t)
    return out


def solid(n, b, g, c="carbon", rho=1.13):
    add(n, b, g, c, rho)


def body(n, b, g, c, m):
    buy(n, b, g, c, grams=m)


def axle(x, y, z, r, h):
    return cx(x, y, z, r, h)


def ring(x, y, z, r, h, i):
    return cx(x, y, z, r, h) - cx(x, y, z, i, h + 2)


def pad(x, y, z, l, w, h, r):
    return hull(
        *[
            cx(x, y + a * (w / 2 - r), z + b * (h / 2 - r), r, l)
            for a, b in itertools.product([-1, 1], repeat=2)
        ]
    )


def frame(x, y, z, l, w, h, r, lip):
    return pad(x, y, z, l, w, h, r) - pad(
        x, y, z, l + 1, w - 2 * lip, h - 2 * lip, max(0.5, r - lip)
    )


def build():
    # All component reservations retain D20 dimensions. PI: ports up, component side outward.
    dx = -34.0
    bottom = 0.0
    pos = (dx + 21.8, 0, bottom - 154)
    body(
        "Pi3B",
        "pi",
        frommesh(tm.load(R / "Pi_3Bplus.stl")).translate(pos),
        "pcb",
        low["Pi_3Bplus"]["g"],
    )
    ports = tm.load(R / "ports.stl").split()
    tot = sum(t.volume for t in ports)
    for n, g in zip(["LAN", "USB1", "USB2", "GPIO", "CPU"], ports):
        body(
            n,
            "pi",
            frommesh(g).translate(pos),
            "black" if n in ("GPIO", "CPU") else "metal",
            18 * g.volume / tot,
        )
    body("Pack-gauge", "cell", box(32.85, 0, 62.5, 17, 59, 31), "battery", 54)
    for s, n in sides:
        body("DC-" + n, "power", box(-48, s * 9.8, 42.5, 11, 18, 44), "pcb", 14)
    body("PWM-IMU", "power", box(-48, 0, 6, 7, 55, 24), "pcb", 12)

    # Common bridge cap and cantilever rails. Front cassette slides on its fixed shelf.
    rail = box(-3.2, 0, 72.3, 50.2, 16, 4)
    for x in [-11, 4]:
        rail += cz(x, 0, 68.75, 2.68, 3.5)
        rail -= cz(x, 0, 71, 1.28, 18)
        body(
            "fixture" + str(x),
            "base",
            cz(x, 0, 75.1, 2.12, 1.6) + cz(x, 0, 66.8, 1.1, 15),
            "metal",
            0.64,
        )
    for s, n in sides:
        rail += hull(box(-27, 0, 72, 4, 13, 4), box(-29, s * 21, 70, 4, 11, 5))
        rail += box(-29.65, s * 24.5, 38, 3.5, 5, 68)
        rail += hull(box(-30, s * 24.5, 61, 3.5, 5, 6), box(-30, s * 11, 71, 3.5, 6, 4))
        for z in [3.5, 61.5]:
            rail += cx(-30.4, s * 24.5, z, 3.05, 5.6)
            rail -= cx(-32, s * 24.5, z, 0.97, 12)
            body(
                "post-" + n + str(z),
                "pi",
                cx(-35.6, s * 24.5, z, 2.1, 1.6) + cx(-31.8, s * 24.5, z, 0.92, 6),
                "metal",
                0.29,
            )
    rail += hull(box(-30, 0, 6, 3, 48, 3), box(-30, 0, 7, 3, 17, 5))
    # shoulder datums and collar stub
    rail += box(0, 0, 72.3, 11, 49, 4)
    rail += cz(0, 0, 75.1, 7.5, 1.6) - cz(4, 0, 75.1, 2.5, 3)
    for s, n in sides:
        rail += cy(0, s * 22.8, 73, 5.2, 4)
        rail -= cy(0, s * 21, 73, 1.28, 10)
        rail += box(17, s * 14, 72, 5.5, 15, 4)
        rail += box(18.25, s * 20, 62, 3, 5, 23)
        rail += hull(box(18.25, s * 20, 71, 3, 5, 4), box(18.25, s * 24, 48, 3, 4, 5))
        rail += box(18.25, s * 24, 46, 4, 7, 3)
    rail += box(19, 0, 46, 3, 52, 3)
    rail += box(20.25, 0, 46, 3.3, 62, 3)
    rail -= box(12, 0, 48, 18, 16, 15)
    for s, n in sides:
        rail += box(20.15, s * 31.7, 62.6, 3.5, 5, 32.3)
        rail += box(20.1, s * 28, 46, 3.6, 10.5, 3)
        for z in [49, 76]:
            rail += cx(19.35, s * 32, z, 3.18, 5.1)
            rail -= cx(19, s * 32, z, 0.86, 12)
    for x in [-11, 4]:
        rail -= cz(x, 0, 71, 1.28, 18)
    for s, n in sides:
        for z in (11, 55):
            rail += hull(cx(-30, s * 30.6, z, 2.65, 3), cx(-30, s * 24.5, z, 2.5, 3))
            rail -= cx(-30, s * 30.6, z, 0.85, 6)

    rail += cz(-1.5, 0, 76.24, 2.7, 0.68)
    solid("40-yoke", "base", rail)
    # 59 x 31 x 17 removable pack gauge. The opening and all runs include tolerance, no pouch squeeze.
    tray = box(22.65, 0, 62.5, 1.5, 63, 34.6)
    tray -= pad(22, 0, 62.5, 4, 49, 23, 4)
    tray += frame(32.7, 0, 62.5, 19, 63.8, 35.6, 2.4, 1.6)
    tray -= box(34, 0, 62.5, 24, 60.6, 32.6)
    tray -= box(32, -32, 57, 11, 7, 9)
    for s, n in sides:
        for z in [49, 76]:
            tray += cx(32.05, 32 * s, z, 2.95, 20.3)
            tray -= cx(32, s * 32, z, 1.18, 24)
            tray -= box(35, 0, 62.5, 24, 60.6, 32.6)
            body(
                "bolt-" + n + str(z),
                "fast",
                cx(44.55, s * 32, z, 1.84, 1.5)
                + cx(32.6, s * 32, z, 0.80, 22.4)
                + cx(19.9, s * 32, z, 0.8, 3.4),
                "metal",
                0.78,
            )
    solid("41-drawer", "front", tray)
    # convex vented front door is held by 4 fasteners through side posts
    face = pad(43, 0, 62.5, 1.6, 70, 36, 5)
    for s, n in sides:
        for z in (49, 76):
            face -= cx(43, 32 * s, z, 1.19, 5)
        for i in range(4):
            face -= hull(
                cx(43, s * (14 + i * 3.75), 56, 1.04, 6),
                cx(43, s * (17 + i * 3.75), 69, 1.04, 6),
            )

    # Dorsal cradle has a lower controller pocket and a pair of regulator pockets. Rear access only.
    dock = frame(-42, 0, 29, 1.8, 62, 76, 3.5, 2.5)
    for s, n in sides:
        dock += box(-42.9, s * 30, 29, 2, 3, 73)
        dock += box(-45, s * 20.4, 42.5, 7, 2.8, 48)
    for z in [19.1, 65.5]:
        dock += box(-43.5, 0, z, 3.2, 60, 1.8)
    dock += box(-44, 0, 42.5, 4, 1, 46)
    dock += box(-43.5, 0, -7, 4, 60, 2)
    dock += box(-43.5, 0, 5, 1.5, 58, 25)
    dock -= box(-43, 25, 31.5, 6, 6.7, 50)
    for s, n in sides:
        dock += box(-39, s * 30, 34, 11, 2.7, 65)
        for z in [11, 55]:
            dock += cx(-36.75, s * 30.6, z, 2.6, 10.5)
            dock -= cx(-38, s * 30.6, z, 1.17, 18)
    dock -= box(-44, 0, 69.5, 15, 55, 7.6)
    for s, n in sides:
        for z in (11, 55):
            dock -= cx(-48, s * 30.6, z, 3.1, 12)
    solid("43-ladder", "rear", dock)

    # Wraparound forward breastplate, with a clear removal direction along +X.
    def span(z, a, b, w, e):
        t = np.arange(48) * np.pi / 24
        v = np.c_[np.cos(t), np.sin(t)]
        v = np.sign(v) * abs(v) ** e
        return M.hull_points(
            np.array([[a + b * x, w * y, z + h] for x, y in v for h in [-0.05, 0.05]])
        )

    def loft(rows):
        rings = [span(*r) for r in rows]
        return union(*[hull(u, v) for u, v in zip(rings, rings[1:])])

    profile = [
        (35, 29, 9, 19, 0.68),
        (39, 28, 14, 28, 0.61),
        (45, 26, 20, 37, 0.47),
        (53, 25, 23, 38, 0.5),
        (68, 26, 22, 38.8, 0.5),
        (77, 26, 20.8, 38, 0.47),
        (82, 23, 22, 34, 0.58),
        (86, 23, 13, 24, 0.73),
    ]
    outer = loft(profile)
    inner = loft([(z, a, b - 1.5, w - 1.5, e) for z, a, b, w, e in profile])
    chest = (outer - inner) ^ box(40, 0, 61, 54, 99, 49)
    chest -= pad(27, 0, 62.5, 34.8, 71.4, 37.3, 4.6)
    chest -= box(20, 0, 85, 32, 51, 8)
    chest -= box(12, 0, 39, 40, 99, 10)
    for s, n in sides:
        for z in (49, 76):
            chest -= cx(44, 32 * s, z, 2.52, 18)

        for z in [52, 72]:
            chest += hull(
                box(44.5, s * 10, z, 1.4, 2, 2), box(46.2, s * 10, z, 1.6, 2.7, 3)
            )
    # Structural door and shaped cowl are one part.
    chest = chest + face
    chest -= box(27, 0, 62.5, 30.4, 71, 36.4)
    for s, n in sides:
        for z in (49, 76):
            chest -= cx(51.8, s * 32, z, 2.55, 16)
        for i in range(4):
            chest -= hull(
                cx(46, s * (14 + i * 3.75), 56, 1.04, 13),
                cx(46, s * (17 + i * 3.75), 69, 1.04, 13),
            )

    def main(g):
        return max(g.decompose(), key=lambda a: a.volume())

    solid("42-door", "lid", main(chest), "black")

    # Left and right swept cheek trim; shape narrows at the floating bottom tip.
    def pod(data):
        rr = [
            M.sphere(1, 24).scale((a, b, c)).translate((x, y, z))
            for x, y, z, a, b, c in data
        ]
        return union(*[hull(i, j) for i, j in zip(rr, rr[1:])])

    for s, n in sides:
        wing = pod(
            [
                (33, 23, 34, 1.65, 1.8, 1.5),
                (36, 28, 40, 4, 4.4, 3),
                (37, 33, 48, 6.2, 5.9, 5),
                (31, 36, 57, 9, 4.4, 6),
                (24, 36, 65, 9, 3.4, 5.2),
                (17, 34, 73, 4, 1.5, 1.5),
            ]
        )
        wing -= pod(
            [
                (32, 26, 37, 1, 1, 1),
                (32, 29, 44, 6, 4, 5),
                (30, 32, 55, 8, 6.1, 7),
                (22, 33, 65, 8, 4.5, 5),
            ]
        )
        wing -= box(25, 0, 62, 35, 70.9, 36.9)
        wing -= cx(44, 32, 49, 2.85, 20)
        wing -= hull(cy(29, 37, 56, 1, 15), cy(21, 37, 63, 1, 15))
        wing += pod(
            [
                (34, 14, 34, 1.3, 1.4, 1.4),
                (38, 20, 38, 2.4, 4.5, 3.5),
                (41, 27, 43, 2.45, 5.2, 4.25),
                (42.6, 33, 50, 2.1, 4, 5.5),
                (39, 36.7, 57, 3.2, 3.2, 5),
                (31, 38, 65, 5, 2, 5),
                (21, 35, 72, 4, 1.9, 2),
            ]
        )
        wing -= box(25, 0, 62, 35.8, 70.8, 37.1)
        wing -= cx(44, 32, 49, 3.1, 26)
        if s == -1:
            wing = wing.mirror((0, 1, 0))
        wing -= (
            G["42-door"]
            + G["42-door"].translate((0.018, 0, 0))
            + G["42-door"].translate((-0.018, 0, 0))
        )
        solid("4" + ("4" if s < 0 else "5") + "-cheek", "lid", main(wing), "opal", 1.19)
    ridge = (
        pod(
            [
                (43.6, 0, 40, 2.2, 3.3, 1.1),
                (47, 0, 47, 2.2, 7, 2),
                (48, 0, 55, 2.8, 8, 3),
                (48, 0, 66, 2.6, 8.8, 4.1),
                (45.5, 0, 76, 2.2, 7, 2),
                (43, 0, 80, 2, 4, 1),
            ]
        )
        - G["42-door"]
    )
    ridge -= box(39, 0, 62, 9.6, 25, 38)
    solid("46-sternum", "lid", main(ridge), "carbon")
    # Vented rear cover, open top for USB/LAN and lower controller. No contact with the port faces.
    shell = pad(-55.7, 0, 31, 2, 65, 79, 6)
    for s, n in sides:
        shell += hull(
            box(-55, s * 31, 30, 2.8, 2.6, 66), box(-46, s * 32.3, 30, 1.4, 1.8, 61)
        )
        for z in (11, 55):
            shell += cx(-48.55, s * 30.6, z, 2.44, 13.1)
            shell -= cx(-53, s * 30.6, z, 1.26, 26)
            body(
                "cap-" + n + str(z),
                "rearfast",
                cx(-57.35, s * 30.6, z, 1.8, 1.30) + cx(-42.9, s * 30.6, z, 0.80, 27.6),
                "metal",
                0.86,
            )
        for z in range(23, 62, 5):
            shell -= hull(cx(-55, s * 4, z, 1.2, 10), cx(-55, s * 20, z + 3, 1.2, 10))
        for i in [6, 12, 18, 24]:
            shell -= hull(cx(-56, s * i, 1, 1.2, 9), cx(-56, s * i, 13, 1.2, 9))
    shell += hull(box(-55.65, 0, 66, 2, 56, 4), box(-52.4, 0, 80, 2.8, 51, 3))
    for s, n in sides:
        shell += hull(
            box(-54, s * 30, 64, 3, 3, 5),
            box(-52, s * 27.6, 81, 2.1, 3.5, 3),
            box(-38, s * 27.6, 81, 1.6, 2.6, 2),
            box(-41, s * 29.5, 69.6, 2, 4, 4),
        )
        shell -= box(-46, 0, 78, 12, 52.8, 26)
        for i in [5, 12, 19]:
            shell -= hull(cx(-55, s * i, 72, 1, 14), cx(-55, s * i, 77, 1, 14))
    shell -= box(-41.5, 0, 64, 8.8, 65, 7.4)
    solid("47-grille", "shroud", shell)
    for s, n in sides:
        tail = pod(
            [
                (-55, 26, -5, 1.5, 1.1, 1.5),
                (-55, 31, 8, 2.8, 2.5, 6),
                (-54, 33, 21, 4.4, 3.1, 7),
                (-55, 33, 45, 3.6, 2.8, 7),
                (-54, 31, 62, 4, 3, 6),
                (-49, 29, 74, 4, 2, 7),
                (-44, 28, 83, 2, 1.4, 1.5),
            ]
        )
        tail -= hull(cy(-53, 32, 20, 1.15, 16), cy(-52, 33, 45, 1.15, 16))
        tail -= box(-39, 0, 37, 20, 67.8, 65)
        for z in (11, 55):
            tail -= cx(-56, 30.6, z, 2.8, 25)
        if s < 0:
            tail = tail.mirror((0, 1, 0))
        core = G["47-grille"]
        tail -= core + core.translate((0.02, 0, 0)) + core.translate((-0.02, 0, 0))
        solid(("48" if s < 0 else "49") + "-runner", "shroud", main(tail), "opal", 1.19)


def hit(a, b):
    return (
        np.minimum(a.bounding_box()[3:], b.bounding_box()[3:])
        - np.maximum(a.bounding_box()[:3], b.bounding_box()[:3])
        > 1.0e-5
    ).all()


def check(a, b=None, eps=0.002):
    rows = []
    for (n, g), (m, h) in (
        itertools.combinations(a.items(), 2)
        if b is None
        else itertools.product(a.items(), b.items())
    ):
        if not hit(g, h):
            continue
        z = g ^ h
        v = z.volume()
        if v > eps:
            rows.append((n, m, round(v, 4), np.round(z.bounding_box(), 2).tolist()))
    return rows


def export():
    for n, g in G.items():
        a = A[n]
        folder = "fit" if a["kind"] == "print" else "reference"
        (C / folder).mkdir(exist_ok=True)
        p = C / folder / (n + ".stl")
        mesh(g).export(p)
        t = tm.load(p)
        assert t.is_volume and len(t.split(only_watertight=False)) == 1, (
            n,
            t.is_volume,
            len(t.split(only_watertight=False)),
        )
        G[n] = frommesh(t)
        a.update(
            path=str(p.relative_to(C)),
            bounds=t.bounds.tolist(),
            com=t.center_mass.tolist(),
        )
    (C / "parts.json").write_text(json.dumps(A, indent=1))
    print("grams", sum(a["mass_g"] for a in A.values()))


if __name__ == "__main__":
    build()
    export()
    upper = skin()
    print("upper", len(upper))
    print(*check(G), *check(G, upper), *check(G, h1()), sep="\n")
    print(
        {
            n: round(min(g.min_gap(t, 8) for t in h1().values()), 2)
            for n, g in G.items()
            if n in ["Pack-gauge", "Pi3B"]
        }
    )
