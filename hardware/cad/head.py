from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "refs/cad"))
from arm import *

U = root / "cad"
Q0 = root / "qa"
S = root / "sim"
Zp = 90.0
Zt = 121.5
pan = np.array([0, 0, Zp])
tilt = np.array([0, -2.7, Zt])
axes["N"] = (np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]]), pan)
axes["T"] = (ry(-90), tilt)
co = {
    k: v
    for k, v in core().items()
    if not k.startswith(("42-", "44-", "45-", "46-", "47-", "48-", "49-", "cap-"))
}
fo = json.loads((R / "parts.json").read_text())
ar = json.loads((C / "parts.json").read_text())
armg = {
    n: frommesh(tm.load(C / a["path"]))
    for n, a in ar.items()
    if not n.startswith(("53-", "54-", "55-", "56-", "57-", "58-"))
}
for n in ["60-spar", "61-fist"]:
    armg[n] = frommesh(tm.load(P / "forearms" / ("L-" + n + ".stl")))
    ar[n] = dict(
        group="lower",
        kind="print",
        material="carbon",
        mass_g=round(armg[n].volume() * 0.00115, 5),
        path="forearms/L-" + n + ".stl",
    )
mir = lambda a: a.mirror((0, 1, 0))


def arms(q=(0, 0, 0)):
    tf = moving(q)
    a = {n: xf(g, *tf[ar[n]["group"]]) for n, g in armg.items()}
    return {"L_" + n: g for n, g in a.items()} | {
        "R_" + n: mir(g) for n, g in a.items()
    }


def make():
    A.clear()
    G.clear()
    mount, seat = cradle("N", "root", "pan")
    cr, hub = cradle("T", "pan", "tilt")
    # Yoke incorporates the yaw cradle. Through-driver bores for saddle fitted first.
    base = co["40-yoke"]
    for i in [-1, 1]:
        mount += box(-5.5, i * 7.45, 76.66, 26, 2.08, 5.18)
        mount += box(-5.5, i * 7.45, 80, 24, 1.95, 3.6)
    for x in (-11, 4):
        mount -= cz(x, 0, 80, 2.6, 41)
    # Merge load path through C1 into H1 saddle and both S1 cases; shoulder pins and bridge locators no longer needed.
    base += frommesh(tm.load(P / "full/25-saddle.stl")) + box(
        -4, 0, 68.75, 22, 5.3, 4.25
    )
    for x in [-11, 4]:
        base += cz(x, 0, 69, 1.42, 12)
    for i in [-1, 1]:
        base += armg["50-clevis"] if i == 1 else mir(armg["50-clevis"])
        base += box(0, 24.6 * i, 72.2, 10, 1.9, 4) + box(0, 20 * i, 73, 3.9, 9.9, 3.52)
        base += hull(
            box(0, 19 * i, 72.4, 9, 2, 3.4), box(0, 24.7 * i, 68.3, 11, 2.7, 2.7)
        )
        bridge = hull(
            cx(43, 32 * i, 49, 2.95, 1.6),
            cx(43, 32 * i, 76, 2.95, 1.6),
            box(43, 18 * i, 62.5, 1.6, 3, 32),
        )
        bridge -= hull(
            cx(43, 28 * i, 56, 2.12, 6),
            cx(43, 28 * i, 69, 2.12, 6),
            cx(43, 22.6 * i, 62.5, 1.8, 6),
        )
        for z in (49, 76):
            bridge -= cx(43, 32 * i, z, 1.08, 6)
        add("73-keeper" + ("L" if i == 1 else "R"), "root", bridge)
        for z in (11, 55):
            buy(
                "dorsal" + str(i) + "_" + str(z),
                "root",
                cx(-42.81, i * 30.6, z, 1.95, 1.62) + cx(-35.5, i * 30.6, z, 0.8, 13),
                "metal",
                grams=0.61,
            )
    add("70-spine", "root", base + mount)
    # Angled yoke below case; screw access before tilt installation
    cr += (
        seat
        + hull(box(-4, -6, 108, 9, 4, 2.8), box(-5, -6, 114.05, 13, 4, 2.12))
        + box(-4, -4, 108.3, 14, 5, 2.3)
    )
    cr += hull(box(2, -4, 108, 12, 4, 2.3), box(5, -7, 114, 5, 4, 2.2))
    cr -= cz(0, 0, 125, 2.58, 51)
    cr -= cz(8, 0, 125, 2.04, 51)
    cr += box(1.9, -4.6, 113.86, 2.4, 1.3, 0.95)
    add("71-pan", "pan", cr)
    # cage goes over motor, outside the -Y back, not across yoke
    hub += hull(
        box(0, 15.42, Zt + 4, 8.2, 2.32, 3.2), box(-4, 15.45, Zt + 14.5, 12, 2.42, 3)
    )
    hub += box(-5, -2.64, Zt + 14.45, 14, 38.5, 2.5)
    hub += hull(box(-4, -21.1, Zt + 14.61, 10, 2.6, 2.5), cy(0, -21.1, Zt, 5.8, 2.6))
    hub += hull(
        box(-7, 15.4, Zt + 14.5, 7, 2.1, 2.2), box(-12, 15.2, Zt + 6, 2.3, 2.2, 4)
    )
    for i in (-1, 1):
        hub += hull(
            box(9, (15.5 if i == 1 else -21.1), Zt + 10, 7, 2.48, 2.68),
            box(16.85, (15.4 if i == 1 else -21.1), Zt + 1, 3, 2.5, 12),
            box(0, (15.5 if i == 1 else -21.1), Zt + 14.35, 12, 2.43, 2.3),
        )
        hub += box(0, (15.55 if i == 1 else -21.1), Zt + 14.4, 10, 2.45, 2.45)
    hub += box(16.85, -2.75, Zt + 1, 3, 37, 11)
    hub -= box(8, 12.85, Zt, 9, 2.8, 5.06)
    hub -= cy(0, 16, Zt, 2.58, 13)
    hub -= cy(8, 16, Zt, 1.95, 14)
    hub -= cy(0, -21, Zt, 1.62, 9)
    hub -= box(-5, 0, Zt + 13, 7.5, 15, 7)
    add("72-finder", "tilt", hub)
    buy("Optic", "tilt", box(20.5, 0, Zt + 1, 4.3, 27, 8), "black", grams=6.4)
    # Thrust ring and opposing coaxial idler supported on case; split between upright/carrier.
    # No nominal axial bearing load claimed at the pan horn.
    buy(
        "T-idler",
        "pan",
        cy(0, -22.99, Zt, 3.15, 0.87) + cy(0, -19.18, Zt, 1.45, 6.96),
        "metal",
        grams=0.67,
    )


def place(y, p):
    rz = Rot.from_euler("z", y, degrees=True).as_matrix()
    b = rz @ ry(p)
    tf = {"root": (I, O), "pan": (rz, O), "tilt": (b, rz @ tilt - b @ tilt)}
    return {n: xf(g, *tf[A[n]["group"]]) for n, g in G.items()}


def ext():
    return (
        {n: g for n, g in co.items() if not n.startswith(("40-", "fixture"))}
        | {n: g for n, g in arms().items() if not n.endswith(("50-clevis", "pilot"))}
        | {
            n: g
            for n, g in h1().items()
            if not n[2:].startswith(("25-", "26-", "27-", "28-", "29-", "30-", "31-"))
        }
    )


def dry():
    make()
    print(
        "mass",
        [(n, round(a["mass_g"], 2)) for n, a in A.items() if a["kind"] == "print"],
    )
    print("rest", check(G), check(G, ext()))
    e = ext()
    for y, p in [(0, -18), (0, 22), (52, -14), (-55, 20), (40, 0)]:
        q = place(y, p)
        print(y, p, check(q) + check(q, e))


def save():
    for n, g in list(G.items()):
        a = A[n]
        f = U / ("print" if a["kind"] == "print" else "parts") / (n + ".stl")
        f.parent.mkdir(exist_ok=True)
        mesh(g).export(f)
        t = tm.load(f)
        assert t.is_volume and len(t.split(only_watertight=False)) == 1, n
        G[n] = frommesh(t)
        a.update(
            path=str(f.relative_to(root)),
            bounds=t.bounds.tolist(),
            com=t.center_mass.tolist(),
        )
    (U / "parts.json").write_text(json.dumps(A, indent=1))


if __name__ == "__main__":
    dry()
    save()
