import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cad"))
from head import *
import xml.etree.ElementTree as et, mujoco as mj
from collections import defaultdict
from copy import deepcopy

fmt = lambda v: " ".join("%.13g" % x for x in v)
num = lambda v: np.fromstring(v, sep=" ")
sub = et.SubElement
slash = np.diag([1.0, -1.0, 1.0])
axes6 = ["turn", "swing", "thigh", "rotor", "hornA", "hornB"]
axes3 = ["swing", "upper", "lower"]
blocks = defaultdict(list)
rows = []
mats = {}
static = json.loads((U / "parts.json").read_text())
leg = {
    k: a
    for k, a in hip.items()
    if not k.startswith(
        (
            "14-",
            "15-",
            "16-",
            "17-",
            "22-",
            "25-",
            "26-",
            "27-",
            "28-",
            "29-",
            "30-",
            "31-",
            "guard-",
            "lower-panel-",
            "upper-panel-",
        )
    )
}
arm = {n: a for n, a in ar.items() if n in armg and n not in ("50-clevis", "pilot")}
coreparts = {
    k: a for k, a in fo.items() if k in co and not k.startswith(("40-", "fixture"))
}


def own(a):
    if a.get("path", "").endswith(
        ("horn-spacer.stl", "horn-washer.stl", "horn-screw.stl")
    ):
        return "rotor"
    k = a.get("original", a["group"])
    return "thigh" if k == "fixed" else k


def record(link, n, t, grams, file="", kind="budget", material="black", side=1):
    t = t.copy()
    t.apply_scale(0.001)
    t.density = grams * 0.001 / t.volume
    assert t.mass > 0
    blocks[link].append(t)
    rows.append(
        [
            link,
            n,
            kind,
            grams,
            *np.round(t.center_mass * 1000, 5),
            material,
            str(file.relative_to(root)) if file else "",
            side,
        ]
    )
    mats[n] = material


def parts():
    blocks.clear()
    rows.clear()
    for name, info in static.items():
        f = root / info["path"]
        record(
            info["group"],
            name,
            tm.load(f),
            info["mass_g"],
            f,
            info["kind"],
            info["material"],
        )
    for n, a in coreparts.items():
        f = R / a["path"]
        record("root", n, tm.load(f), a["mass_g"], f, a["kind"], a["material"])

    def budget(link, key, c, d, mass):
        record(link, key, tm.creation.box(d).apply_translation(c), mass)

    budget(
        "root",
        "wiring, additional restraints, connectors and pads",
        (4, 0, 41),
        (55, 49, 51),
        24,
    )
    budget("tilt", "head detail allowance", (0, 0, 126), (35, 34, 26), 6.2)
    for s in "RL":
        for limb, tab, sg in [
            ("leg", leg, 1 if s == "R" else -1),
            ("arm", arm, 1 if s == "L" else -1),
        ]:
            for n, a in tab.items():
                f = (R if limb == "leg" else P if n[0:2] in ("60", "61") else C) / a[
                    "path"
                ]
                t = tm.load(f)
                grams = a["mass_g"]
                if n.startswith(("pitch-axle", "pitch-collar")):
                    f = P / ("pin20p4.stl" if n == "pitch-axle" else "ring.stl")
                    t = tm.load(f)
                    t.apply_translation([0, 0, -165.9])
                    grams = t.volume * 0.001 * (7.8 if n == "pitch-axle" else 7.7)
                    if n == "pitch-collarA":
                        t.apply_transform(np.diag([1, -1, 1, 1]))
                t.apply_transform(np.diag([1, sg, 1, 1]))
                k = own(a)
                record(
                    s + limb + "_" + k,
                    n,
                    t,
                    grams,
                    f,
                    a["kind"],
                    a["material"],
                    -sg if n == "pitch-collarA" else sg,
                )
        sign = 1 if s == "L" else -1
        for k, z, mass in [("thigh", -37, 3.8), ("shin", -115, 3.6)]:
            budget(
                s + "leg_" + k,
                "Wire and trim " + k,
                (0, -5 * sign, z),
                (11, 12, 38),
                mass,
            )
        for k, z, mass in [("swing", 72, 2.8), ("upper", 38, 2.2), ("lower", -8, 1.6)]:
            budget(
                s + "arm_" + k,
                "Wire and trim " + k,
                (0, sign * 73, z),
                (10, 9, 26),
                mass,
            )
    with (root / "docs/assembly.csv").open("w") as out:
        w = csv.writer(out)
        w.writerow(
            "link part type mass_g x_mm y_mm z_mm finish source reflect_y".split()
        )
        w.writerows(rows)


def inertia(o):
    ls = blocks[o.get("name")]
    mass = sum(t.mass for t in ls)
    assert mass > 0, o.get("name")
    c = sum(t.mass * t.center_mass for t in ls) / mass
    J = sum(
        t.moment_inertia + t.mass * (r @ r * I - np.outer(r, r))
        for t in ls
        for r in [t.center_mass - c]
    )
    sub(
        o,
        "inertial",
        pos=fmt(c),
        mass=str(mass),
        fullinertia=fmt(J[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]),
    )


def model():
    parts()
    assert (
        len(arm) == 22
        and len(rows) == 229
        and not set(arm).intersection(
            {
                "54-mantle",
                "53-radius",
                "56-hand",
                "55-vambrace",
                "57-clavicle",
                "58-baffle",
            }
        )
    )
    xml = et.Element("mujoco", model="Kestrel Atlas 01")
    sub(xml, "compiler", angle="radian", inertiafromgeom="false")
    sub(
        xml,
        "option",
        timestep=".001",
        integrator="implicitfast",
        solver="Newton",
        iterations="40",
        tolerance="1e-10",
        cone="elliptic",
        impratio="5",
    )
    world = sub(xml, "worldbody")
    eq = sub(xml, "equality")
    act = sub(xml, "actuator")
    body = sub(world, "body", name="root", pos="0 0 .1848")
    sub(body, "freejoint", name="pelvis")
    inertia(body)
    nodes = {"root": body}
    sub(world, "light", pos=".3 .4 .8", dir="-.5 -.4 -1")
    sub(
        world,
        "geom",
        name="floor",
        type="plane",
        size="0 0 .04",
        friction=".8 .004 .0001",
        solref=".005 1",
        solimp=".96 .995 .001",
        rgba=".21 .23 .25 1",
        contype="1",
        conaffinity="2",
    )

    def motor(k):
        sub(
            act,
            "motor",
            name="drive_" + k,
            joint=k,
            ctrllimited="true",
            ctrlrange="-.14 .14",
        )

    def geo(k, c, h, n=None, typ="box", cat=4, mask=3):
        sub(
            nodes[k],
            "geom",
            type=typ,
            name=n or k + "-hull",
            pos=fmt(np.array(c) * 0.001),
            size=fmt(np.array(h) * 0.001),
            contype=str(cat),
            conaffinity=str(mask),
            group="3",
            rgba=".25 .37 .49 .72",
            friction=".83 .003 .00015",
            condim="3",
            solref=".005 1",
            solimp=".96 .995 .001",
        )

    geo("root", (-4, 0, 42), (39, 27, 34), cat=16, mask=7)
    for limb, f, ax in [("leg", "gimbal.xml", axes6), ("arm", "swing.xml", axes3)]:
        src = et.parse(P / f)
        for s in "RL":
            pre = s + limb + "_"
            sg = -1 if (s == "L") == (limb == "leg") else 1
            d = np.array([1, sg, 1])

            def visit(o, parent, first=False):
                name = pre + o.get("name")
                z = sub(parent, "body", name=name)
                nodes[name] = z
                inertia(z)
                if first and limb == "leg":
                    z.set("pos", fmt([0, -0.026 * sg, 0]))
                for jt in o.findall("joint"):
                    at = dict(jt.attrib)
                    at.update(name=name, pos=fmt(num(at["pos"]) * d))
                    if "axis" in at:
                        at["axis"] = fmt(num(at["axis"]) * sg * d)
                    sub(z, "joint", **at)
                for ch in o.findall("body"):
                    visit(ch, z)

            visit(src.find("worldbody/body"), body, True)
            for v in src.findall("equality/connect"):
                at = dict(v.attrib)
                at.update(
                    body1=pre + at["body1"],
                    body2=pre + at["body2"],
                    anchor=fmt(num(at["anchor"]) * d),
                    solref=".002 1",
                )
                sub(eq, "connect", **at)
            for k in ax:
                motor(pre + k)
            if limb == "leg":
                for group, center, sz in [
                    ("thigh", (-3, -3 * sg, -38), (9.5, 11, 38)),
                    ("shin", (-5, 0, -122), (12.5, 11, 34)),
                    ("shoe", (11, 0, -176.6), (27.8, 10.7, 6.15)),
                ]:
                    geo(pre + group, center, sz, cat=2, mask=15)
                # Two sole pads avoid the rounded corners; bottom on the model tread plane.
                for x, n, dx in [(-2.5, "heel", 14), (24.6, "toe", 13.05)]:
                    geo(
                        pre + "shoe",
                        (x, 0, -183.76),
                        (dx, 10.1, 1.04),
                        s + "_" + n,
                        cat=2,
                        mask=15,
                    )
            else:
                geo(pre + "upper", (0, sg * 67, 43), (9, 12, 23), cat=4, mask=19)
                geo(pre + "lower", (0, sg * 76, -15), (10, 10, 37), cat=4, mask=19)
    for k, pr, axis, pt, lim in [
        ("pan", "root", I[2], pan, [-55, 55]),
        ("tilt", "pan", I[1], tilt, [-18, 22]),
    ]:
        o = sub(nodes[pr], "body", name=k)
        nodes[k] = o
        inertia(o)
        sub(
            o,
            "joint",
            name=k,
            axis=fmt(axis),
            pos=fmt(pt * 0.001),
            damping=".001",
            frictionloss=".0008",
            armature=".000018",
            range=fmt(np.radians(lim)),
        )
        motor(k)
    geo("tilt", (0, 0, 124), (19, 18, 16), cat=8, mask=7)
    et.indent(xml)
    fn = S / "Atlas.xml"
    et.ElementTree(xml).write(fn)
    m = mj.MjModel.from_xml_path(str(fn))
    print(
        "model",
        m.nbody,
        m.njnt,
        m.neq,
        m.nu,
        "mass g",
        m.body_mass.sum() * 1000,
        "records",
        len(rows),
    )
    assert m.nu == 20 and m.neq == 6 and m.nbody == len(blocks) + 1


if __name__ == "__main__":
    model()
