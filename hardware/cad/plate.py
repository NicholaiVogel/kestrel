from pathlib import Path
import trimesh as tm, numpy as np, csv, json
import lib3mf as lib

w = lib.get_wrapper()
P = Path(__file__).resolve().parents[1]
C = P / "fit"
D = C / "solids"
D.mkdir(parents=True, exist_ok=True)
rows = list(csv.DictReader((P / "docs/assembly.csv").open()))
plates = {}
bom = []
for row in rows:
    k = row["link"]
    s = k[0] if k.startswith(("Larm", "Rarm", "Rleg", "Lleg")) else ""
    n = row["part"]
    name = (s + "-" if s else "") + n
    if row["type"] not in ("print", "cut"):
        continue
    t = tm.load(P / row["source"])
    if int(row["reflect_y"]) < 0:
        t.apply_transform(np.diag([1, -1, 1, 1]))
    f = D / (name + ".stl")
    t.export(f)
    t = tm.load(f)
    assert (
        t.is_volume
        and len(t.split(only_watertight=False)) == 1
        and np.linalg.norm(
            t.center_mass - np.array([float(row[k]) for k in ("x_mm", "y_mm", "z_mm")])
        )
        < 0.001
    ), (name, t.is_volume)
    category = (
        "Tread"
        if n == "13-tread"
        else (
            "Leg-" + s
            if "leg_" in k
            else "Arms"
            if "arm_" in k
            else "Head"
            if k in ["pan", "tilt"]
            else "Bridge"
            if n.startswith("70")
            else "Trays"
        )
    )
    if row["type"] == "cut":
        category = "Link-stock"
    else:
        plates.setdefault(category, []).append(name)
    bom.append([name, k, category, row["mass_g"], *np.round(t.extents, 3)])
with (C / "print-list.csv").open("w") as f:
    a = csv.writer(f)
    a.writerow("id body tray grams x_mm y_mm z_mm".split())
    a.writerows(bom)
for title, parts in plates.items():
    layout = []
    x = 6
    y = 6
    height = 0
    for n in sorted(parts, key=lambda n: -tm.load(D / (n + ".stl")).extents[1]):
        length, width, z = tm.load(D / (n + ".stl")).extents
        ang = 90 if z > length else 0
        size = z if ang else length
        if x + size > 170:
            x = 6
            y += height + 6
            height = 0
        layout.append((n, x, y, ang))
        x += size + 6
        height = max(width, height)
    m = w.CreateModel()
    boxes = {}
    for n, x, y, ang in layout:
        t = tm.load(D / (n + ".stl"))
        assert t.is_volume and len(t.split(only_watertight=False)) == 1
        t.apply_transform(
            tm.transformations.rotation_matrix(np.deg2rad(ang), [0, 1, 0])
        )
        t.apply_translation(np.array([x, y, 0]) - t.bounds[0])
        lo, hi = t.bounds
        for name, (c, d) in boxes.items():
            assert ((hi[:2] + 3 < c[:2]) | (d[:2] + 3 < lo[:2])).any(), (name, n)
        assert hi[:2].max() < 175
        boxes[n] = t.bounds
        o = m.AddMeshObject()
        o.SetName(n)
        o.SetGeometry(
            [lib.Position(tuple(v)) for v in t.vertices],
            [lib.Triangle(tuple(v)) for v in t.faces],
        )
        assert o.IsManifoldAndOriented()
        m.AddBuildItem(o, w.GetIdentityTransform())
    path = C / (title + ".3mf")
    m.QueryWriter("3mf").WriteToFile(str(path))
    r = w.CreateModel()
    r.QueryReader("3mf").ReadFromFile(str(path))
    it = r.GetMeshObjects()
    saved = []
    while it.MoveNext():
        o = it.GetCurrentMeshObject()
        assert o.IsManifoldAndOriented()
        n = o.GetName()
        saved.append(n)
        v = np.array(
            [list(o.GetVertex(k).Coordinates) for k in range(o.GetVertexCount())]
        )
        assert np.allclose(boxes[n], [v.min(0), v.max(0)], atol=1e-4)
    assert sorted(saved) == sorted(boxes)
    print(
        "3MF verified:", saved, "max bounds", np.max(list(boxes.values()), axis=(0, 1))
    )
