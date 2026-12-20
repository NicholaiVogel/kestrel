"""Run in Blender on animation/kestrel.blend. Bake local geometry, never motion."""

import bpy, json, numpy as np
from pathlib import Path
from mathutils import Matrix

out = Path(__file__).resolve().parents[1] / "public"
sc = bpy.context.scene
sc.frame_set(1)
dg = bpy.context.evaluated_depsgraph_get()
links = {}
mats = {}
for ob in bpy.context.visible_objects:
    if ob.hide_render or ob.type not in ("MESH", "CURVE", "FONT"):
        continue
    root = ob.parent
    while root and not root.get("rigid_body"):
        root = root.parent
    if not root:
        continue
    link = root["rigid_body"]
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    me.calc_loop_triangles()
    count = len(me.loop_triangles)
    if not count:
        ev.to_mesh_clear()
        continue
    xyz = np.empty((len(me.vertices), 3), "f")
    me.vertices.foreach_get("co", xyz.ravel())
    norm = np.empty((len(me.loops), 3), "f")
    me.corner_normals.foreach_get("vector", norm.ravel())
    idx = np.empty((count, 3), "i")
    me.loop_triangles.foreach_get("vertices", idx.ravel())
    loop = np.empty_like(idx)
    me.loop_triangles.foreach_get("loops", loop.ravel())
    mi = np.empty(count, "i")
    me.loop_triangles.foreach_get("material_index", mi)
    R = root.matrix_world.copy()
    if R.to_3x3().determinant() < 0:
        R = R @ Matrix.Diagonal((1, -1, 1, 1))
    a = np.array(R.inverted() @ ev.matrix_world)
    xyz = xyz @ a[:3, :3].T + a[:3, 3]
    norm = norm @ np.linalg.inv(a[:3, :3])
    norm /= np.maximum(np.linalg.norm(norm, axis=1, keepdims=True), 1e-9)
    if np.linalg.det(a[:3, :3]) < 0:
        idx = idx[:, ::-1]
        loop = loop[:, ::-1]
    for matnum in set(mi):
        mat = me.materials[int(matnum)] if me.materials else None
        name = mat.name if mat else "plain"
        tag = mats.setdefault(name, len(mats))
        use = mi == matnum
        pos = xyz[idx[use].ravel()]
        ns = norm[loop[use].ravel()]
        assert np.abs(pos).max() < 0.655, (ob.name, pos.min(0), pos.max(0))
        packed = np.c_[
            np.rint(pos * 50000), np.rint(ns * 127), np.full(len(pos), tag)
        ].astype("<i2")
        links.setdefault(link, []).append(packed)
    ev.to_mesh_clear()
meta = {"materials": list(mats), "links": []}
with (out / "robot.bin").open("wb") as f:
    for k, arrs in links.items():
        points, ix = np.unique(np.concatenate(arrs), axis=0, return_inverse=True)
        ix = ix.ravel()
        offset = f.tell()
        vert = np.empty((len(points), 10), dtype="u1")
        vert[:, :6] = points[:, :3].copy().view("u1")
        vert[:, 6:] = points[:, 3:].astype("i1").view("u1")
        f.write(vert.tobytes())
        wide = len(points) >= 65535
        f.write(ix.astype("<u4" if wide else "<u2").tobytes())
        meta["links"].append([k, offset, len(points), len(ix), wide])
print("robot", len(links), sum(x[3] for x in meta["links"]) // 3, list(mats))
(out / "robot.json").write_text(json.dumps(meta))
