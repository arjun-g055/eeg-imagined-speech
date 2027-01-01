"""Build the neutral reference head from the MakeHuman base mesh (CC0). Run in Blender:

  Blender -b -P make_head.py -- <makehuman checkout>/makehuman/data head_reference.stl

The mesh is a mean of the six adult macro targets, closed eyes, cut at the neck, and scaled to adult head
dimensions. It is a display and fitting aid, not a scan of a person.
"""
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np

data, out = [Path(p) for p in sys.argv[sys.argv.index("--") + 1:]]
LENGTH, BREADTH = 195.0, 152.0  # mm, skull length and breadth (without ears) chosen for a head circumference near 56 cm

verts, faces, group = [], [], ""
for line in (data / "3dobjs/base.obj").read_text().splitlines():
    f = line.split()
    if not f:
        continue
    if f[0] == "v":
        verts.append([float(x) for x in f[1:4]])
    elif f[0] == "g":
        group = f[1]
    elif f[0] == "f" and group in ("body", "helper-l-eye", "helper-r-eye"):
        faces.append([int(x.split("/")[0]) - 1 for x in f[1:]])
V = np.array(verts)


def add(path, weight):
    for line in path.read_text().splitlines():
        if line and line[0] != "#":
            i, *d = line.split()
            V[int(i)] += weight * np.array([float(x) for x in d])


macro = data / "targets/macrodetails"
for sex in ("female", "male"):
    add(macro / f"universal-{sex}-young-averagemuscle-averageweight.target", 0.5)
    for origin in ("african", "asian", "caucasian"):
        add(macro / f"{origin}-{sex}-young.target", 1 / 6)
for side in ("left", "right"):
    for p in (data / "targets/expression/units/caucasian").glob(f"eye-{side}-closure.target"):
        add(p, 1.0)

V = np.c_[-V[:, 0], V[:, 2], V[:, 1]] * 100  # mm; x = person's right, y = front, z = up
top = V[sorted({i for f in faces for i in f}), 2].max()
keep = [f for f in faces if V[f, 2].min() > top - 330]
mesh = bpy.data.meshes.new("head")
used = sorted({i for f in keep for i in f})
new = {i: k for k, i in enumerate(used)}
P = V[used]
skull = P[P[:, 2] > top - 110]  # above the ears
size = np.ptp(skull, axis=0)
size[0] = np.ptp(P[P[:, 2] > top - 75, 0])  # above the ears
P = (P - [skull[:, 0].mean(), (skull[:, 1].max() + skull[:, 1].min()) / 2, top - 110]) * [
    BREADTH / size[0], LENGTH / size[1], LENGTH / size[1]]
mesh.from_pydata(P.tolist(), [], [[new[i] for i in f] for f in keep])
ob = bpy.data.objects.new("head", mesh)
bpy.context.scene.collection.objects.link(ob)
ob.modifiers.new("s", "SUBSURF").levels = 2
bm = bmesh.new()
bm.from_object(ob, bpy.context.evaluated_depsgraph_get())
bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(0, 0, -158), plane_no=(0, 0, 1), clear_inner=True)
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
crown = max(bm.faces, key=lambda f: f.calc_center_median().z)
if crown.normal.z < 0:  # the mesh is open, so Blender can turn all faces inwards
    bmesh.ops.reverse_faces(bm, faces=bm.faces)
bmesh.ops.triangulate(bm, faces=bm.faces)
final = bpy.data.meshes.new("final")
bm.to_mesh(final)
ob.modifiers.clear()
ob.data = final
bpy.ops.object.select_all(action="DESELECT")
ob.select_set(True)
bpy.context.view_layer.objects.active = ob
bpy.ops.export_mesh.stl(filepath=str(out), use_selection=True)
A = np.array([v.co for v in final.vertices])
print("HEAD", len(A), A.min(0), A.max(0), "scale", LENGTH / size[1] , BREADTH / size[0])
