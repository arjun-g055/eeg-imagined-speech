# /// script
# requires-python = "==3.12.*"
# dependencies = ["cadquery==2.8.0", "numpy", "scipy", "trimesh==4.6.12", "shapely", "networkx", "rtree", "embreex"]
# ///
"""Parametric model of the wearable: cap, electrode holders, lead clips, enclosure, wires.

Run: uv run vocoder_cad.py <work dir that holds pcb.step>   (build.sh does all steps)
Writes ../step, ../stl, ../reference/fit_report.json, and placed meshes for the renders in <work dir>/scene.
Every dimension in `P` is a proposal. The board comes from the KiCad file, see ../reference/pcb_geometry.json.

Frames, mm. Head: x right, y front, z up. Enclosure: board corner at the origin, x along the 62 mm side,
z away from the head, z = 0 at the underside of the board.
"""
import json
import sys
import zipfile
from itertools import combinations
from pathlib import Path

import cadquery as cq
import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = Path(sys.argv[1]).resolve()
SCENE = WORK / "scene"
for d in (SCENE, ROOT / "step", ROOT / "stl"):
    d.mkdir(parents=True, exist_ok=True)
PCB = json.loads((ROOT / "reference/pcb_geometry.json").read_text())
ELE = json.loads((ROOT / "reference/electrodes.json").read_text())

P = dict(
    # enclosure
    wall=2.0, floor=2.0, lid=2.4, post_h=3.0, pcb_gap=1.5, cable_room_x=9.5, plug_room_y=9.0,
    tray_z=7.2, tray_t=1.2, split_z=11.5, lip=1.2, play=0.2, corner_r=6.0,
    cell=(36.0, 29.0, 4.75), cell_xy=(8.0, 10.0), cell_swell=1.05,  # Adafruit 1578, listed size
    # cap and electrode holder
    hair_gap=2.0, cap_t=1.2, cup_d=10.0, cup_h=2.5,  # 10 mm cup electrode, listed size
    flange_d=22.0, flange_t=1.2, neck_od=18.6, neck_id=16.2, holder_h=10.1, travel=1.5,  # the carrier moves +-travel
    # wires
    lead_d=1.3, hookup_d=1.0,
)
X0, X1 = -P["cable_room_x"], PCB["size"][0] + P["pcb_gap"]  # inside of the enclosure
Y0, Y1 = -P["plug_room_y"], PCB["size"][1] + P["pcb_gap"]
W = P["wall"]
Z_FLOOR = -P["post_h"]
Z_BASE = Z_FLOOR - P["floor"]
Z_TRAY = P["tray_z"] + P["tray_t"]
Z_IN = Z_TRAY + P["cell"][2] + P["cell_swell"]
Z_TOP = Z_IN + P["lid"]
SCREWS = [(-6.0, -5.5), (59.5, -5.2)]
TABS_X = [12.0, 42.0]
LUGS_X = [6.0, 48.0]


def box(x0, x1, y0, y1, z0, z1, r=0.0):
    b = cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0, centered=False).translate((x0, y0, z0))
    return b.edges("|Z").fillet(r) if r else b


def cyl(x, y, z0, z1, d):
    return cq.Workplane("XY").circle(d / 2).extrude(z1 - z0).translate((x, y, z0))


# ---------------------------------------------------------------- enclosure
def base():
    s = box(X0 - W, X1 + W, Y0 - W, Y1 + W, Z_BASE, P["split_z"], P["corner_r"]).faces("<Z").edges().chamfer(1.2)
    s = s.cut(box(X0, X1, Y0, Y1, Z_FLOOR, 50, P["corner_r"] - W))
    for x, y, d in PCB["holes"].values():
        s = s.union(cyl(x, y, Z_FLOOR - 0.5, 0, 5.5)).cut(cyl(x, y, -4, 0, 3.2))  # M2 heat-set insert
    for x, y in SCREWS:
        s = s.union(cyl(x, y, Z_FLOOR - 0.5, P["tray_z"], 6.0)).cut(cyl(x, y, P["tray_z"] - 6, P["tray_z"], 3.4))
    for x in (4, 50):  # ledges that carry the tray on the other long side
        s = s.union(box(x, x + 8, Y1 - 0.8, Y1 + 0.5, P["tray_z"] - 4, P["tray_z"]))
    for x in TABS_X:
        s = s.cut(box(x - 5.3, x + 5.3, Y1 - 0.1, Y1 + 1.2, 8.5, 9.9))
    jy = PCB["parts"]["J2"]["pos"][1]
    s = s.cut(box(X0 - W - 1, X0 + 1, jy - 7.7, jy + 7.7, 2.0, 50))  # electrode cable, open at the top so that the crimped plug goes in
    post = box(-8.4, -3.2, jy - 7.5, jy + 7.5, Z_FLOOR - 0.5, 1.5).cut(box(-7.2, -4.4, jy - 9, jy + 9, -1.2, 0.2))
    s = s.union(post)  # a 2.5 mm cable tie holds the ten wires on this post; it is low enough to unplug J2 above it
    sx = PCB["parts"]["S1"]["pos"][0]
    s = s.cut(box(sx - 3.6, sx + 3.6, Y0 - W - 1, Y0 + 1, 2.3, 50))  # power slider, also put in from the top
    for k in (-1, 1):
        a, b = sorted((sx + k * 4.0, sx + k * 8.5))
        s = s.union(box(a, b, Y0 + 1.4, Y0 + 2.6, Z_FLOOR - 0.5, 7.0))
    for x in LUGS_X:  # lugs for 15 mm webbing that is sewn to the cap
        for y0, y1, c in ((Y0 - W - 6.5, Y0 + 1, Y0 - W - 3.4), (Y1 - 1, Y1 + W + 6.5, Y1 + W + 3.4)):
            lug = box(x - 10, x + 10, y0, y1, Z_BASE, Z_BASE + 2.4, 0.9).cut(box(x - 7.8, x + 7.8, c - 1.1, c + 1.1, -50, 50))
            s = s.union(lug.cut(box(X0, X1, Y0, Y1, Z_FLOOR, 50)))
    return s


def tray():
    c, pl, t = P["cell_xy"], P["play"], 1.2
    s = box(X0 + 0.3, X1 - 0.3, Y0 + 0.3, Y1 - 0.3, P["tray_z"], Z_TRAY, 3.7)
    lx, ly, _ = P["cell"]
    a = box(c[0] - 0.5 - t, c[0] + lx + 0.5 + t, c[1] - 0.5 - t, c[1] + ly + 0.5 + t, P["tray_z"], Z_TRAY + 4.0, 1.5)
    a = a.cut(box(c[0] - 0.5, c[0] + lx + 0.5, c[1] - 0.5, c[1] + ly + 0.5, Z_TRAY, 50))
    a = a.cut(box(c[0] + lx, c[0] + lx + 5, c[1] + 2, c[1] + 10, Z_TRAY, 50))  # cell leads
    s = s.union(a)
    s = s.cut(box(45.5, 56.5, Y0 - 1, 1.5, 0, 50))  # reach the battery plug J1, and nothing else
    led = PCB["parts"]["D4"]["pos"]
    for dy in (0, -0.6, -1.2, -1.8):  # room for the light pipe when the lid tilts in
        s = s.cut(cyl(led[0], led[1] + dy, 0, 50, 3.8))
    for x, y in SCREWS:
        s = s.cut(cyl(x, y, 0, 50, 3.0))
    return s


def lid():
    pl = P["play"]
    s = box(X0 - W, X1 + W, Y0 - W, Y1 + W, P["split_z"], Z_TOP, P["corner_r"]).faces(">Z").edges().fillet(1.5)
    s = s.cut(box(X0, X1, Y0, Y1, 0, Z_IN, P["corner_r"] - W))
    o = box(X0 + pl, X1 - pl, Y0 + pl, Y1 - pl, Z_TRAY + 0.1, P["split_z"] + 2, P["corner_r"] - W - pl)
    i = box(X0 + pl + P["lip"], X1 - pl - P["lip"], Y0 + pl + P["lip"], Y1 - pl - P["lip"], 0, 50, 2.5)
    ring = o.cut(i).union(box(X0 - 0.5, X1 + 0.5, Y0 - 0.5, Y1 + 0.5, P["split_z"], P["split_z"] + 2, 4.4).cut(i))
    s = s.union(ring)
    for x in TABS_X:
        s = s.union(box(x - 5, x + 5, Y1 - pl - P["lip"], Y1 + 0.8, 8.7, 9.6))
    for x, y in SCREWS:
        s = s.union(cyl(x, y, Z_TRAY + 0.05, Z_IN + 0.5, 5.8)).union(cyl(x, y, P["split_z"] + 0.2, Z_IN + 0.5, 8.0))
        s = s.cut(cyl(x, y, 0, 50, 2.8)).cut(cyl(x, y, Z_TOP - 1.7, 50, 5.2))
    (cx0, cy0), (lx, ly, _) = P["cell_xy"], P["cell"]
    for rib in (box(X0 + 1, cx0 + lx - 1, cy0 - 3.9, cy0 - 2.3, Z_TRAY + 0.8, Z_IN + 0.5), box(X0 + 1, X1 - 1, cy0 + ly + 2.9, cy0 + ly + 4.5, Z_TRAY + 0.8, Z_IN + 0.5),
                box(cx0 - 3.9, cx0 - 2.3, cy0 - 3, cy0 + ly + 3, Z_TRAY + 0.8, Z_IN + 0.5)):
        s = s.union(rib)  # stiffness, so that a load on the lid does not reach the cell
    jy, sx = PCB["parts"]["J2"]["pos"][1], PCB["parts"]["S1"]["pos"][0]
    s = s.union(box(X0 - W, X0, jy - 7.5, jy + 7.5, 5.5, P["split_z"] + 1)).union(box(sx - 3.4, sx + 3.4, Y0 - W, Y0, 5.7, P["split_z"] + 1))  # tongues close the windows
    wedge = cq.Workplane("YZ").polyline([(jy - 9, 5), (jy - 6.0, 5), (jy - 7.5, P["split_z"]), (jy - 9, P["split_z"])]).close().extrude(1.5 * W).translate((X0 - 1.5 * W, 0, 0))
    s = s.cut(wedge)  # the lid turns in without touching the notch
    s = s.cut(cyl(*PCB["parts"]["D4"]["pos"], 0, 50, 3.1))
    cx, cy = (X0 + X1) / 2, (Y0 + Y1) / 2
    for dx, size, line in ((-6, 7, "Vocoder"), (3, 3.3, "Research prototype"), (8.5, 3.3, "Not a medical device")):
        s = s.cut(cq.Workplane("XY").text(line, size, 1.0, font="Helvetica", combine=False).rotate((0, 0, 0), (0, 0, 1), 90).translate((cx + dx, cy, Z_TOP - 0.4)))
    return s


def slider():
    sx = PCB["parts"]["S1"]["pos"][0] + 1.0  # shown in one end position; the travel is 2 mm
    s = box(sx - 2, sx + 2, Y0 - W - 1.5, 2.5, 2.6, 5.4).union(box(sx - 6, sx + 6, Y0 + 0.15, Y0 + 1.25, 0.8, 6.8))
    return s.cut(box(sx - 0.9, sx + 0.9, 0.9, 5, 0, 9))


def grommet(half):
    """Soft part in two halves. The ten wires lie side by side in one slot; the cable tie takes the pull, not this part."""
    jy = PCB["parts"]["J2"]["pos"][1]
    s = box(X0 - W - 0.5, X0 + 0.5, jy - 7.6, jy + 7.6, 2.1, 5.4)
    for x in (X0 - W - 1, X0 + 0.02):
        s = s.union(box(x, x + 0.98, jy - 8.7, jy + 8.7, 1.0, 6.5))
    s = s.cut(box(X0 - W - 9, X0 + 9, jy - 6.3, jy + 6.3, 3.2, 4.2))
    return s.intersect(box(-50, 50, 0, 99, *((-9, 3.7) if half == "lower" else (3.7, 9))))


def switch():  # C&K JS102011SAQN from its data sheet; KiCad has no model. The lever height is scaled from the drawing, +-0.5 mm.
    x, y = PCB["parts"]["S1"]["pos"]
    s = box(x - 4.5, x + 4.5, y - 1.8, y + 1.8, 1.65, 5.1)
    lever = box(x + 0.25, x + 1.75, y - 3.8, y - 1.7, 3.4, 4.9)
    pins = [box(x + k * 2.5 - 0.3, x + k * 2.5 + 0.3, y + 1.7, y + 3.9, 1.62, 1.92) for k in (-1, 0, 1)]
    for q in [lever] + pins:
        s = s.union(q)
    return s


def smooth(points, sigma=5.0):
    """Round the corners of a polyline with a Gaussian along its length (mm). The ends and their directions stay. Sampled every 3 mm or closer."""
    q = np.asarray(points, float)
    at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    keep = np.r_[True, np.diff(at) > 1e-6]
    fine = np.linspace(0, at[-1], max(8, int(at[-1] * 4)))
    line = np.array([np.interp(fine, at[keep], c) for c in q[keep].T]).T
    k = min(len(line) - 1, int(16 * sigma))
    r = np.pad(line, ((k, k), (0, 0)), mode="reflect", reflect_type="odd")
    r = gaussian_filter1d(r, sigma / fine[1], axis=0)[k:-k]
    return r[np.linspace(0, len(r) - 1, max(4, int(at[-1] / min(3, sigma)))).round().astype(int)]


def tube(points, d, sigma=5.0):
    line = smooth(points, sigma)
    for tol in (0.02, 0.05, 0.01, 0.1, 0.2):  # OCC cannot sweep every spline, so try a few that are equally good
        path = cq.Wire.assembleEdges([cq.Edge.makeSplineApprox([cq.Vector(*map(float, p)) for p in line], tol=tol)])
        prof = cq.Workplane(cq.Plane(origin=path.startPoint().toTuple(), normal=path.tangentAt(0).toTuple())).circle(d / 2)
        try:
            s = cq.Workplane(prof.sweep(cq.Workplane(path), isFrenet=False).val())
        except Exception:  # OCC raises its own error types
            continue
        b, expected = s.val().BoundingBox(), np.pi * d**2 / 4 * path.Length()
        inside = (np.array([b.xmin, b.ymin, b.zmin]) > line.min(0) - d).all() and (np.array([b.xmax, b.ymax, b.zmax]) < line.max(0) + d).all()
        if inside and abs(s.val().Volume() / expected - 1) < 0.05:  # no spikes
            return s
    raise SystemExit(f"cannot make the wire from {points[0]} to {points[-1]}")


j1, j2, led = (PCB["parts"][k]["pos"] for k in ("J1", "J2", "D4"))
ox, oy = PCB["kicad_origin"]
board = cq.Workplane(cq.importers.importStep(str(WORK / "pcb.step")).val().translate(cq.Vector(-ox, oy, 0)))
cell = box(P["cell_xy"][0], P["cell_xy"][0] + P["cell"][0], P["cell_xy"][1], P["cell_xy"][1] + P["cell"][1], Z_TRAY, Z_TRAY + P["cell"][2], 1.0)
ENC = {  # name: (shape, colour group)
    "base": (base(), "shell"), "tray": (tray(), "tray"), "lid": (lid(), "shell"), "slider": (slider(), "dark"),
    "grommet": (grommet("lower"), "rubber"), "grommet_top": (grommet("upper"), "rubber"), "pcb": (board, "pcb"), "switch_S1": (switch(), "dark"), "cell": (cell, "cell"),
    "light_pipe": (cyl(*led, 3.0, Z_TOP, 3.0).union(cyl(*led, Z_IN - 0.8, Z_IN, 4.4)), "clear"),
    "plug_J2": (box(-2.3, 0.65, j2[1] - 6.9, j2[1] + 6.9, 1.9, 5.3), "plug"),
    "plug_J1": (box(j1[0] - 1.95, j1[0] + 3.95, -1.3, 0.7, 2.0, 6.2), "plug"),
    "cable_tie": (box(-7.05, -4.55, j2[1] - 8.7, j2[1] + 8.7, -1.05, 5.3, 0).cut(box(-9, -3, j2[1] - 7.65, j2[1] + 7.65, 0.05, 4.3)), "plug"),
    "cell_lead_pos": (tube([(44, 14, 11), (47.5, 11, 11), (50.2, 3, 10.3), (51.0, -4.5, 7.6), (51.5, -4.4, 4.9), (51.5, -1.3, 4.1)], 1.2, 0.8), "wire_red"),
    "cell_lead_neg": (tube([(44, 16, 11), (48.5, 13, 11), (52.3, 4, 10.3), (53.2, -4.5, 7.6), (53.5, -4.4, 4.9), (53.5, -1.3, 4.1)], 1.2, 0.8), "wire_dark"),
}
for k, (x, y, _) in PCB["holes"].items():
    ENC[f"screw_{k}"] = (cyl(x, y, 1.62, 3.2, 3.8).union(cyl(x, y, -3.0, 1.7, 1.95)), "nylon")
for k, (x, y) in enumerate(SCREWS):
    ENC[f"lid_screw_{k + 1}"] = (cyl(x, y, Z_TOP - 1.7, Z_TOP - 0.1, 4.7).union(cyl(x, y, P["tray_z"] - 5, Z_TOP - 1.6, 2.45)), "metal")

# ---------------------------------------------------------------- surface of the head and cap
head = trimesh.load(ROOT / "reference/head_reference.stl")
head.merge_vertices()
assert head.face_normals[head.triangles_center[:, 2].argmax(), 2] > 0.5, "the normals of the head point inwards"
C = np.array([0.0, -10.0, 25.0])
unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)


def scalp(dirs):
    """Outer skin along rays from C, and smoothed outward normals."""
    dirs = np.atleast_2d(dirs)
    dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    p, ray, tri = head.ray.intersects_location(C + 400 * dirs, -dirs)
    t = np.linalg.norm(p - (C + 400 * dirs[ray]), axis=1)
    out, nor = np.zeros_like(dirs), np.zeros_like(dirs)
    for i in range(len(dirs)):
        sel = np.where(ray == i)[0]
        j = sel[np.argmin(t[sel])]
        out[i], nor[i] = p[j], head.face_normals[tri[j]]
    return out, nor


AZ = np.radians([0, 25, 47, 66, 78, 100, 112, 128, 150, 180])
ZB = PchipInterpolator(np.r_[-AZ[1], AZ, np.pi + 0.5], [31, 29, 31, 13.5, 9.0, 8.0, 8.0, 1.0, -12, -24, -28, -24])
az_dir = lambda az, th: np.c_[np.sin(th) * np.sin(az), np.sin(th) * np.cos(az), np.cos(th)]
th_grid = np.radians(np.linspace(20, 140, 121))
ring_az = np.linspace(-np.pi, np.pi, 121)
edge_th = []
for a in ring_az:
    p, _ = scalp(az_dir(np.full_like(th_grid, a), th_grid))
    edge_th.append(np.interp(-ZB(abs(a)), -p[:, 2], th_grid))
edge_th = np.array(edge_th)
th_edge = lambda a: np.interp(a, ring_az, edge_th)
TH0 = edge_th.mean()


def cap_points(az, r, h):
    """Point of the cap at azimuth az and radius r (1 = edge), h mm above the skin."""
    az, r = np.broadcast_arrays(np.asarray(az, float), np.asarray(r, float))
    th = TH0 * r + (th_edge(az) - TH0) * r**3
    p, n = scalp(az_dir(az.ravel(), th.ravel()))
    return (p + h * n).reshape(*az.shape, 3)


def panel(r1=1.0, r0=None, az0=0.0, lift=0.0, t=P["cap_t"], nr=31):
    """One half of the cap, or of a band on it. The halves are sewn on the midline; the hole at Cz is the top of both."""
    r0 = r0 or (P["neck_od"] / 2 + 0.1) / np.linalg.norm(scalp([(0, 0, 1)])[0][0] - C) / TH0
    az, r = np.meshgrid(np.linspace(0, np.pi, 61), np.linspace(r0, r1, nr), indexing="ij")
    grid = cap_points(az, r, 0)
    grid[[0, -1], :, 0] = 0  # the seam is exactly on the midline
    full = np.concatenate([grid[:0:-1] * [-1, 1, 1], grid, grid[-2::-1] * [-1, 1, 1]])  # smooth across the seam
    full = np.stack([gaussian_filter(full[..., k], (1.5, 1.0 if nr > 9 else 0), mode="nearest") for k in range(3)], -1)
    n = np.cross(np.gradient(full, axis=0), np.gradient(full, axis=1))
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    grid, n = (q[len(grid) - 1:2 * len(grid) - 1] for q in (full, n))
    assert (np.einsum("ijk,ijk->ij", n, grid - C) > 0).all(), "cap normals point into the head"
    grid = (grid + (P["hair_gap"] + lift) * n)[int(round(az0 / np.pi * 60)):]
    grid[[0, -1] if az0 == 0 else -1, :, 0] = 0
    skin = cq.Face.makeSplineApprox([[cq.Vector(*p) for p in row] for row in grid], tol=0.1, minDeg=3, maxDeg=3)
    s = skin.thicken(t)
    assert s.isValid() and grid[..., 2].max() < s.BoundingBox().zmax < 130, "cap panel failed"
    return s


right_panel = panel()  # the reference head is symmetric
cap = cq.Workplane(cq.Compound.makeCompound([right_panel, right_panel.mirror("YZ")]))
print("cap", flush=True)
CAP_OUT = P["hair_gap"] + P["cap_t"]


def on_cap(p, h):
    """Move p onto the cap, h mm above its outer face."""
    q, n = scalp([np.asarray(p, float) - C])
    return q[0] + (CAP_OUT + h) * n[0]


def place(shape, origin, normal, xdir):
    return shape.val().located(cq.Plane(origin=tuple(map(float, origin)), xDir=tuple(map(float, xdir)), normal=tuple(map(float, normal))).location)


def tangent(n, towards):
    t = np.asarray(towards, float)
    return unit(t - t @ n * n)


# ---------------------------------------------------------------- electrode holder, z = 0 on the skin, lead leaves along +x
fd, ft, no, ni, hh, tr = P["flange_d"], P["flange_t"], P["neck_od"], P["neck_id"], P["holder_h"], P["travel"]
zf = P["hair_gap"] - ft
mid = zf + ft + tr  # underside of the collar in the middle of the travel
roof = hh - 1.4  # underside of the cap
LEAD_Z = CAP_OUT + 2.15
skirt = LEAD_Z + 0.75  # the cap ends above the lead, so it can turn
slot = box(0, 14, -0.9, 0.9, LEAD_Z - 0.75, 20)


def bayonet():
    """Entry slots and turn slots for the two lugs, as seen with the cap locked."""
    rings = None
    for a in (90, 270):
        for z0, z1, half0, half1 in ((lug_z0 - 0.15, lug_z1 + 0.15, -14, 52), (0, lug_z1 + 0.15, 24, 52)):
            q = cyl(0, 0, z0, z1, no + 2.0).cut(cyl(0, 0, 0, 30, no - 0.5))
            w1, w2 = np.radians(a + half0), np.radians(a + half1)
            fan = [(0, 0)] + [(20 * np.cos(t), 20 * np.sin(t)) for t in np.linspace(w1, w2, 7)]
            q = q.intersect(cq.Workplane("XY").polyline(fan).close().extrude(30))
            if half0 < 0:  # a ridge of 0.3 mm keeps the lug in the locked position; the foam pushes the cap against it
                w1, w2 = np.radians(a + 13.5), np.radians(a + 17)
                q = q.cut(cq.Workplane("XY").polyline([(0, 0), (20 * np.cos(w1), 20 * np.sin(w1)), (20 * np.cos(w2), 20 * np.sin(w2))]).close().extrude(lug_z0 + 0.15))
            rings = q if rings is None else rings.union(q)
    return rings


lug_z0, lug_z1 = skirt + 1.1, skirt + 2.1
lugs = box(-2, 2, -no / 2 - 0.75, no / 2 + 0.75, lug_z0, lug_z1).cut(cyl(0, 0, 0, 30, ni))
bead = cyl(0, 0, CAP_OUT + 1.3, CAP_OUT + 1.65, no + 0.5)  # the clamp ring snaps over it
HOLDER = {
    "holder_base": cyl(0, 0, zf, zf + ft, fd).union(cyl(0, 0, zf, roof - 0.05, no)).union(bead).cut(cyl(0, 0, zf + ft, 20, ni)).cut(cyl(0, 0, -5, 20, 13.2)).union(lugs).cut(slot),
    "holder_clamp": cyl(0, 0, CAP_OUT, CAP_OUT + 1.25, fd + 1.5).cut(cyl(0, 0, 0, 20, no + 0.2)).cut(box(-2.4, 2.4, -no / 2 - 1.1, no / 2 + 1.1, 0, 20)),  # notches for the lugs
    "carrier": cyl(0, 0, 1.3, roof - tr - 0.1, 12.6).union(cyl(0, 0, mid, mid + 1.2, ni - 0.4)).cut(cyl(0, 0, 0, 2.75, 10.3)).cut(cyl(0, 0, 0, 20, 4.0)).cut(box(0, 12, -0.9, 0.9, 0, 20)),
    "spring_ring": cyl(0, 0, mid + 1.2, roof, ni - 0.3).cut(cyl(0, 0, 0, 20, 12.9)).cut(box(0, 12, -1.0, 1.0, 0, 20)),
    "holder_cap": cyl(0, 0, skirt, hh, no + 3.8).cut(cyl(0, 0, 0, roof, no + 0.3)).cut(cyl(0, 0, 0, 20, 5.0)).cut(bayonet()),
    "cup": cyl(0, 0, 0.2, 0.2 + P["cup_h"], P["cup_d"]).cut(cyl(0, 0, 0, 2.0, 7.5)).cut(cyl(0, 0, 0, 9, 2.0)),
}
HOLDER["holder_cap"] = HOLDER["holder_cap"].faces(">Z").edges("%CIRCLE").edges(cq.selectors.RadiusNthSelector(-1)).fillet(0.6)
HOLDER_COLOUR = {"holder_base": "holder", "holder_clamp": "holder", "carrier": "holder", "spring_ring": "foam", "cup": "silver"}  # the cap of each holder has the colour of its group
WEAR = {}  # name: (shape, colour group) in the head frame
EEG = {k: e for k, e in ELE["electrodes"].items() if e["group"] != "reference"}
lead_start = {}
AIM = {"Fz": (-0.75, -1, 0), "Cz": (0.1, -1, 0), "Fpz": (0.5, 0, 1), "F7": (0, -0.6, 1), "FC5": (0, -1, 0.5), "T7": (0, -1, 0.75), "CP5": (0, -0.5, 1),
       "FC6": (0, -1, 0.5), "CP6": (0, -0.5, 1)}
for name, e in EEG.items():
    p, n = np.array(e["pos"]), unit(e["normal"])
    if e["group"] in ("eeg", "bias"):
        t = tangent(n, AIM[name])
        if name != "Cz":
            cap = cq.Workplane(cq.Compound.makeCompound([q.cut(place(cyl(0, 0, -6, 12, no + 0.2), p, n, t)) for q in cap.val().Solids()]))
        for part, s in HOLDER.items():
            WEAR[f"{name}.{part}"] = (place(s, p, n, t), HOLDER_COLOUR.get(part, e["group"]))
        lead_start[name] = [p + n * LEAD_Z + t * q for q in (6.6, 11.8)] + [p + n * (CAP_OUT + 1.8) + t * 17]
    else:
        t = tangent(n, (0, 0, -1))
        pad = cyl(0, 0, 0.0, 0.7, 17).union(cyl(0, 0, -1.2, 0.1, 15))
        WEAR[f"{name}.adhesive"] = (place(pad, p, n, t), "adhesive")
        WEAR[f"{name}.cup"] = (place(cyl(0, 0, 0.7, 2.6, P["cup_d"]).faces(">Z").edges().fillet(0.9), p, n, t), e["group"])
WEAR["cap"] = (cap.val(), "fabric")
both = lambda s: cq.Compound.makeCompound([s, s.mirror("YZ")])
band = both(panel(1.005, 0.935, lift=P["cap_t"], t=0.9, nr=5)).Solids()  # elastic, with openings for the holders at the edge
for name in ("Fpz", "F7", "T7"):
    p, n = np.array(EEG[name]["pos"]), unit(EEG[name]["normal"])
    band = [q.cut(place(cyl(0, 0, -6, 12, fd + 0.8), p, n, tangent(n, AIM[name]))) for q in band]
WEAR["edge_band"] = (cq.Compound.makeCompound(band), "band")
WEAR["nape_strap"] = (both(panel(0.995, 0.90, az0=np.radians(162), lift=P["cap_t"] + 0.95, t=1.0, nr=5)), "strap")  # hook and loop, sets the size

print("holders", flush=True)
# reference: ear clip on the right lobe
lobe, lx = np.array(ELE["electrodes"]["A2"]["pos"]), 3.3
clip = cyl(0, 0, lx, lx + 2.4, 11).union(cyl(0, 0, -lx - 2.4, -lx, 11))
WEAR["A2.cups"] = (place(clip, lobe, (1, 0, 0), (0, 0, -1)), "silver")
jaw = cyl(0, 0, lx + 2.4, lx + 3.8, 12.5).union(box(0, 10, -2.5, 2.5, lx + 2.4, lx + 3.8)).union(cyl(0, 0, -lx - 3.8, -lx - 2.4, 12.5)).union(
    box(0, 10, -2.5, 2.5, -lx - 3.8, -lx - 2.4)).union(box(9, 10.4, -2.5, 2.5, -lx - 3.8, lx + 3.8))
WEAR["A2.clip"] = (place(jaw, lobe, (1, 0, 0), (0, 0, -1)), "bias")

# ---------------------------------------------------------------- enclosure and lead clips on the cap
def seat(centre_dir, out, xdir, lx, ly, gap):
    """Frame that rests on the cap: returns origin of the underside, axes, and heights of the cap below it."""
    p = on_cap(C + unit(centre_dir), 0)
    out = unit(out)
    ex = tangent(out, xdir)
    ey = np.cross(out, ex)
    g = np.linspace(-0.5, 0.5, 13)
    a, b = np.meshgrid(g * (lx + 16), g * (ly + 16), indexing="ij")
    o = p + a[..., None] * ex + b[..., None] * ey
    hitp, ray, tri = head.ray.intersects_location(o.reshape(-1, 3) + 200 * out, np.tile(-out, (a.size, 1)))
    hgt = np.full(a.size, -1e9)
    for q, r, f in zip(hitp, ray, tri):
        hgt[r] = max(hgt[r], (q - p) @ out + CAP_OUT / max(head.face_normals[f] @ out, 0.5))
    hgt = hgt.reshape(a.shape)
    inside = (abs(a) <= lx / 2) & (abs(b) <= ly / 2)
    lift = hgt[inside].max() + gap
    return p + lift * out, ex, ey, out, (a, b, hgt - lift)


def pad_on(frame, lx, ly, r):
    o, ex, ey, out, (a, b, h) = frame
    face = cq.Face.makeSplineApprox([[cq.Vector(a[i, j], b[i, j], h[i, j]) for j in range(a.shape[1])] for i in range(a.shape[0])], tol=0.05, minDeg=3, maxDeg=5)
    block = box(-lx / 2, lx / 2, -ly / 2, ly / 2, -40, 0, r)
    parts = block.val().split(face)
    top = max(parts.Solids(), key=lambda s: s.BoundingBox().zmax)
    return cq.Workplane(top)


elx, ely = X1 - X0 + 2 * W, Y1 - Y0 + 2 * W
enc_seat = seat((0, -1, 0.17), (0, -1, 0.20), (0, 0, -1), elx - 6, ely - 6, 3.0)
o, ex, ey, out, _ = enc_seat
enc_origin = o + out * (-Z_BASE) - ex * (X0 + X1) / 2 - ey * (Y0 + Y1) / 2
enc_plane = cq.Plane(origin=tuple(enc_origin), xDir=tuple(ex), normal=tuple(out))
to_head = lambda p: enc_origin + p[0] * ex + p[1] * ey + p[2] * out
WEAR["saddle_pad"] = (pad_on(enc_seat, elx - 6, ely - 6, 6).val().located(cq.Plane(origin=tuple(o), xDir=tuple(ex), normal=tuple(out)).location), "foam")

print("pad", flush=True)
for k, (x, y, sgn) in enumerate((x, y, sgn) for x in LUGS_X for y, sgn in ((Y0 - W - 3.4, -1), (Y1 + W + 3.4, 1))):
    a = to_head((x, y, Z_BASE + 1.2))
    b = on_cap(to_head((x, y + sgn * 11, Z_BASE - 9)), 0.6)
    along, width = unit(b - a), ex
    nrm = unit(np.cross(along, width))
    strap = box(-3, np.linalg.norm(b - a) + 4, -7.3, 7.3, -0.5, 0.5)
    WEAR[f"webbing_{k + 1}"] = (place(strap, a, nrm, along), "strap")

PITCH = 8.0
SIDES = {"left": ["CP5", "T7", "FC5", "F7", "Fz"], "right": ["Cz", "Fpz", "FC6", "CP6", "A2"]}  # from left to right
half_w = 2.5 * PITCH + 1
clip_part = box(-half_w - 4, half_w + 4, -10, 10, 0, 1.8, 2)
for k in range(5):
    x = (k - 2) * PITCH
    b = box(x - 3.6, x + 3.6, -9, 9, 1.0, 6.4).cut(cq.Workplane("XZ").circle(2.75).extrude(40).translate((x, 32.3, 4.6))).cut(box(x - 2.2, x + 2.2, -7.7, 10, 5.6, 9))
    clip_part = clip_part.union(b.cut(box(x - 0.9, x + 0.9, -10, 0, 3.6, 9)))  # rear wall with a slot for the wire is the end stop
for x in (-half_w - 2, half_w + 2):
    for y in (-6, 0, 6):
        clip_part = clip_part.cut(cyl(x, y, -1, 5, 1.6))  # sewing holes
lead_end, hook_end = {}, {}
for side, sg in (("left", -1), ("right", 1)):
    f = seat((sg * 27, -56, 62), (sg * 0.30, -0.55, 0.78), (1, 0, 0), 2 * half_w, 20, 1.5)
    co, cx, cy, cn, _ = f
    if cy[1] < 0:
        raise SystemExit("lead clip is turned")
    pl = cq.Plane(origin=tuple(co), xDir=tuple(cx), normal=tuple(cn)).location
    WEAR[f"clip_{side}"] = (clip_part.val().located(pl), "holder")
    WEAR[f"clip_{side}.pad"] = (pad_on(f, 2 * half_w, 19, 2).val().located(pl), "foam")
    for k, name in enumerate(SIDES[side]):
        x = (k - 2) * PITCH
        rod = lambda d, a, b: cq.Workplane("XZ").circle(d / 2).extrude(a - b).translate((x, a, 4.6))
        grp = "eeg" if name not in ("Fpz", "A2") else "bias"
        WEAR[f"{name}.socket"] = (rod(5.4, 10, -7.6).val().located(pl), "dark")
        WEAR[f"{name}.plug"] = (rod(5.4, 23, 10.2).union(rod(3.4, 27, 23)).val().located(pl), grp)
        w = lambda y, z=4.6: co + x * cx + y * cy + z * cn
        rank = k if sg < 0 else 4 - k  # outer leads turn in first, so the arcs are nested and do not cross
        lead_end[name] = [on_cap(w(37), 3.0), w(26.5)]
        if name not in ("Cz", "Fz", "Fpz"):  # these come from the side and turn into the plug
            lead_end[name] = [on_cap(w(36 + 5.5 * rank) + sg * 10 * cx, 1.0), on_cap(w(42 + 5.5 * rank) + sg * 3 * cx, 1.5)] + lead_end[name]
        hook_end[name] = [w(-7.5), w(-15, 5.2)]


def follow(points, h, step=7.0):
    """Points along the cap between way points, h above the fabric."""
    out_ = []
    for a, b in zip(points[:-1], points[1:]):
        n = max(1, int(np.linalg.norm(b - a) / step))
        out_ += [on_cap(a + (b - a) * k / n, h) for k in range(n)]
    return out_ + [on_cap(points[-1], h)]


VIA = {  # way points on the cap between the electrode and its plug
    "Fz": [(-15, 30, 105), (-18, 0, 107)],
    "F7": [(-65, 45, 58), (-56, 22, 86)],
    "FC5": [(-67, 4, 66)],
    "T7": [(-75, -12, 42), (-70, -18, 62)],
    "CP5": [(-66, -38, 64)],
    "Cz": [],
    "Fpz": [(12, 84, 62), (14, 60, 92), (14, 30, 105), (15, 0, 108)],
    "FC6": [(67, 4, 66)],
    "CP6": [(66, -38, 64)],
    "A2": [(80, -44, 20), (75, -55, 42), (62, -58, 64)],
}
lead_start["A2"] = [lobe + np.array(d) for d in ((7.3, -2, -8.5), (8.5, -10, -14), (5.0, -22, -12), (2, -31, 0))]
WIRES = {}
for name, via in VIA.items():
    pts = lead_start[name] + follow([np.array(v, float) for v in via] + [lead_end[name][0]], 1.0)[:-1 if via else 0] + lead_end[name]
    WIRES[name] = smooth(pts)
    WEAR[f"{name}.lead"] = (tube(pts, P["lead_d"]).val(), "lead_eeg" if name not in ("Fpz", "A2") else "lead_bias")
order = SIDES["left"] + SIDES["right"]  # left to right; the enclosure's +y is the person's right
for k, name in enumerate(order):
    yb = j2[1] + (k - 4.5) * 1.25
    inner = [(-2.3, yb, 3.7), (X0 + 2, yb, 3.7), (X0 - W - 1.5, yb, 3.7)]
    start = [to_head(p) for p in inner] + [to_head((X0 - W - 7, j2[1] + (k - 4.5) * 1.5, 3.7))]
    WEAR[f"{name}.hookup"] = (tube(start + hook_end[name][::-1], P["hookup_d"], 3.0).val(), "wire_dark")

print("wires", flush=True)
# leads of the validation electrodes: below the ear, up behind it, over the edge of the cap, to the lower side of the enclosure
# shortcut: they stop at the wall, because the enclosure has no second opening yet; add one when it is redrawn for the larger board
def on_face(x, y, z, h=1.6):
    if z > -62 and y > 15:
        q, n = scalp([np.array([x, y, z], float) - C])
        return q[0] + h * n[0]
    d = unit([x, y + 20, 0])  # on the neck and behind the ear: rays towards a vertical axis
    p, _, tri = head.ray.intersects_location([np.array([0, -20, z]) + 300 * d], [-d])
    j = np.argmax(p @ d)
    return p[j] + h * np.sign(head.face_normals[tri[j]] @ d) * head.face_normals[tri[j]]


def skin_path(points, h=1.6, step=9.0):
    res = []
    for a, b in zip(points[:-1], points[1:]):
        a, b = np.array(a, float), np.array(b, float)
        n = max(1, int(np.linalg.norm(b - a) / step))
        res += [on_face(*(a + (b - a) * k / n), h) for k in range(n)]
    return res + [on_face(*points[-1], h)]


def to_enclosure(via, k, side):
    """Lead on the skin through the way points, then lead k of the flat bundle (0 is nearest to the ear). side: -1 left, 1 right."""
    at = lambda x, y, z: np.array([side * x, y, z])
    skin = [at(62, 14, -58 - 1.6 * k), at(58, -10, -57 - 1.6 * k), at(50, -36, -50 - 1.6 * k), at(43 - 0.6 * k, -54, -38 - 1.4 * k)]
    cap_ = [(at(40 - 0.9 * k, -68, -30 - 0.9 * k), 1.5), (at(37 - 1.1 * k, -77, -22 - 0.9 * k), 3.2), (at(33 - 1.4 * k, -84, -15 - 0.8 * k), 3.2), (at(28 - 1.6 * k, -90, -11 - 0.8 * k), 4.0)]
    y = (Y0 + Y1) / 2 + side * (23 - 1.6 * k)
    return skin_path([np.array(q, float) for q in via] + skin) + [on_cap(q, h) for q, h in cap_] + [to_head((X1 + W + d, y, 1.0)) for d in (7, 0)]


FACE = {  # way points on the face, place in the bundle
    "VEOG_U": ([(-47, 84, 17), (-60, 72, 15), (-71, 54, 1), (-75, 40, -28), (-71, 24, -50)], 0), "HEOG_L": ([(-68, 58, -6), (-72, 42, -28), (-70, 28, -53)], 1),
    "VEOG_D": ([(-46, 78, -26), (-60, 58, -38), (-68, 34, -57)], 2), "EMG1_A": ([(-42, 80, -52), (-58, 54, -60), (-65, 28, -64)], 3),
    "EMG1_B": ([(-42, 74, -84), (-56, 46, -80), (-62, 26, -70)], 4), "EMG2_A": ([(-38, 30, -112), (-50, 20, -90)], 5), "EMG2_B": ([(-37, 19, -112), (-50, 10, -90)], 6),
    "HEOG_R": ([(68, 58, -6), (72, 42, -28), (70, 28, -53)], 0),
}
AUX = {}
for name, (via, k) in FACE.items():
    p, n = np.array(EEG[name]["pos"]), unit(EEG[name]["normal"])
    if name.startswith("EMG2"):
        pts = [p + n * 1.7 + np.array(d) for d in ((-4, 0, 0), (-9, -2, 0.5), (-18, -6, 2.0))]
    else:
        pts = [p + n * h + tangent(n, np.array(via[0]) - p) * r for r, h in ((4, 1.8), (9, 2.0), (11, 1.9))]
    pts += to_enclosure(via, k, np.sign(via[0][0]))
    AUX[name] = smooth(pts)
    WEAR[f"{name}.lead"] = (tube(pts, P["hookup_d"]).val(), "lead_aux")

# ---------------------------------------------------------------- export
print("export", flush=True)
COLOUR = {"shell": "#CDD0D3", "tray": "#AEB3B8", "dark": "#33373B", "rubber": "#4A4E52", "pcb": "#1F5A3C", "cell": "#B9BDC1", "clear": "#DDE8EE", "plug": "#F2F0EA",
          "wire_red": "#A33A33", "wire_dark": "#3A3E42", "nylon": "#F4F4F2", "metal": "#8E9398", "fabric": "#4E5964", "band": "#39424B", "strap": "#333A41", "holder": "#EDEEEF", "foam": "#8A9096",
          "eeg": "#2F5F8F", "bias": "#3F7F6B", "silver": "#C7CBCE", "eog": "#C98A2B", "emg": "#C98A2B", "adhesive": "#F3E9D6", "lead_eeg": "#2F5F8F",
          "lead_bias": "#3F7F6B", "lead_aux": "#C98A2B", "skin": "#C4BAB2", "gel": "#BFD3DC"}
col = lambda g: cq.Color(*[int(COLOUR[g][i:i + 2], 16) / 255 for i in (1, 3, 5)])
for f in SCENE.glob("*.stl"):
    f.unlink()
manifest = {"colour": COLOUR, "parts": {}, "enclosure_matrix": np.r_[np.c_[ex, ey, out, enc_origin], [[0, 0, 0, 1]]].tolist(), "pcb_origin": [ox, oy]}
enc_asm, full = cq.Assembly(name="vocoder_enclosure"), cq.Assembly(name="vocoder_wearable")
for name, (s, g) in ENC.items():
    enc_asm.add(s, name=name, color=col(g))
    if name != "pcb":  # the renders use the KiCad export with printed layers
        cq.exporters.export(s, str(SCENE / f"enc.{name}.stl"), tolerance=0.02, angularTolerance=0.15)
        manifest["parts"][f"enc.{name}"] = g


def export_zip(asm, name):  # a STEP file of the full board is larger than 20 MB; zipped it is about a tenth
    f = ROOT / f"step/{name}.step"
    asm.export(str(f))
    with zipfile.ZipFile(f"{f}.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.write(f, f.name)
    f.unlink()


export_zip(enc_asm, "enclosure_assembly")
full.add(enc_asm, name="enclosure", loc=enc_plane.location)
for name, (s, g) in WEAR.items():
    full.add(s, name=name.replace(".", "_"), color=col(g))
    cq.exporters.export(cq.Workplane(s), str(SCENE / f"wear.{name}.stl"), tolerance=0.02 if g == "fabric" else 0.03, angularTolerance=0.04 if g == "fabric" else 0.15)
    manifest["parts"][f"wear.{name}"] = g
# section of one holder for the labelled figure
half = box(-40, 40, 0, 40, -40, 40)
SECTION = {**{k: (v, HOLDER_COLOUR.get(k, "eeg")) for k, v in HOLDER.items()}, "scalp": (cyl(0, 0, -5, 0, 44), "skin"),
           "fabric": (cyl(0, 0, P["hair_gap"], CAP_OUT, 44).cut(cyl(0, 0, 0, 9, no + 0.2)), "fabric"),
           "gel": (cyl(0, 0, 0.0, 2.0, 7.5).union(cyl(0, 0, 1.9, roof - tr - 0.6, 2.0)).union(cyl(0, 0, 2.7, roof - tr - 0.6, 4.0)), "gel"),
           "lead": (tube([(6.0, 0, LEAD_Z), (9.5, 0, LEAD_Z), (13, 0, LEAD_Z), (21, 0, 4.1)], P["lead_d"], 1.5), "lead_eeg")}
for name, (s, g) in SECTION.items():
    cq.exporters.export(s if name == "lead" else s.intersect(half), str(SCENE / f"sec.{name}.stl"), tolerance=0.01, angularTolerance=0.08)
    manifest["parts"][f"sec.{name}"] = g
export_zip(full, "vocoder_assembly")
(SCENE / "manifest.json").write_text(json.dumps(manifest))
PRINT = {"enclosure_base": ENC["base"][0], "enclosure_tray": ENC["tray"][0], "enclosure_lid": ENC["lid"][0].rotate((0, 0, 0), (1, 0, 0), 180), "power_slider": ENC["slider"][0].rotate((0, 0, 0), (1, 0, 0), 90),
         "cable_grommet_lower": ENC["grommet"][0], "cable_grommet_upper": ENC["grommet_top"][0].rotate((0, 0, 0), (1, 0, 0), 180), "lead_clip": clip_part, "electrode_base": HOLDER["holder_base"], "electrode_clamp": HOLDER["holder_clamp"],
         "electrode_carrier": HOLDER["carrier"], "electrode_cap": HOLDER["holder_cap"].rotate((0, 0, 0), (1, 0, 0), 180),
         "ear_clip": jaw.rotate((0, 0, 0), (1, 0, 0), 90), "saddle_pad": pad_on(enc_seat, elx - 6, ely - 6, 6)}
for name, s in PRINT.items():
    b = s.val().BoundingBox()
    s = s.translate((-(b.xmin + b.xmax) / 2, -(b.ymin + b.ymax) / 2, -b.zmin))
    cq.exporters.export(s, str(ROOT / f"step/{name}.step"))
    cq.exporters.export(s, str(ROOT / f"stl/{name}.stl"), tolerance=0.02, angularTolerance=0.2)
cq.exporters.export(cap, str(ROOT / "step/cap_textile.step"))

# ---------------------------------------------------------------- checks
print("checks", flush=True)
report, bad = {}, []
def overlap(a, b):
    a, b = a.val() if isinstance(a, cq.Workplane) else a, b.val() if isinstance(b, cq.Workplane) else b
    p, q = a.BoundingBox(), b.BoundingBox()
    if p.xmin > q.xmax or q.xmin > p.xmax or p.ymin > q.ymax or q.ymin > p.ymax or p.zmin > q.zmax or q.zmin > p.zmax:
        return 0.0
    v = abs(a.intersect(b).Volume())
    return v if v < 0.01 or a.distance(b) < 1e-3 else 0.0  # OCC can return one of the parts as the overlap of two thin wires that do not touch


ALLOWED = {frozenset(k) for k in (  # parts that touch or engage on purpose
    ("pcb", "plug_J1"), ("pcb", "plug_J2"), ("plug_J1", "cell_lead_pos"), ("plug_J1", "cell_lead_neg"), ("cell", "cell_lead_pos"), ("cell", "cell_lead_neg"))}
pairs = {}
for a, b in combinations(ENC, 2):
    vol = overlap(ENC[a][0], ENC[b][0])
    if vol > 0.01:
        pairs[f"{a} / {b}"] = round(vol, 3)
        if frozenset((a, b)) not in ALLOWED and not ("screw" in a + b and {"base"} & {a, b}):
            bad.append(f"overlap {a} / {b}: {vol:.2f} mm3")
report["enclosure_overlaps_mm3"] = pairs
bb = board.val().BoundingBox()
dist = lambda a, b: round(ENC[a][0].val().distance(ENC[b][0].val()), 2)
report["enclosure"] = {
    "outside_mm": [round(v, 2) for v in (elx, ely, Z_TOP - Z_BASE)], "inside_mm": [round(v, 2) for v in (X1 - X0, Y1 - Y0, Z_IN - Z_FLOOR)],
    "board_size_kicad_mm": PCB["size"], "tallest_part_above_underside_mm": round(bb.zmax, 2), "deepest_pin_below_underside_mm": round(-bb.zmin, 2),
    "gap_board_to_tray_mm": dist("pcb", "tray"), "gap_board_to_lid_mm": dist("pcb", "lid"), "gap_pins_to_floor_mm": round(-bb.zmax * 0 + bb.zmin - Z_FLOOR, 2),
    "gap_cell_to_lid_mm": dist("cell", "lid"), "gap_cell_to_board_mm": dist("cell", "pcb"), "gap_slider_to_board_mm": dist("slider", "pcb"), "gap_slider_to_switch_mm": dist("slider", "switch_S1"),
    "lever_engagement_mm": round(2.5 - (PCB["parts"]["S1"]["pos"][1] - 3.8), 2)}
for k in ("gap_board_to_tray_mm", "gap_cell_to_lid_mm", "gap_pins_to_floor_mm", "gap_slider_to_board_mm"):
    if report["enclosure"][k] < 0.5:
        bad.append(f"{k} {report['enclosure'][k]}")
# slider in the other end position
other = ENC["slider"][0].translate((-2, 0, 0))
for k in ("base", "pcb", "tray"):
    if overlap(other, ENC[k][0]) > 0.01:
        bad.append(f"slider in second position hits {k}")

# assembly paths: a part must also be able to get to its place
def clear(shape, others, what, limit=0.05):
    for k in others:
        v = overlap(shape, ENC[k][0])
        if v > limit:
            bad.append(f"{what} hits {k}: {v:.2f} mm3")


for dz in (0.3, 1, 2, 4, 7, 10):
    clear(ENC["slider"][0].translate((0, 0, dz)), ("base", "pcb", "switch_S1"), f"slider, {dz} mm above its place,")
    clear(ENC["tray"][0].translate((0, 0, dz)), ("base", "pcb", "slider", "switch_S1", "grommet", "grommet_top", "cable_tie", "plug_J2"), f"tray, {dz} mm above its place,")
housing = box(X0 - W - 6, X0 + 6, j2[1] - 6.9, j2[1] + 6.9, 6.0, 10.15)  # the crimped GH housing goes in above its final place
clear(housing, ("base",), "GH housing in the notch")
lid_path = {}
for angle in (1, 2, 4, 6, 8, 10, 12, 15):  # the tabs go in first, then the lid turns down
    best = min(((sum(overlap(q.rotate((0, Y1, 9.2), (1, Y1, 9.2), -angle).translate((0, dy, dz)), ENC[k][0]) for q in (ENC["lid"][0], ENC["light_pipe"][0]) for k in ("base", "tray", "cell")), dy, dz)
                for dy in (0, -0.3, -0.6, -0.9, -1.2) for dz in (0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1)), key=lambda q: q[0])
    lid_path[f"{angle} deg"] = {"overlap_mm3": round(best[0], 3), "shift_y": best[1], "shift_z": best[2]}
    if best[0] > 0.05:
        bad.append(f"lid cannot pass {angle} degrees: {best[0]:.2f} mm3")
report["lid_path"] = lid_path
if overlap(HOLDER["holder_clamp"].translate((0, 0, lug_z0 - CAP_OUT)), HOLDER["holder_base"]) > 0.01:
    bad.append("the clamp ring cannot pass the lugs")
for turn, dz, limit in ((-38, 0, 0.01), (-38, 1.2, 0.01), (-38, 2.4, 0.01), (-30, 0, 0.01), (-15, 0, 1.5), (0, 0, 0.01)):  # the cap goes down, turns past the ridge, and locks
    v = overlap(HOLDER["holder_cap"].rotate((0, 0, 0), (0, 0, 1), turn).translate((0, 0, dz)), HOLDER["holder_base"])
    if v > limit:
        bad.append(f"holder cap turned {turn} degrees, {dz} mm up: {v:.2f} mm3")
if overlap(HOLDER["holder_cap"].translate((0, 0, 0.5)), HOLDER["holder_base"]) < 0.1:
    bad.append("the lugs do not hold the cap")
for k, q in PRINT.items():
    if len(q.solids().vals()) != 1:
        bad.append(f"{k} has loose pieces")
for dz in (-tr, tr):
    m = HOLDER["carrier"].translate((0, 0, dz))
    for k in ("holder_base", "holder_cap"):
        if overlap(m, HOLDER[k]) > 0.01:
            bad.append(f"carrier at {dz} mm hits {k}")
for a, b in combinations(("holder_base", "holder_clamp", "carrier", "holder_cap", "cup"), 2):
    v = overlap(HOLDER[a], HOLDER[b])
    if v > (1.0 if {a, b} == {"holder_base", "holder_clamp"} else 0.01):  # the snap bead
        bad.append(f"holder parts overlap {a} / {b}: {v:.2f} mm3")
names = [k for k, e in EEG.items() if e["group"] in ("eeg", "bias")]
axis = lambda k: (np.array(EEG[k]["pos"]), unit(EEG[k]["normal"]))
report["electrode_spacing_mm"] = {f"{a}-{b}": round(float(np.linalg.norm(axis(a)[0] - axis(b)[0])), 1) for a, b in combinations(names, 2) if np.linalg.norm(axis(a)[0] - axis(b)[0]) < 45}
if min(report["electrode_spacing_mm"].values()) < P["flange_d"] + 2:
    bad.append("holders touch")
def skin_depth(pts):
    """How far points lie inside the outer skin. The head mesh is open at the neck, so a volume test is not reliable."""
    q, n = scalp(np.asarray(pts) - C)
    return -np.einsum("ij,ij->i", np.asarray(pts) - q, n)


depth = {}
for k in names:  # the holder must stay outside the skin, only the cup may touch it
    m = trimesh.util.concatenate([trimesh.load(SCENE / f"wear.{k}.{q}.stl") for q in ("holder_base", "carrier", "holder_clamp", "holder_cap")])
    depth[k] = round(float(skin_depth(m.vertices).max()), 2)
    if depth[k] > 0.3:
        bad.append(f"{k} holder is {depth[k]} mm inside the skin")
report["holder_depth_into_skin_mm"] = depth
cross = {}
for w, pts in WIRES.items():
    d = np.r_[[np.linspace(a, b, 8) for a, b in zip(pts[:-1], pts[1:])]].reshape(-1, 3)
    for k in names:
        if k == w:
            continue
        p, n = axis(k)
        rel = d - p
        hgt = rel @ n
        rad = np.linalg.norm(rel - hgt[:, None] * n, axis=1)[abs(hgt) < 20]
        gap = (rad.min() if len(rad) else 99) - (fd + P["lead_d"]) / 2
        if gap < 6:
            cross[f"{w} lead past {k}"] = round(float(gap), 1)
        if gap < 0.5:
            bad.append(f"{w} lead hits the {k} holder ({gap:.1f} mm)")
    ins = float(skin_depth(d[24:-24]).max())
    if ins > -1.5:
        bad.append(f"{w} lead goes {ins:.1f} mm towards the skin")
report["lead_gaps_mm"] = cross
aux_gap = {}
dense = {w: np.r_[[np.linspace(a, b, 8) for a, b in zip(pts[:-1], pts[1:])]].reshape(-1, 3) for w, pts in AUX.items()}
worn_mesh = {"skin": head, **{k: trimesh.load(SCENE / f"wear.{k}.stl") for k in WEAR if k not in {f"{w}.lead" for w in AUX}}}
for w, d in dense.items():  # EOG and EMG leads against the skin, all worn parts, the enclosure and each other
    gaps = {k: np.linalg.norm(d[:, None] - q[None], axis=2).min() - P["hookup_d"] for k, q in dense.items() if k != w}
    for k, m in worn_mesh.items():
        near = d[((d > m.bounds[0] - 3) & (d < m.bounds[1] + 3)).all(1)]
        if len(near) and k != f"{w}.cup":
            gaps[k] = trimesh.proximity.closest_point(m, near)[1].min() - P["hookup_d"] / 2  # below 0 if the lead goes through the surface
    q = (d - enc_origin) @ np.c_[ex, ey, out]  # in the frame of the enclosure; the lead ends at the lower wall
    if ((q > [X0 - W, Y0 - W, Z_BASE]) & (q < [X1 + W - 0.01, Y1 + W, Z_TOP])).all(1).any():
        bad.append(f"{w} lead goes into the enclosure")
    k = min(gaps, key=gaps.get)
    aux_gap[w] = {"skin": round(float(gaps["skin"]), 2), f"nearest: {k}": round(float(gaps[k]), 2)}
    if gaps[k] < 0.05:
        bad.append(f"{w} lead hits {k} ({gaps[k]:.2f} mm)")
report["aux_lead_gaps_mm"] = aux_gap
worn = {}
big = {"enclosure": cq.Compound.makeCompound([ENC[k][0].val().located(enc_plane.location) for k in ("base", "lid")]), "saddle_pad": WEAR["saddle_pad"][0],
       "clip_left": WEAR["clip_left"][0], "clip_right": WEAR["clip_right"][0], "cap": WEAR["cap"][0]}
for a, b in combinations(big, 2):
    vol = overlap(big[a], big[b])
    worn[f"{a} / {b}"] = round(vol, 2)
    if vol > (30 if "pad" in a + b else 0.5):
        bad.append(f"overlap {a} / {b}: {vol:.1f} mm3")
for s in ("left", "right"):
    for k in SIDES[s]:
        for q in ("socket", "plug"):
            vol = overlap(WEAR[f"{k}.{q}"][0], big["enclosure"]) + overlap(WEAR[f"{k}.{q}"][0], big["cap"])
            if vol > 0.5:
                bad.append(f"{k} {q} overlaps enclosure or cap: {vol:.1f} mm3")
report["worn_overlaps_mm3"] = worn
area = cap.val().Volume() / P["cap_t"]
solid = lambda k: PRINT[k].val().Volume()
g = {"printed enclosure (PETG, solid)": 1.27e-3 * sum(solid(k) for k in ("enclosure_base", "enclosure_tray", "enclosure_lid", "power_slider", "cable_grommet_lower", "cable_grommet_upper")),
     "nine electrode holders (PETG, solid)": 9 * 1.27e-3 * sum(solid(k) for k in ("electrode_base", "electrode_clamp", "electrode_carrier", "electrode_cap")),
     "two lead clips and ear clip (PETG, solid)": 1.27e-3 * (2 * solid("lead_clip") + solid("ear_clip")), "cell (listed)": 10.5,
     "bare board (FR-4, 1.85 g/cm3)": 1.85e-3 * 62 * 47 * 1.6}
report["mass_g"] = {k: round(v, 1) for k, v in g.items()}
report["cap_area_cm2"] = round(area / 100, 0)
report["faults"] = bad
(ROOT / "reference/fit_report.json").write_text(json.dumps(report, indent=1) + "\n")
print(json.dumps(report, indent=1))
sys.exit(1 if bad else 0)
