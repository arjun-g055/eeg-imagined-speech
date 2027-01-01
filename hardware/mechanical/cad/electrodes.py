# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy==2.2.6", "scipy==1.15.3", "trimesh==4.6.12", "shapely==2.1.1", "networkx==3.4.2", "rtree==1.4.0"]
# ///
"""Electrode positions on the reference head, from the 10-10 arc measurements. Writes ../reference/electrodes.json.

Axes in mm: x = person's right, y = front, z = up. Run: uv run electrodes.py <head.stl>
"""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
head = trimesh.load(sys.argv[1])
head.merge_vertices()
FAR = 400.0


def hit(origin, direction):
    """First point of the head seen from outside, looking along `direction`."""
    d = np.array(direction, float) / np.linalg.norm(direction)
    o = np.array(origin, float) - d * FAR
    p, _, _ = head.ray.intersects_location([o], [d])
    return p[np.argmin((p - o) @ d)]


def arc(a, via, b):
    """Curve on the scalp from a to b through `via`, cut by the plane of the three points, resampled at 0.1 mm."""
    a, via, b = map(np.asarray, (a, via, b))
    n = np.cross(via - a, b - a)
    n /= np.linalg.norm(n)
    mid = (a + b) / 2
    up = via - mid
    up -= up @ n * n
    axis = (b - a) / np.linalg.norm(b - a)
    up -= up @ axis * axis
    up /= np.linalg.norm(up)
    # Rays towards the middle of the chord: only the outer skin is found, never the mouth or the ear canal.
    pts = np.array([hit(mid, -(np.cos(t) * -axis + np.sin(t) * up)) for t in np.linspace(0, np.pi, 721)])
    pts[0], pts[-1] = a, b
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    g = np.linspace(0, s[-1], int(s[-1] * 10) + 1)
    return np.c_[[np.interp(g, s, pts[:, k]) for k in range(3)]].T, s[-1]


def at(curve, f):
    return curve[0][int(round(f * (len(curve[0]) - 1)))]


# Landmarks. Nasion: deepest midline point between the brow and the nose. Preauricular points: in front of the tragus.
z = np.arange(-4, 30, 0.25)
profile = np.array([hit((0, 0, v), (0, -1, 0)) for v in z])
NZ = profile[np.argmin(profile[:, 1])]
LPA, RPA = (hit((0, 11, -16), (s, 0, 0)) for s in (1, -1))
IZ = hit((0, 0, -14), (0, 1, 0))  # the mesh has no bump; level chosen to agree with the standard_1005 template, see check_positions.py

# Midline and coronal arcs must both be 50 % at Cz, so repeat until it stops moving.
cz = hit((0, 0, 0), (0, 0, -1))
for _ in range(20):
    sagittal = arc(NZ, cz, IZ)
    cz = at(sagittal, 0.5)
    coronal = arc(LPA, cz, RPA)
    cz = (cz + at(coronal, 0.5)) / 2
    cz = hit(cz * 0, -cz)
pos = {"Cz": at(sagittal, 0.5), "Fz": at(sagittal, 0.3), "Fpz": at(sagittal, 0.1), "FCz": at(sagittal, 0.4), "CPz": at(sagittal, 0.6),
       "Pz": at(sagittal, 0.7), "Oz": at(sagittal, 0.9), "T7": at(coronal, 0.1), "T8": at(coronal, 0.9)}
left, right = arc(pos["Fpz"], pos["T7"], pos["Oz"]), arc(pos["Fpz"], pos["T8"], pos["Oz"])
pos["F7"] = at(left, 0.3)
for side, ring, odd in (("left", left, "7"), ("right", right, "8")):
    pos["FT" + odd], pos["TP" + odd] = at(ring, 0.4), at(ring, 0.6)
fc, cp = arc(pos["FT7"], pos["FCz"], pos["FT8"]), arc(pos["TP7"], pos["CPz"], pos["TP8"])
pos["FC5"], pos["FC6"], pos["CP5"], pos["CP6"] = at(fc, 1 / 8), at(fc, 7 / 8), at(cp, 1 / 8), at(cp, 7 / 8)


def normal(p, r=9.0):
    """Mean outward normal of the skin within r of p."""
    i = np.linalg.norm(head.triangles_center - p, axis=1) < r
    n = (head.face_normals[i] * head.area_faces[i, None]).sum(0)
    assert n @ (p - [0, 0, p[2] * 0.5]) > 0, "normal points into the head"
    return n / np.linalg.norm(n)


groups = {"eeg": ["F7", "FC5", "T7", "CP5", "Fz", "Cz", "FC6", "CP6"], "bias": ["Fpz"]}
out = {k: dict(pos=pos[k], normal=normal(pos[k]), group=g) for g, names in groups.items() for k in names}
# The left eye and the left half of the mouth are at negative x.
face = {"HEOG_L": ((-60, 3), "eog"), "HEOG_R": ((60, 3), "eog"), "VEOG_U": ((-33, 19), "eog"), "VEOG_D": ((-33, -19), "eog"),
        "EMG1_A": ((-26, -49), "emg"), "EMG1_B": ((-26, -82), "emg")}
for k, ((x, zz), g) in face.items():
    p = hit((x, 0, zz), (0, -1, 0))
    out[k] = dict(pos=p, normal=normal(p, 5), group=g)
for k, y in (("EMG2_A", 78), ("EMG2_B", 56)):  # below the chin, on the flat part in front of the fold of the neck
    p = hit((-9, y, -60), (0, 0, 1))
    out[k] = dict(pos=p, normal=normal(p, 5), group="emg")
out["A2"] = dict(pos=np.array([81.1, 0.0, -38.0]), normal=np.array([1.0, 0.0, 0.0]), group="reference")  # middle of the right ear lobe
result = {
    "axes": "mm; x right, y front, z up",
    "landmarks": {"Nz": NZ, "Iz": IZ, "LPA": LPA, "RPA": RPA},
    "arcs_mm": {"nasion-inion": sagittal[1], "LPA-Cz-RPA": coronal[1], "circumference": left[1] + right[1]},
    "electrodes": out,
    "helpers": {k: v for k, v in pos.items() if k not in out},
}
round_ = lambda o: {k: round_(v) for k, v in o.items()} if isinstance(o, dict) else (
    [round(float(x), 3) for x in o] if isinstance(o, np.ndarray) else round(float(o), 2) if isinstance(o, (float, np.floating)) else o)
(HERE.parent / "reference/electrodes.json").write_text(json.dumps(round_(result), indent=1) + "\n")
print(json.dumps(round_({**result["landmarks"], **result["arcs_mm"], **{k: v["pos"] for k, v in out.items()}}), indent=None).replace("], ", "],\n"))
