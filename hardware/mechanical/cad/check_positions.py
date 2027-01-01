"""Compare the electrode positions with the MNE template montages. Run: uv run python hardware/mechanical/cad/check_positions.py

A similarity fit (shift, turn, one scale) removes the difference in head size. The rest shows the difference in head shape
and in the placement rule. The level of the inion was chosen with this template, so it is not an independent check of that level.
"""
import json
from pathlib import Path

import mne
import numpy as np

J = json.loads((Path(__file__).resolve().parent.parent / "reference/electrodes.json").read_text())
ours = {k: np.array(v["pos"]) for k, v in J["electrodes"].items() if v["group"] in ("eeg", "bias")}
for montage in ("standard_1005", "biosemi64"):
    template = {k: v * 1000 for k, v in mne.channels.make_standard_montage(montage).get_positions()["ch_pos"].items()}
    names = [n for n in ours if n in template]
    A, B = np.array([template[n] for n in names]), np.array([ours[n] for n in names])
    a, b = A.mean(0), B.mean(0)
    U, S, Vt = np.linalg.svd((A - a).T @ (B - b))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R, scale = Vt.T @ D @ U.T, np.trace(np.diag(S) @ D) / ((A - a) ** 2).sum()
    d = np.linalg.norm(scale * (A - a) @ R.T + b - B, axis=1)
    print(montage, f"scale {scale:.3f}, RMS {np.sqrt((d**2).mean()):.1f} mm,", ", ".join(f"{n} {x:.1f}" for n, x in zip(names, d)))
    if montage == "standard_1005":
        assert d.max() < 6, "a position is more than 6 mm from the template"
assert all(ours[n][0] < -50 for n in ("F7", "FC5", "T7", "CP5")) and all(ours[n][0] > 50 for n in ("FC6", "CP6")), "left and right are swapped"
