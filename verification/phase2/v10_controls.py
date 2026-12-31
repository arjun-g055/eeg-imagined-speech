"""Do today's code and the saved control and shuffle files agree? (The code changed after some of these runs.)"""
import sys, pathlib; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import pandas as pd
from src.decoding import personalize as P
from src.preprocessing.unified import load
D = ROOT / "results/phase2/decoding/parts"; worst = 0; P.SHUFFLES = 3
for c in P.CONTROLS:
    f = pd.read_csv(D / f"controls__{c}.csv").set_index(["control", "arm", "subject"]).score
    for k in P.CONTROLS[c]:
        for s in (1, 6, 10):
            for r in P.control_subject(c, (k, s)): worst = max(worst, abs(r[4] - f[r[1], r[2], s]))
    h = pd.read_csv(D / f"shuffled__{c}.csv").set_index(["arm", "subject", "shuffle"]).score
    for i, r in P.shuffled_subject(c, 2)[1].items(): worst = max(worst, abs(P.held_and_inner(r, [[x["chosen"]["stability"]] for x in r])[0] - h["stability", 2, i]))
    for w in ("main", "control"):
        if (c, w) != ("bcic", "control"): X, m, i = load(c, 1, w); print(c, w, X.shape, "frontal", i["frontal"], "temporal", i["temporal"]) if w == "main" else print(c, w, X.shape)
print("largest difference from saved controls and shuffles:", worst)
