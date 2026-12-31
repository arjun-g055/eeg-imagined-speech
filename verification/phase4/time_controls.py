"""Finding 4b: the time-only and neighbour controls of src/phase4/neuro.py (unchanged functions) for all audited people. No EEG is read.
PHASE4_UNLOCK=sealed uv run python verification/phase4/time_controls.py . Research prototype. Not a medical device."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(ROOT)]
import numpy as np
import pandas as pd
from reference_null import DEVP, MAIN, folds, kappa
from src.phase4 import neuro
from src.phase4.data import load
from src.phase4.harness import Task

neuro.rows = lambda t: (t.X[:, 0, 0].astype(int), t.X_test[:, 0, 0].astype(int))  # trial numbers replace the signal: nothing is cached in the project
KINDS = {"nearest3": {"kind": "knn", "width": 3}, "nearest20": {"kind": "knn", "width": 20}, "smooth": {"kind": "smooth"}, "neighbours": {"kind": "neighbours"}}
rows = []
for c, s in MAIN + DEVP:
    meta = load(c, s)[1]
    y, k, fold = meta.label.to_numpy(), int(meta.label.max()) + 1, folds(meta, c)
    time = np.c_[meta.order, meta.session, meta.block].astype(float)
    neuro.cached = lambda *_: time
    X = np.arange(len(y))[:, None, None].astype(float)
    r = dict(condition=c, subject=s, closed=(c, s) in MAIN)
    for name, p in KINDS.items():
        g = np.zeros(len(y), int)
        for f in np.unique(fold):
            tr, te = fold != f, fold == f
            g[te] = neuro.time_only(Task(c, s, int(f), 0, X[tr], y[tr], meta[tr].reset_index(drop=True), X[te], {}, k, p)).argmax(1)
        r[name] = 100 * kappa(y, g, fold, k)
    rows.append(r)
t = pd.DataFrame(rows)
t.to_csv(Path(__file__).parent / "time_controls.csv", index=False, float_format="%.3f")
print(t.groupby(["closed", "condition"])[list(KINDS)].mean().round(2).to_string())
print(t.groupby("closed")[list(KINDS)].mean().round(2).to_string())
