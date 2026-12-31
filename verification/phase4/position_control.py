"""Does the word order repeat inside one person? Guess = most frequent training word at the same position of the other sessions or runs. No EEG.
PHASE4_UNLOCK=sealed uv run python verification/phase4/position_control.py . Research prototype. Not a medical device."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).resolve().parents[2])]
import numpy as np
import pandas as pd
from reference_null import DEVP, MAIN, folds, kappa
from src.phase4.data import load

rows = []
for c, s in MAIN + DEVP:
    meta = load(c, s)[1]
    if c == "coretto":
        continue
    y, k, fold = meta.label.to_numpy(), int(meta.label.max()) + 1, folds(meta, c)
    for unit, key in (("session", meta.session), ("run", meta.session.astype(str) + "-" + meta.block.astype(str))):
        if key.nunique() < 2:
            continue
        pos = meta.groupby(key.to_numpy()).cumcount().to_numpy()
        g = np.zeros(len(y), int)
        for i in range(len(y)):
            v = np.bincount(y[(fold != fold[i]) & (pos == pos[i])], minlength=k)
            g[i] = np.random.default_rng(i).choice(np.flatnonzero(v == v.max()))
        parts = [y[key.to_numpy() == u] for u in key.unique()]
        same = max(np.mean(a[: min(len(a), len(b))] == b[: min(len(a), len(b))]) for i, a in enumerate(parts) for b in parts[:i])
        rows.append(dict(condition=c, subject=s, closed=(c, s) in MAIN, unit=unit, kappa=100 * kappa(y, g, fold, k), most_equal_pair=100 * same))
t = pd.DataFrame(rows)
t.to_csv(Path(__file__).parent / "position_control.csv", index=False, float_format="%.2f")
print(t.groupby(["closed", "condition", "unit"])[["kappa", "most_equal_pair"]].agg(["mean", "max"]).round(1).to_string())
