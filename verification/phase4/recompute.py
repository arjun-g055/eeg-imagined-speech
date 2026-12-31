"""Check 1 and 3: recompute held_back.csv and sealed.csv with our own scorer from saved predictions and labels read from the raw files.
uv run python verification/phase4/recompute.py . Research prototype. Not a medical device."""

import json
import subprocess
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES, HERE = ROOT / "results/phase4", ROOT / "verification/phase4"
sys.path.insert(0, str(HERE))
from reference_null import folds


def acc(y, g, fold):
    return np.mean([np.mean([np.mean(g[(fold == f) & (y == w)] == w) for w in set(y[fold == f])]) for f in sorted(set(fold))])


def signed_rank(d):
    """One-sided exact signed-rank p, zero differences removed, mean ranks for ties (all sign patterns)."""
    d = np.round(d, 12)
    d = d[d != 0]
    r = pd.Series(np.abs(d)).rank().to_numpy()
    S = np.array(list(product((0, 1), repeat=len(d)))) @ r
    return np.mean(S >= r[d > 0].sum() - 1e-9)


def holm(p):
    p = np.asarray(p, float)
    out, top = np.empty(len(p)), 0
    for i, j in enumerate(np.argsort(p)):
        top = max(top, (len(p) - i) * p[j])
        out[j] = min(1, top)
    return out


def interval(v):
    m = np.random.default_rng(5).choice(v, (100_000, len(v))).mean(1)
    return np.percentile(m, [2.5, 97.5])


log = pd.read_csv(RES / "experiments.csv", keep_default_na=False, na_values=[""])
fin, worst, rows, fold_bad = log[log.family == "final"], [], [], 0
for stage in ("held_back", "sealed"):
    given = pd.read_csv(RES / f"{stage}.csv")
    for name, g in fin[fin.people == stage].groupby("name"):
        assert g.experiment.nunique() == 1
        z, r = np.load(RES / f"predictions/{g.experiment.iloc[0]}.npz"), []
        for row in g.itertuples():
            y, P, fold = (z[f"{row.condition}|{row.subject}|{row.seed}|{k}"] for k in ("y", "P", "fold"))
            k = P.shape[1]
            a = acc(y, P.argmax(1), fold)
            r.append((row.condition, row.subject, row.seed, a, 1 / k, (a - 1 / k) / (1 - 1 / k), abs(a - row.score)))
        r = pd.DataFrame(r, columns=["condition", "subject", "seed", "acc", "chance", "kappa", "gap"])
        worst.append(r.gap.max())
        s = r.groupby(["condition", "subject"])[["acc", "chance", "kappa"]].mean().reset_index()
        block = []
        for c, h in s.groupby("condition"):
            low, high = interval(h.acc)
            block.append([stage, name, c, len(h), h.acc.mean(), low, high, 100 * h.kappa.mean(), int((h.acc > h.chance + 1e-9).sum()), signed_rank((h.acc - h.chance).to_numpy())])
        block = pd.DataFrame(block, columns=["stage", "name", "condition", "people", "score", "low", "high", "kappa", "above", "p"])
        block["p_holm"] = holm(block.p)
        rows.append(block.merge(given[given.name == name], on="condition", suffixes=("", "_csv")))
t = pd.concat(rows)
t.to_csv(HERE / "recomputed.csv", index=False, float_format="%.5f")
print("largest gap of one score:", max(worst))
for c in ("score", "low", "high", "kappa", "p", "p_holm"):
    print(c, "largest gap", (t[c] - t[f"{c}_csv"]).abs().max())
print(t[["stage", "name", "condition", "score", "low", "high", "kappa", "above", "above_chance", "p", "p_csv", "p_holm", "p_holm_csv"]].round(4).to_string())

# pooled `reference`
w = fin[(fin.name == "reference") & ~fin.condition.isin(["agu_trad", "agu_game"])]
v = 100 * w.kappa.to_numpy()
print("pooled", len(v), v.mean(), interval(v), (v > 0).sum(), {c: round(100 * g.kappa.mean(), 2) for c, g in w.groupby("condition")})
print("mean of the five set means", 100 * w.groupby("condition").kappa.mean().mean())
r16 = 100 * fin[(fin.name == "riemann16") & ~fin.condition.isin(["agu_trad", "agu_game"])].kappa
print("same pool, riemann16", len(r16), r16.mean(), interval(r16.to_numpy()), (r16 > 0).sum())
net = 100 * fin[(fin.name == "multiscale_net") & ~fin.condition.isin(["agu_trad", "agu_game"])].groupby(["condition", "subject"]).kappa.mean()
print("held-back pool, network", len(net), net.mean(), (net > 0).sum())

# order of events
ctime = {}
for line in subprocess.run(["git", "log", "--all", "--format=%h %cI"], cwd=ROOT, capture_output=True, text=True).stdout.split("\n"):
    if line:
        ctime[line.split()[0]] = pd.Timestamp(line.split()[1]).tz_localize(None)
log["when"] = pd.to_datetime(log.time)
log["start"] = log.when
print("rows before their commit:", sum(ctime[c] > w for c, w in zip(log.commit, log.when)))
print("first row", log.when.min(), " time order kept in the file:", log.when.is_monotonic_increasing)
closed = log[log.people != "dev"]
print(closed.groupby(["people", "family"]).when.agg(["min", "max", "size"]))
dev = {"ds_inner": range(1, 11, 2), "bcic": range(1, 16, 2), "agu_trad": range(1, 16, 2), "agu_game": range(1, 16, 2), "coretto": range(1, 16, 2), "araya_covert": (1, 2, 3)}
d = log[log.people == "dev"]
print("dev rows with a closed person:", sum(s not in dev.get(c, ()) for c, s in zip(d.condition, d.subject)))
print("rows without a prediction file:", sum(not (RES / f"predictions/{e}.npz").exists() for e in log.experiment.unique()), "files without a row:",
      [p.stem for p in (RES / "predictions").glob("*.npz") if p.stem not in set(log.experiment)])
for h in subprocess.run(["git", "log", "--format=%h", "--", "results/phase4/experiments.csv"], cwd=ROOT, capture_output=True, text=True).stdout.split():
    old = subprocess.run(["git", "show", f"{h}:results/phase4/experiments.csv"], cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
    now = set((RES / "experiments.csv").read_text().splitlines())
    print(h, "lines", len(old), "missing or changed now", sum(o not in now for o in old))
