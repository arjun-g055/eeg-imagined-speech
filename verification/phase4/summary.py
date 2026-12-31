"""Finding 4: summary of verification/phase4/scores. uv run python verification/phase4/summary.py . Research prototype. Not a medical device."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
KEEP = ["condition", "subject", "part", "kappa"]
raw = [json.loads(p.read_text()) for p in sorted((HERE / "scores").glob("*.json")) if not p.stem.endswith("_200")]
t = pd.DataFrame([{k: r[k] for k in KEEP} | {"null_mean": np.mean(r["shuffled"]) if r["shuffled"] else np.nan, "rotated_mean": np.mean(r["rotated"]) if r["rotated"] else np.nan} for r in raw])
t[["kappa", "null_mean", "rotated_mean"]] *= 100
t["closed"] = np.where(t.condition == "areeg", True, np.where(t.condition == "araya_covert", t.subject > 3, t.subject % 2 == 0))
t.to_csv(HERE / "reference_scores.csv", index=False, float_format="%.3f")
rng = np.random.default_rng(1)


def show(name, v):
    v = np.asarray(v, float)
    b = rng.choice(v, (50000, len(v))).mean(1)
    print(f"{name:58s} n {len(v):2d}  {v.mean():+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]  above 0: {(v > 0).sum():2d}  p1 {wilcoxon(v, alternative='greater').pvalue:.4f}")


e = t[(t.part == "eeg") & t.closed].set_index(["condition", "subject"]).sort_index()
log = pd.read_csv(ROOT / "results/phase4/experiments.csv", keep_default_na=False, na_values=[""])
ref = log[(log.name == "reference") & (log.family == "final")].set_index(["condition", "subject"]).kappa * 100
print("largest gap to the logged score:", (e.kappa - ref.reindex(e.index)).abs().max())
show("pooled, all 37", e.kappa)
for key in ("shuffled", "rotated"):
    N = np.array([r[key] for r in raw if r["part"] == "eeg" and r["shuffled"]]) * 100
    n = N.mean(0)
    many = np.mean([rng.choice(row, 200000) for row in N], 0)
    print(f"  {key}: people {len(N)} runs {N.shape[1]}  mean {n.mean():+.3f} (SE {n.std(ddof=1) / len(n) ** 0.5:.3f})  SD of the pooled mean {n.std(ddof=1):.2f}  largest {n.max():+.2f}  "
          f"p by runs {(1 + (n >= e.kappa.mean()).sum()) / (1 + len(n)):.4f}  p by resampled runs {(1 + (many >= e.kappa.mean()).sum()) / 200001:.5f}")
    names = [r["condition"] for r in raw if r["part"] == "eeg" and r["shuffled"]]
    print("   by set", pd.Series(N.mean(1)).groupby(names).mean().round(2).to_dict())
show("minus own shuffled mean", e.kappa - e.null_mean)
show("minus own rotated mean", e.kappa - e.rotated_mean)
print("\nby set"); [show(c, g.kappa) for c, g in e.groupby("condition")]
print("\nleave one set out"); [show("without " + c, e.kappa.drop(c)) for c in e.index.unique(0)]
show("without ds_inner and areeg", e.kappa.drop(["ds_inner", "areeg"]))
show("people whose Riemann score was known (ds_inner, bcic)", e.kappa.loc[["ds_inner", "bcic"]])
show("people with a first Riemann score (coretto, araya, areeg)", e.kappa.drop(["ds_inner", "bcic"]))
show("never decoded before (araya 4-9, areeg)", e.kappa.loc[["araya_covert", "areeg"]])
s = e.kappa.groupby("condition").mean()
print("mean of 5 set means", s.mean().round(2), "SE over sets", (s.std() / 5**0.5).round(2))
print("\nother methods, same people")
for m in ("riemann16", "multiscale_net"):
    q = (log[(log.name == m) & (log.family == "final")].groupby(["condition", "subject"]).kappa.mean() * 100).drop(["agu_trad", "agu_game"])
    show(m, q); show("  reference minus " + m, e.kappa.reindex(q.index) - q)
print("\ncontrols, held-back and sealed people")
for closed, n in ((True, "closed"), (False, "development")):
    w = t[t.closed == closed].set_index(["condition", "subject", "part"]).kappa.unstack()
    if not closed:
        show("development EEG, all", w.eeg); [show("  " + c, g.dropna()) for c, g in w.eeg.groupby("condition")]
    for part in ("pre", "eog", "emg"):
        v = w.dropna(subset=[part])
        show(f"{n} {part}", v[part]); show(f"{n} EEG, same people", v.eeg); show(f"{n} EEG minus {part}", v.eeg - v[part])
        for c, g in v.groupby("condition"):
            show(f"    {c} {part}", g[part])
        print("    correlation over people with EEG", round(v.eeg.corr(v[part]), 2))
z = pd.read_csv(HERE / "time_controls.csv").query("closed").set_index(["condition", "subject"])
print("\ntime controls")
for k in ("nearest3", "nearest20", "smooth", "neighbours"):
    show(k, z[k]); show("  EEG minus " + k, e.kappa - z[k].reindex(e.index)); print("    correlation with EEG", round(e.kappa.corr(z[k]), 2))
