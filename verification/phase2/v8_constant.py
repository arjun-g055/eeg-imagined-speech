"""How often does calibration turn the accumulated decision into one constant word? What does the uncalibrated sum give?"""
import json, pathlib, numpy as np, pandas as pd
from scipy.stats import wilcoxon
R = pathlib.Path(__file__).resolve().parents[2] / "results/phase2/evidence"
for c in ("ds_inner", "bcic", "agu_trad", "agu_game"):
    d = pd.read_csv(R / f"decisions__{c}__default.csv.gz"); o = pd.read_csv(R / f"observations__{c}__default.csv.gz"); q = pd.DataFrame(json.loads((R / f"params__{c}__default.json").read_text()))
    k = d[d.arm == "adaptive"].groupby(["subject", "fold"]).decision.nunique() == 1
    raw = d[d.arm == "count_1"].groupby(["subject", "fold"]).decision.nunique() == 1
    o["z"] = np.log(o.p_raw / (1 - o.p_raw)); s = o.groupby(["subject", "fold", "sequence", "y"]).z.sum().reset_index(); s["ok"] = (s.z > 0) == (s.y == 1)
    a = s.groupby(["subject", "fold", "y"]).ok.mean().groupby(level=[0, 1]).mean().groupby(level=0).mean()
    cal = d[d.arm == "fixed_count"].assign(ok=lambda x: x.y == x.decision).groupby(["subject", "fold", "y"]).ok.mean().groupby(level=[0, 1]).mean().groupby(level=0).mean()
    print(f"{c:9s} folds {len(k)} constant word: adaptive {k.mean():.2f}, one observation {raw.mean():.2f} | platt {(q.calibration == 'platt').mean():.2f} slope<=.011 {(q.slope < .011).mean():.2f} | all observations: calibrated {cal.mean():.3f}, plain sum of raw log odds {a.mean():.3f} (p vs .5 {wilcoxon(np.round(a - .5, 9), alternative='greater').pvalue:.3f})")
