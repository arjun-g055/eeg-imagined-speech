"""Rerun the default evidence of bcic and agu_trad with today's code; recompute discount, stopping and matched counts by hand."""
import sys, json, pathlib; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from src.evidence import run as E
R = ROOT / "results/phase2/evidence"
for c in ("bcic", "agu_trad"):
    d = pd.read_csv(R / f"decisions__{c}__default.csv.gz"); o = pd.read_csv(R / f"observations__{c}__default.csv.gz"); q = pd.DataFrame(json.loads((R / f"params__{c}__default.json").read_text())).set_index(["subject", "fold"])
    for s in (1, 7, 15):
        a = E.run_subject((c, s, "default", 0))[0].reset_index(drop=True); b = d[d.subject == s].reset_index(drop=True)
        assert (a[["fold", "sequence", "y", "arm", "count", "decision"]].to_numpy() == b[["fold", "sequence", "y", "arm", "count", "decision"]].to_numpy()).all()
    bad = 0; T = o["count"].max()
    for (s, f), g in o.groupby(["subject", "fold"]):
        k = q.loc[(s, f)]; L = np.log(np.stack([1 - g.p_raw, g.p_raw], -1).clip(1e-9)) * k.slope + np.array(k.bias); L -= np.logaddexp(L[:, :1], L[:, 1:]); L = L.reshape(-1, T, 2)
        z = np.log(k.prior) + k.discount * np.cumsum(L - np.log(k.prior), 1); p = np.exp(z - np.logaddexp(z[..., :1], z[..., 1:])); hit = p.max(-1) >= k.threshold
        n = np.where(hit.any(1), hit.argmax(1) + 1, T); w = p[np.arange(len(p)), n - 1].argmax(-1)
        e = d[(d.subject == s) & (d.fold == f) & (d.arm == "adaptive")]; bad += (n != e["count"].to_numpy()).sum() + (w != e.decision.to_numpy()).sum()
    print(c, "decisions that differ from own calculation:", bad, "| sequences", d[d.arm == "adaptive"].shape[0], "| mean count", d[d.arm == "adaptive"]["count"].mean().round(2),
          "| discount quartiles", q.discount.quantile([.25, .5, .75]).round(2).tolist(), "| slope at lower limit", (q.slope < .011).mean().round(2), "| words", q.words.astype(str).unique())
