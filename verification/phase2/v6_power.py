"""Power of the one-sided signed-rank test of stability > 50 %, for the real spread of scores; controls against the main arm; shifts."""
import pathlib, numpy as np, pandas as pd
from scipy.stats import wilcoxon
D = pathlib.Path(__file__).resolve().parents[2] / "results/phase2/decoding"; rng = np.random.default_rng(0)
per = pd.read_csv(D / "per_subject.csv")
for c, n in (("ds_inner", 10), ("bcic", 15), ("agu_trad", 15), ("agu_game", 15)):
    s = per[(per.condition == c) & (per.arm == "stability")].score; f = D / f"parts/shuffled__{c}.csv"
    if f.exists():
        z = pd.read_csv(f); z = z[z.arm == "stability"].score.to_numpy(); src = f"shuffled scores, sd {z.std():.3f}"; z = z - z.mean()
    else: z = (s - s.mean()).to_numpy(); src = f"real residuals, sd {z.std():.3f}"
    line = []
    for alpha in (.05, .05 / 14):
        for between in (0, .05):
            pw = {}
            for m in np.arange(.02, .16, .01):
                d = m + rng.choice(z, (1000, n)) + rng.normal(0, between, (1000, n)); pw[m] = (wilcoxon(np.round(d, 6), axis=1, alternative="greater").pvalue < alpha).mean()
            ok = [m for m, v in pw.items() if v >= .8]; line.append(f"alpha {alpha:.4f}, person sd {between}: {50 + 100 * ok[0]:.0f} %" if ok else "over 65 %")
    print(c, "n", n, "|", src, "| 80 % power from:", "; ".join(line))
k = pd.read_csv(D / "controls_per_subject.csv"); k = pd.concat([k[k.condition != "bcic"], pd.read_csv(D / "parts/controls__bcic.csv")])
k = k[k.arm == "stability"].merge(per[per.arm == "stability"], on=["condition", "subject"], suffixes=("_c", ""))
for (c, w), g in k.groupby(["condition", "control"]):
    d = np.round(g.score - g.score_c, 9); b = rng.choice(d, (10000, len(d))).mean(1)
    print(f"{c:9s} {w:9s} control {g.score_c.mean():.3f} main {g.score.mean():.3f} main-control {d.mean():+.3f} [{np.quantile(b, .025):+.3f}, {np.quantile(b, .975):+.3f}] distinct control scores {g.score_c.nunique()}")
for c in ("agu_trad", "agu_game"):
    h = pd.read_csv(D / f"parts/shift__{c}.csv").groupby(["arm", "shift"]).score.mean().unstack()
    m = per[per.condition == c].groupby("arm").score.mean()
    for a in ("fixed", "conventional", "peak", "stability"): print(c, a, f"shift mean {h.loc[a].mean():.3f} max {h.loc[a].max():.3f} | real {m[a]:.3f} | shifts >= real {(h.loc[a] >= m[a] - 1e-9).sum()}/20")
