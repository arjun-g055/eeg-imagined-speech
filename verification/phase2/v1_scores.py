"""Recompute per-person scores, optimism, the 14 p-values, Holm and CIs from the prediction and decision files, with own code."""
import itertools, pathlib, numpy as np, pandas as pd
R = pathlib.Path(__file__).resolve().parents[2] / "results/phase2"
COND = ("ds_inner", "bcic", "agu_trad", "agu_game")

def exact_p(d):
    """One-sided signed-rank p by full enumeration of signs (zeros dropped, mid ranks)."""
    d = np.round(d, 9); d = d[d != 0]; n = len(d); r = pd.Series(abs(d)).rank().to_numpy()
    signs = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
    return ((signs @ r) >= r[d > 0].sum() - 1e-9).mean()

per = pd.read_csv(R / "decoding/per_subject.csv").set_index(["condition", "arm", "subject"])
mine, worst = {}, 0
for c in COND:
    truth = pd.concat(pd.read_csv(p) for p in sorted((R.parents[1] / "data/derived/unified").glob(f"{c}_*.csv"))) if c != "ds_inner" else None
    for arm in ("fixed", "peak", "stability", "conventional", "cross_subject"):
        d = pd.read_csv(R / f"decoding/predictions/{c}__{arm}.csv")
        if truth is not None:
            lab = truth.set_index("trial_id")[["label", "word"]]
            assert (lab.label.reindex(d.trial_id).to_numpy() == d.y_true).all()
            assert all(w in p.split("|") for w, p in zip(lab.word.reindex(d.trial_id), d.pair))
        hi = d.groupby(["subject", "fold", "pair"]).y_true.transform("max"); lo = d.groupby(["subject", "fold", "pair"]).y_true.transform("min")
        assert ((d.p_1 > .5) == (d.y_pred == hi))[abs(d.p_1 - .5) > 1e-6].all() and (lo < hi).all()
        assert arm == "conventional" or not d.duplicated(["subject", "trial_id", "fold"]).any()
        d["ok"] = d.y_true == d.y_pred
        s = d.groupby(["subject", "fold", "pair", "y_true"]).ok.mean().groupby(level=[0, 1, 2]).mean().groupby(level=[0, 1]).mean().groupby(level=0).mean()
        mine[c, arm] = s; worst = max(worst, abs(s - per.score[c][arm]).max())
print("largest difference from per_subject.csv:", worst)
g = per.reset_index(); g["gap"] = g.inner_score - g.score
print(g.pivot_table(index="condition", columns="arm", values="gap").round(3)[["fixed", "peak", "stability"]])
for c in COND:  # optimism from the grid file and the saved choices
    grid = pd.read_csv(R / f"decoding/parts/grid__{c}.csv.gz").set_index(["subject", "fold", "pair", "band", "electrodes"])
    best = grid[grid.index.get_level_values("electrodes") != "fixed8"].groupby(level=[0, 1]).inner.max().groupby(level=0).mean()
    assert abs(best - per.inner_score[c]["peak"]).max() < 2e-4, c

ev = []
for c in ("bcic", "agu_trad"):
    d = pd.read_csv(R / f"evidence/decisions__{c}__default.csv.gz"); d["ok"] = d.y == d.decision
    acc = d.groupby(["arm", "subject", "fold", "y"]).ok.mean().groupby(level=[0, 1, 2]).mean().groupby(level=[0, 1]).mean()
    n = d[d.arm == "adaptive"].groupby("subject")["count"].mean(); T = 4 if c == "bcic" else 3
    m = pd.Series({s: np.interp(n[s], range(1, T + 1), [acc[f"count_{k}"][s] for k in range(1, T + 1)]) for s in n.index})
    ev.append((c, (acc["adaptive"] - m).to_numpy())); print(c, "adaptive", acc["adaptive"].mean(), "matched", m.mean(), "count", n.mean())
rows = []
for c in COND:
    s = mine[c, "stability"]
    for o in (None, "fixed", "peak"): rows.append((c, o or "0.5", (s - (.5 if o is None else mine[c, o])).to_numpy()))
rows += [(c, "matched", d) for c, d in ev]
p = np.array([exact_p(d) for *_, d in rows]); o = p.argsort(); h = np.empty(14); run = 0
for k, i in enumerate(o): run = max(run, min(1, (14 - k) * p[i])); h[i] = run
off = pd.read_csv(R / "confirmatory.csv"); rng = np.random.default_rng(99)
ci = [np.quantile(d[rng.integers(0, len(d), (20000, len(d)))].mean(1), [.025, .975]) for *_, d in rows]
print(pd.DataFrame(dict(c=[r[0] for r in rows], vs=[r[1] for r in rows], diff=[r[2].mean() for r in rows], lead=off.mean_difference,
      p_exact=p, p_lead=off.p, holm=h, holm_lead=off.p_holm, lo=[x[0] for x in ci], hi=[x[1] for x in ci])).round(4).to_string())
