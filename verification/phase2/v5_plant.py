"""Rerun the saved scores with today's code; find a planted signal; positive check on real signals; like-for-like controls."""
import sys, pathlib; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from src.decoding import personalize as P
from src.decoding.core import outer_folds, band_covariances, grouped_folds
from src.preprocessing.unified import SUBJECTS, load
AMPS = (0, .3, .5, .7, 1.0)

def one(job):
    c, s = job; X, meta, info = load(c, s); meta = meta.reset_index(drop=True); fixed = P.positions(info, info["fixed8"]); folds = outer_folds(meta, c)
    rng = np.random.default_rng([7, s]); sites = rng.choice(X.shape[1], 4, replace=False); t = np.arange(X.shape[-1]) / 128; out = []
    F = np.fft.rfft(X[:, sites] - X[:, sites].mean(-1, keepdims=True)); f = np.fft.rfftfreq(X.shape[-1], 1 / 128); F[..., (f < 8) | (f >= 13)] = 0
    rms = np.fft.irfft(F, X.shape[-1]).std(-1).mean(0)  # typical alpha size of each site
    on = (meta.label == meta.label.min()).to_numpy()  # one word gets more 10 Hz activity, random phase in each trial
    for a in AMPS:
        Y = X.astype(float).copy()
        Y[np.ix_(on, sites)] += a * np.sqrt(2) * rms[None, :, None] * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6.283, (on.sum(), 1, 1)))
        r = P.analyse(P.log_power(band_covariances(Y, 128)).astype(float), meta, c, fixed, folds)
        ch = [x["chosen"]["stability"] for x in r]
        out.append((c, s, a, *[P.held_and_inner(r, [[x["chosen"][k]] for x in r])[0] for k in ("stability", "peak")],
                    np.mean([P.BAND_NAMES[b] in ("alpha", "broad") for _, b, _ in ch]), np.mean([meta.label.min() in r[0]["pairs"][p] for p, _, _ in ch])))
    extra = {}
    if c == "agu_trad":  # the control has 40 samples; give the main window the same 40
        k = np.flatnonzero(meta.rep == 0); m = meta.iloc[k].reset_index(drop=True); L = P.log_power(band_covariances(X[k], 128)).astype(float)
        r = P.analyse(L, m, c, None, outer_folds(m, c)); extra["main_40"] = P.held_and_inner(r, [[x["chosen"]["stability"]] for x in r])[0]
    if c.startswith("agu"):  # imagery window against rest window: a real difference that the same LDA must find
        R = load(c, s, "control")[0]; n = min(R.shape[-1], X.shape[-1]); k = np.flatnonzero(meta.rep == 0)
        L = P.log_power(band_covariances(np.r_[X[k][..., :n], R[k][..., :n]], 128)).astype(float)[:, [P.BROAD]].transpose(1, 0, 2)
        y = np.repeat([0, 1], len(k)); g = np.tile(np.arange(len(k)) * 5 // len(k), 2); a = []
        for i in range(5):
            W, b = P.lda_fit(L[:, g != i], y[g != i], 2); z = L[0][g == i] @ (W[0, 1] - W[0, 0]) + b[0, 1] - b[0, 0]; a.append(P.score(z, y[g == i]))
        extra["imagery_vs_rest"] = np.mean(a)
    return out, dict(c=c, s=s, **extra)

if __name__ == "__main__":
    with Pool(2) as pool: res = pool.map(one, [(c, s) for c in SUBJECTS for s in SUBJECTS[c]], chunksize=1)
    t = pd.DataFrame([x for r, _ in res for x in r], columns="c s amp stability peak right_band right_word".split()); t.to_csv(ROOT / "data/tmp/validation/plant.csv", index=False)
    per = pd.read_csv(ROOT / "results/phase2/decoding/per_subject.csv").pivot(index=["condition", "subject"], columns="arm", values="score")
    z = t[t.amp == 0].set_index(["c", "s"]); print("rerun minus saved, largest:", abs(z.stability - per.stability.reindex(z.index)).max(), abs(z.peak - per.peak.reindex(z.index)).max())
    for (c, a), g in t.groupby(["c", "amp"], sort=False):
        print(f"{c:9s} amp {a:.1f} stability {g.stability.mean():.3f} peak {g.peak.mean():.3f} right band {g.right_band.mean():.2f} right word {g.right_word.mean():.2f} p {wilcoxon(np.round(g.stability - .5, 9), alternative='greater').pvalue:.4f}")
    e = pd.DataFrame([x for _, x in res]); print(e.groupby("c")[["main_40", "imagery_vs_rest"]].agg(["mean", "min"]).round(3).to_string())
