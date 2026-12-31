"""Audit of the speech test (nm000258). Recomputes the frozen result only; no new decoder. Research prototype.

    uv run python -m verification.phase3.speech
"""

from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import periodogram
from scipy.stats import wilcoxon

from src.evaluation.phase3_test import OUT, PEOPLE, RAW, load, person


def look(s):
    M = loadmat(RAW / f"S{s:02d}/sub-{s:02d}_eeg.mat")["EEG"]
    kind, code, art = M[:, -3:].astype(int).T
    X = M[:, :-3].reshape(len(M), 6, 4096)
    X = X - X.mean(-1, keepdims=True)
    L, meta, _ = load(s)
    rows = np.flatnonzero((kind == 1) & (code >= 6) & (code <= 11) & (art == 1))
    ok = np.array_equal(meta.trial_id, rows) and np.array_equal(meta.label, code[rows])
    full = M[rows, :-3].reshape(len(rows), 6, 4096)[..., 512:]  # 0.5 s = 512 samples at 1024 Hz
    r = np.mean([np.corrcoef(L[i, c, 4:-4], full[i, c, ::8][4:-4])[0, 1] for i in range(len(rows)) for c in range(6)])
    f, P = periodogram(X, 1024, window="hann")
    power = lambda a, b, k: np.log(P[k][..., (f >= a) & (f < b)].sum(-1)).mean(0)
    word = np.isin(code, range(6, 12))
    im, pr = word & (kind == 1) & (art == 1), word & (kind == 2) & (art == 1)
    bands = [(2, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
    diff = np.array([power(*b, pr) - power(*b, im) for b in bands])
    spectrum = np.array([power(*b, im).mean() for b in ((2, 4), (8, 13), (30, 45), (60, 100))])
    evoked = np.abs(X[im].mean(0)).reshape(6, 16, 256).mean((0, 2))  # 0.25 s steps
    near = [np.corrcoef(X[im][:, a].ravel(), X[im][:, b].ravel())[0, 1] for a, b in ((0, 2), (2, 4), (0, 5))]
    return dict(s=s, ok=ok, shape=M.shape, r=r, kinds=dict(pd.Series(kind).value_counts()), arts=dict(pd.Series(art).value_counts()),
                counts=np.bincount(code[rows], minlength=12)[6:].tolist(), nan=int(np.isnan(M).sum()), sd=float(X[im].std()),
                diff=diff, spectrum=spectrum, evoked=evoked, near=near)  # fmt: skip


def main():
    with Pool(8) as pool:
        t = pd.DataFrame([x[0] for x in pool.map(person, [(s, 0, True) for s in PEOPLE], chunksize=1)])
        info = pool.map(look, PEOPLE, chunksize=1)
    old = pd.read_csv(OUT / "coretto_people.csv")
    print("frozen result repeated: largest difference", float((t - old).abs().max().max().round(6)), (100 * t[["approach", "standard"]].mean()).round(2).to_dict())
    for i in info:
        print(i["s"], i["shape"], "rows, labels equal", i["ok"], "| corr with file samples from 0.5 s", round(i["r"], 4), "| kind", i["kinds"],
              "| artifact", i["arts"], "| imagined per word", i["counts"], "| NaN", i["nan"], "| SD", round(i["sd"], 1))  # fmt: skip
    D = np.array([i["diff"] for i in info])  # people, bands, channels
    print("\nlog power, pronounced minus imagined words (rows 2-4, 4-8, 8-13, 13-30, 30-45 Hz; columns F3 F4 C3 C4 P3 P4)\n", D.mean(0).round(2))
    print("people with more power when pronounced, by band:", (D.mean(2) > 0).sum(0), "two-sided p", [round(float(wilcoxon(D[:, b].mean(1)).pvalue), 5) for b in range(5)])
    print("log power, imagined, 2-4, 8-13, 30-45, 60-100 Hz:", np.mean([i["spectrum"] for i in info], 0).round(2))
    print("mean |evoked| by 0.25 s, imagined words:", np.mean([i["evoked"] for i in info], 0).round(3))
    print("correlation F3-C3, C3-P3, F3-P4:", np.mean([i["near"] for i in info], 0).round(2))


if __name__ == "__main__":
    main()
