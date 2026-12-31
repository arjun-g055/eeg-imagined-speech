"""Positive control with a known signal: imagined movement, train on day 1, test on day 2, nine people. NOT imagined speech.

    uv run python -m src.phase4.movement
Research prototype. Not a medical device.
"""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt
from sklearn.feature_selection import mutual_info_classif

from src.decoding.models import ShrinkageLDA
from src.evaluation.metrics import bootstrap_ci, holm, signed_rank_p
from src.phase4 import nets
from src.phase4.baselines import decoder
from src.phase4.finalists import RIEMANN16, clipped
from src.phase4.harness import OUT



def fbcsp_full(task):
    """Filter-bank CSP as published (Ang et al. 2012, simplified): nine 4 Hz bands from 4 to 40 Hz, CSP of each class against the rest with two pairs
    of filters, the four features with the most mutual information and their partners, then LDA. All steps are fitted on training trials."""
    seconds = task.params["seconds"]
    A, B = ([sosfiltfilt(butter(4, (f, f + 4), "bandpass", fs=128, output="sos"), X, axis=-1)[..., : int(seconds * 128)] for f in range(4, 40, 4)] for X in (task.X, task.X_test))
    S = np.zeros((len(task.X_test), task.classes))
    for k in range(task.classes):
        y, F, G = (task.y == k).astype(int), [], []
        for a, b in zip(A, B):
            C = np.einsum("nct,ndt->ncd", a, a)
            C /= np.einsum("ncc->n", C)[:, None, None]
            one, rest = C[y == 1].mean(0), C[y == 0].mean(0)
            W = eigh(one, one + rest + 1e-6 * np.eye(len(one)))[1][:, [0, 1, -2, -1]].T
            for x, out in ((a, F), (b, G)):
                v = (W @ x).var(-1)
                out.append(np.log(v / v.sum(1, keepdims=True)))
        F, G = np.concatenate(F, 1), np.concatenate(G, 1)
        best = np.argsort(-mutual_info_classif(F, y, random_state=0))[:4]
        use = sorted({j for i in best for j in (i, i // 4 * 4 + 3 - i % 4)})
        S[:, k] = ShrinkageLDA().fit(F[:, use], y).predict_proba(G[:, use])[:, 1]
    return S + 1e-9


METHODS = {"network": (nets.fit_predict, {}, (0, 1, 2)), "fbcsp": (decoder, {"decoder": "fbcsp"}, (0,)), "riemann": (decoder, {"decoder": "riemann"}, (0,)),
           "fbcsp_full": (fbcsp_full, {"seconds": 3.5}, (0,)), "fbcsp_full_2s": (fbcsp_full, {"seconds": 2.0}, (0,)),
           "lda": (decoder, {"decoder": "lda"}, (0,)), "riemann16": (clipped, RIEMANN16, (0,))}  # fmt: skip

if __name__ == "__main__":
    keys = [(n, s, seed) for n, (_, _, seeds) in METHODS.items() for s in range(1, 10) for seed in seeds]
    with ProcessPoolExecutor(3, mp_context=get_context("spawn")) as pool:
        k = list(pool.map(nets.movement, [(METHODS[n][0], METHODS[n][1], s, seed) for n, s, seed in keys]))
    t = pd.DataFrame(keys, columns=["method", "subject", "seed"]).assign(accuracy=[0.25 + 0.75 * v for v in k])
    t.to_csv(OUT / "movement.csv", index=False)
    print(t[t.method == "network"].groupby("seed").accuracy.mean())
    w = t.groupby(["subject", "method"]).accuracy.mean().unstack()
    print((100 * w).round(1).to_string(), (100 * w.mean()).round(1).to_string(), sep="\n")
    rows = []
    for a in ("riemann16", "network"):
        for b in ("lda", "riemann", "fbcsp", "fbcsp_full", "fbcsp_full_2s"):
            d = w[a] - w[b]
            low, high = bootstrap_ci(d)
            rows.append(dict(method=a, reference=b, gain=100 * d.mean(), low=100 * low, high=100 * high, better=int((d > 0).sum()), p=signed_rank_p(d, "two-sided")))
    r = pd.DataFrame(rows)
    r["p_holm"] = holm(r.p)
    r.to_csv(OUT / "movement_tests.csv", index=False)
    print(r.round(4).to_string(index=False))
