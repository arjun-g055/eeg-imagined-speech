"""Audit of the unplanned `reference` finding. The method is unchanged (clip, band covariance, tangent space, LDA). Only the labels or the
signals change. The tangent space reads no labels, so each fold computes it once and only the LDA is repeated for each null run.

    PHASE4_UNLOCK=sealed OMP_NUM_THREADS=1 uv run python verification/phase4/reference_null.py real|null|dev
Research prototype. Not a medical device.
"""

import json
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np

OUT = ROOT / "verification/phase4/scores"
MAIN = [(c, s) for c, p in {"coretto": range(2, 15, 2), "areeg": range(12), "ds_inner": range(2, 11, 2), "araya_covert": range(4, 10),
                            "bcic": range(2, 15, 2)}.items() for s in p]  # fmt: skip
DEVP = [(c, s) for c, p in {"coretto": range(1, 16, 2), "ds_inner": range(1, 10, 2), "araya_covert": range(1, 4), "bcic": range(1, 16, 2)}.items() for s in p]


def signals(c, s, part):
    from src.phase4 import data

    cached = data.CACHE / f"{c}_{s:02d}_{part}.npz"
    if not cached.exists():  # do not write into the project cache
        data.CACHE = Path(tempfile.gettempdir()) / "audit_phase4_cache"
    X, meta, _ = data.load(c, s, part)
    return X, meta


def kappa(y, guess, fold, k):  # own scorer
    acc = [np.mean([np.mean(guess[(fold == f) & (y == w)] == w) for w in np.unique(y[fold == f])]) for f in np.unique(fold)]
    return float((np.mean(acc) - 1 / k) / (1 - 1 / k))


def folds(meta, c):  # own code, from the text of the plan
    n, part = np.arange(len(meta)), np.zeros(len(meta), int)
    if c == "ds_inner":
        part = np.unique(meta.session, return_inverse=True)[1]
    elif c == "areeg":
        for i, group in enumerate(np.array_split(np.unique(meta.session), 5)):
            part[meta.session.isin(group)] = i
    else:
        for _, g in meta.groupby("label"):
            names = g.sort_values("order").cue_group.drop_duplicates().to_numpy()
            for i, names in enumerate(np.array_split(names, 5)):
                part[n[meta.cue_group.isin(names)]] = i
    return part


def job(a):
    from src.decoding.core import band_covariances
    from src.decoding.models import PerBand, ShrinkageLDA

    c, s, part, runs = a
    path, start = OUT / f"{c}_{s:02d}_{part}_{runs}.json", time.time()
    if path.exists():
        return
    X, meta = signals(c, s, part)
    y, k, fold = meta.label.to_numpy(), int(meta.label.max()) + 1, folds(meta, c)
    groups, first, of = np.unique(meta.cue_group.astype(str), return_index=True, return_inverse=True)
    rng = np.random.default_rng([91, s, len(y)])
    order = meta.order.to_numpy()
    # rotated labels: the word order (and any drift) stays, but it moves against the signal, inside each session
    rotated = []
    for _ in range(runs):
        new = np.empty(len(groups), int)
        for u in np.unique(meta.session.to_numpy()[first]):
            g = np.flatnonzero(meta.session.to_numpy()[first] == u)
            g = g[np.argsort(order[first[g]])]
            new[g] = np.roll(y[first[g]], rng.integers(3, max(4, len(g) - 2)))
        rotated.append(new[of])
    shuffles = []
    guess = np.zeros((1 + 2 * runs, len(y)), int)
    for f in np.unique(fold):
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        assert not set(meta.cue_group.iloc[tr]) & set(meta.cue_group.iloc[te])
        limit = 5 * 1.4826 * np.median(np.abs(X[tr]), axis=(0, 2), keepdims=True)
        C, T = (band_covariances(X[r].clip(-limit, limit), 128)[:, :5] for r in (tr, te))
        m = PerBand("tangent").fit(C)
        A, B = m.transform(C), m.transform(T)
        del C, T
        g, w = np.unique(of[tr], return_inverse=True)
        labels = [y[tr]] + [y[first[g]][rng.permutation(len(g))][w] for _ in range(runs)] + [r[tr] for r in rotated]
        for i, q in enumerate(labels):
            lda = ShrinkageLDA().fit(A, q)
            guess[i, te] = lda.predict(B)
    out = dict(condition=c, subject=int(s), part=part, n=len(y), kappa=kappa(y, guess[0], fold, k),
               shuffled=[kappa(y, q, fold, k) for q in guess[1 : 1 + runs]], rotated=[kappa(r, q, fold, k) for r, q in zip(rotated, guess[1 + runs :])],
               guess=guess[0].tolist(), y=y.tolist(), fold=fold.tolist(), seconds=time.time() - start)  # fmt: skip
    path.write_text(json.dumps(out))
    print(c, s, part, f"{100 * out['kappa']:+.2f}", f"null {100 * np.mean(out['shuffled'] or [0]):+.2f} rotated {100 * np.mean(out['rotated'] or [0]):+.2f}  {out['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    parts = {"ds_inner": ("eeg", "pre", "eog", "emg"), "araya_covert": ("eeg", "pre", "eog", "emg"), "areeg": ("eeg", "pre")}
    jobs = {"null": [(c, s, "eeg", 60) for c, s in MAIN],
            "real": [(c, s, p, 0) for c, s in MAIN for p in parts.get(c, ()) if p != "eeg"] + [(c, s, p, 0) for c, s in DEVP for p in parts.get(c, ("eeg",))],
            }[sys.argv[1]]  # fmt: skip
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 3, mp_context=get_context("spawn")) as pool:
        list(pool.map(job, jobs))
