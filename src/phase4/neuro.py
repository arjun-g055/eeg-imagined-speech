"""Physiological features with strongly regularised classifiers. ``uv run python -m src.phase4.neuro cache|check|<stage>``

Features of one trial come from that trial alone and use no label, so they are computed once per person
(data/derived/phase4/neuro). Everything that is learned from several trials is fitted in the training folds.
Research prototype. Not a medical device.
"""

import hashlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import mne
import numpy as np
import pandas as pd
from pyriemann.classification import MDM
from pyriemann.estimation import XdawnCovariances
from pyriemann.geometry.mean import mean_riemann
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from src.decoding.models import RIDGE, ShrinkageLDA
from src.phase4.data import DEV, RAW, ROOT, load
from src.phase4.harness import SAME_ORDER, experiment

CACHE = ROOT / "data/derived/phase4/neuro"
SF, REP = 128, 160  # araya: 160 samples for each of the five repetitions
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "low_beta": (13, 20), "high_beta": (20, 30), "gamma": (30, 40)}
PAC = [("delta", "low_beta"), ("theta", "low_beta"), ("theta", "high_beta"), ("theta", "gamma"), ("alpha", "gamma"), ("low_beta", "gamma")]
CONN = ["coh", "icoh", "plv", "wpli"]
SITES = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC6", "T7", "C3", "Cz", "C4", "T8", "CP5", "CP6", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
REGIONS = {"prefrontal": ["Fp1", "Fpz", "Fp2", "AF7", "AF8", "AFz"], "frontal_left": ["F7", "F5", "F3", "FC5", "FC3"], "frontal_mid": ["F1", "Fz", "F2", "FCz"],
           "frontal_right": ["F8", "F6", "F4", "FC6", "FC4"], "temporal_left": ["FT7", "T7", "TP7", "FT9", "TP9"], "temporal_right": ["FT8", "T8", "TP8", "FT10", "TP10"],
           "central_left": ["C5", "C3", "CP5", "CP3"], "central_mid": ["C1", "Cz", "C2", "CPz"], "central_right": ["C6", "C4", "CP6", "CP4"],
           "parietal": ["P7", "P5", "P3", "Pz", "P4", "P6", "P8"], "occipital": ["PO7", "O1", "POz", "Oz", "O2", "PO8"]}  # fmt: skip
CS = [0.003, 0.03, 0.3, 3.0, 30.0]


# ---------------------------------------------------------------- places on the head
def on_sphere(P):
    """Unit vectors from the centre of the best sphere, so that caps with different origins can be compared."""
    A = np.c_[2 * P, np.ones(len(P))]
    centre = np.linalg.lstsq(A, (P**2).sum(1), rcond=None)[0][:3]
    return (P - centre) / np.linalg.norm(P - centre, axis=1, keepdims=True)


@lru_cache(None)
def places(condition):
    """(indices of the electrodes nearest to SITES, region of each electrode)."""
    std = mne.channels.make_standard_montage("colin27_1005").get_positions()["ch_pos"]
    full = [n for r in REGIONS.values() for n in r] + SITES
    ref = dict(zip(full, on_sphere(np.array([std[n] for n in full]))))
    subject = DEV.get(condition, [0])[0]  # areeg has no development people
    if condition == "araya_covert":
        t = pd.read_csv(sorted((RAW / f"ds007591/sub-{subject}").glob("ses-*/eeg/*_electrodes.tsv"))[0], sep="\t").set_index("name")
        P = on_sphere(t.loc[load(condition, subject)[2]["ch_names"], ["x", "y", "z"]].to_numpy(float))
    else:
        info = load(condition, subject)[2]
        P = on_sphere(np.asarray(info["positions"], float)) if condition == "ds_inner" else None
        if P is None:  # names of the 10-20 system; sphere of the full cap, because six electrodes do not define one
            names = info["ch_names"]
            P = on_sphere(np.array([std[n] for n in names + full]))[: len(names)]
    region = {n: r for r, names in REGIONS.items() for n in names}
    sites = [n for n in ref if n in region]
    near = (P @ np.array([ref[n] for n in sites]).T).argmax(1)
    roi = sorted({int((P @ ref[n]).argmax()) for n in SITES if (P @ ref[n]).max() > 0.95})
    if condition == "araya_covert":  # dense patch on the left side of the head: 20 electrodes far from each other
        roi = [0]
        while len(roi) < 20:
            roi.append(int((P @ P[roi].T).max(1).argmin()))
        roi.sort()
    return roi, np.array([region[sites[i]] for i in near])


# ---------------------------------------------------------------- features of single trials
def analytic(X, low, high):
    """Analytic band signal of each trial alone: line removed, odd reflection at both ends, smooth band mask."""
    n = X.shape[-1]
    pad = n - 1
    X = np.concatenate([2 * X[..., :1] - X[..., pad:0:-1], X, 2 * X[..., -1:] - X[..., -2 : -pad - 2 : -1]], -1)
    f = np.fft.fftfreq(X.shape[-1], 1 / SF)
    w = max(0.5, 0.1 * low)
    mask = np.clip((f - low + w) / w, 0, 1) * np.clip((high + w - f) / w, 0, 1)
    return np.fft.ifft(np.fft.fft(X, axis=-1) * 2 * mask, axis=-1)[..., pad : pad + n].astype(np.complex64)


def covariances(X):
    """Each trial without its line, and its covariance in each band."""
    T = X.shape[-1]
    t = np.linspace(-1, 1, T)
    X = X - X.mean(-1, keepdims=True)
    X = X - (X @ t / (t @ t))[..., None] * t
    F = np.fft.rfft(X * np.hanning(T), axis=-1)
    f = np.fft.rfftfreq(T, 1 / SF)
    k = [F[..., (f >= lo) & (f < hi)] for lo, hi in BANDS.values()]
    return X, np.stack([(q @ q.conj().swapaxes(-1, -2)).real / q.shape[-1] for q in k], 1).astype(np.float32)


def trial_features(X, roi, repeated):
    """dict of arrays with trials first. ``repeated``: the five repetitions of araya are averaged after the power step."""
    n, ch, T = X.shape
    X, cov = covariances(X)
    segments = lambda a, k: np.stack([s.mean(-1) for s in np.array_split(a, k, -1)], -1)
    fold = lambda a: a.reshape(*a.shape[:-1], 5, REP) if repeated else a[..., None, :]
    out = {k: [] for k in ("tfr", "tfr5", "conn", "phase")}
    A = {}
    i, j = np.triu_indices(len(roi), 1)
    for name, (lo, hi) in BANDS.items():
        Z = analytic(X, lo, hi)
        P = fold(np.abs(Z) ** 2)
        out["tfr"].append(np.log(segments(P.mean(-2), 8) + 1e-6))
        if repeated:
            out["tfr5"].append(np.log(segments(P, 4) + 1e-6))
        R = Z[:, roi]
        A[name] = Z
        U = R / (np.abs(R) + 1e-9)
        S, L = R @ R.conj().swapaxes(1, 2), U @ U.conj().swapaxes(1, 2) / T
        p = np.sqrt(np.einsum("ncc->nc", S).real)
        C = (S / (p[:, :, None] * p[:, None]))[:, i, j]
        wpli = np.stack([(lambda q: q.mean(-1) / (np.abs(q).mean(-1) + 1e-9))((r[i] * r[j].conj()).imag) for r in R])
        out["conn"].append(np.stack([np.arctanh(np.abs(C).clip(0, 0.999)), C.imag, np.arctanh(np.abs(L[:, i, j]).clip(0, 0.999)), wpli], 1))
        if lo < 13:
            c = segments(fold(U).mean(-2), 8)
            out["phase"].append(np.stack([c.real, c.imag], 1))
    out = {k: np.stack(v, 1).astype(np.float32) for k, v in out.items() if v}  # trials, bands, ...
    out["cov"] = cov
    pac = []
    for a, b in PAC:
        e = np.abs(A[b])
        z = (e * A[a] / (np.abs(A[a]) + 1e-9)).mean(-1) / (e.mean(-1) + 1e-9)
        pac.append(np.log(np.abs(z) + 1e-3))
    out["pac"] = np.stack(pac, 1).astype(np.float32)
    s = fold(analytic(X, 0.5, 8).real).mean(-2)
    out["slow"] = segments(s, s.shape[-1] // 8).astype(np.float32)  # trials, electrodes, 62 ms steps
    return out


def key(x):
    return hashlib.md5(np.ascontiguousarray(x).tobytes()).hexdigest()


def build(job):
    condition, subject = job
    path = CACHE / f"{condition}_{subject:02d}"
    if (path / "keys.npy").exists():
        return
    path.mkdir(parents=True, exist_ok=True)
    X, meta, _ = load(condition, subject)
    parts = [trial_features(X[r].astype(float), places(condition)[0], condition == "araya_covert") for r in np.array_split(np.arange(len(X)), 10)]
    for name in parts[0]:
        a = np.concatenate([p[name] for p in parts])
        assert np.isfinite(a).all(), (job, name)
        np.save(path / f"{name}.npy", a)
    keys = np.array([key(x) for x in X])
    assert len(set(keys)) == len(keys), f"{job}: two equal trials"
    np.save(path / "time.npy", np.c_[meta.order, meta.session, meta.block].astype(float))  # no labels in the cache
    np.save(path / "keys.npy", keys)
    print(job, {k: v.shape for k, v in parts[0].items()}, flush=True)


@lru_cache(12)
def cached(condition, subject, name):
    return np.load(CACHE / f"{condition}_{subject:02d}" / f"{name}.npy")


@lru_cache(2)
def _others(condition, subject):
    """(subject, labels) in the order of the cache. The harness decides who is allowed."""
    from src.phase4.harness import Task


    return [(s, y) for s, _, y, _, _ in Task(condition, subject, 0, 0, None, None, None, None, None, 0, {}).others()]


def rows(task):
    """Rows of the training and test trials in the cache, found from the signals."""
    if not (CACHE / f"{task.condition}_{task.subject:02d}/keys.npy").exists():
        build((task.condition, task.subject))
    where = {k: i for i, k in enumerate(cached(task.condition, task.subject, "keys"))}
    a, b = (np.array([where[key(x)] for x in X]) for X in (task.X, task.X_test))
    assert not set(a) & set(b)
    return a, b


# ---------------------------------------------------------------- feature blocks, fitted on training rows
def project(C, tr, k):
    """Electrodes scaled by their training power, then the k strongest training components. Returns (trials, k, k) and the filter."""
    d = 1 / np.sqrt(np.einsum("ncc->c", C[tr]).astype(float) / len(tr) + 1e-9)
    M = C[tr].mean(0) * d[:, None] * d
    W = d[:, None] * np.linalg.eigh(M)[1][:, ::-1][:, : min(k, len(M))]
    return W.T @ C @ W, W


def spd(C):
    k = C.shape[-1]
    return C + RIDGE * np.einsum("ncc->n", C)[:, None, None] / k * np.eye(k)


def tangent(C, ref_rows):
    """Tangent vectors at the Riemannian mean of ``ref_rows``."""
    C = spd(C)
    w, V = np.linalg.eigh(mean_riemann(C[ref_rows], tol=1e-5, maxiter=30))
    I = (V / np.sqrt(w)) @ V.T
    w, V = np.linalg.eigh(I @ C @ I)
    L = (V * np.log(np.maximum(w, 1e-8))[:, None]) @ V.swapaxes(1, 2)
    i, j = np.triu_indices(C.shape[-1])
    return L[:, i, j] * np.where(i == j, 1, np.sqrt(2))


def past_mean(F, time, span):
    """Subtract the mean of up to ``span`` earlier trials (no labels, no later trials)."""
    order = np.argsort(time[:, 0])
    G = F[order]
    c = np.concatenate([np.zeros((1, *F.shape[1:])), np.cumsum(G, 0, dtype=float)])
    n = np.arange(len(G))
    lo = np.maximum(0, n - span)
    m = (c[n] - c[lo]) / np.maximum(n - lo, 1).reshape(-1, *[1] * (F.ndim - 1))
    m[0] = G[0]
    out = np.empty_like(G)
    out[order] = G - m
    return out


def block(task, name, tr, te, y, p):
    """Features of one family for the training rows and the test rows. ``y``: labels of the training rows."""
    c, s = task.condition, task.subject
    live = getattr(task, "live", None)
    get = lambda n: live[n] if live else cached(c, s, n)
    bands = [list(BANDS).index(b) for b in p.get("bands", BANDS)]
    if name == "riemann":
        C = get("cov")
        if p.get("regions"):  # only the electrodes of these regions
            use = np.flatnonzero(np.isin(places(c)[1], p["regions"]))
            use = use if len(use) > 1 else np.arange(2)  # coretto has no prefrontal or temporal electrode
            C = C[:, :, use][..., use]
        Z = []
        for b in bands:
            P, _ = project(C[:, b], tr, p.get("k", 16))
            ref = tr
            z = tangent(P, ref)
            if p.get("centre") == "session":  # transductive: each session uses the mean of its own unlabelled trials
                t = get("time")
                u = t[:, 1] if c == "ds_inner" else t[:, 2]
                z = z - np.stack([z[u == g].mean(0) for g in np.unique(u)])[np.searchsorted(np.unique(u), u)]
            Z.append(z)
        F = np.concatenate(Z, 1)
    elif name == "power":  # one window
        F = get("cov")[:, bands]
        F = np.log(np.einsum("nbcc->nbc", F) + 1e-9)
    elif name == "tfr":
        F = get("tfr")[:, bands]
        if "windows" in p:
            F = F[..., p["windows"]]
    elif name == "slow":
        F = get("slow")
    elif name == "conn":
        F = get("conn")[:, bands][:, :, CONN.index(p["measure"])]
    elif name == "phase":
        F = get("phase")
    elif name == "pac":
        F = get("pac")
    elif name == "xdawn":
        S = get("slow").astype(float)
        E = S[tr].transpose(1, 0, 2).reshape(S.shape[1], -1)
        d = 1 / (E.std(1) + 1e-9)
        W = d[:, None] * np.linalg.eigh(np.corrcoef(E) if len(d) > 1 else np.eye(1))[1][:, ::-1][:, :12]
        S = W.T @ S
        S = S / S[tr].std()
        x = XdawnCovariances(nfilter=2, estimator="lwf", xdawn_estimator="lwf").fit(S[tr], y)
        F = np.concatenate([x.transform(S[tr]), x.transform(S[te])])
        F = tangent(F, np.arange(len(tr)))
        return F[: len(tr)], F[len(tr) :]
    else:
        raise ValueError(name)
    if p.get("space") == "region" and name in ("power", "tfr", "slow", "pac"):
        axis = {"power": 2, "tfr": 2, "slow": 1, "pac": 2}[name]
        r = places(c)[1]
        F = np.stack([F.take(np.flatnonzero(r == g), axis).mean(axis) for g in np.unique(r)], 1)
    if p.get("drift"):
        F = past_mean(F, get("time"), p["drift"])
    F = F.reshape(len(F), -1)
    if p.get("pca"):
        m, sd = F[tr].mean(0), F[tr].std(0) + 1e-9
        G = (F - m) / sd
        V = np.linalg.svd(G[tr], full_matrices=False)[2][: p["pca"]]
        F = G @ V.T
    return F[tr], F[te]


# ---------------------------------------------------------------- classifiers
def softmax(s):
    e = np.exp(s - s.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def scale(A, B):
    m, s = A.mean(0), A.std(0) + 1e-9
    return (A - m) / s / np.sqrt(A.shape[1]), (B - m) / s / np.sqrt(A.shape[1])


def rotate(A, B):
    """Same inner products with at most as many columns as training trials: exact for L2 penalties and much faster."""
    if A.shape[1] <= len(A):
        return A, B
    V = np.linalg.svd(A, full_matrices=False)[2]
    return A @ V.T, B @ V.T


def stable(A, y, meta, seed, keep=0.1, runs=40):
    """Stability selection: features often in the best ``keep`` share of F values over random halves of the cue groups."""
    rng, groups = np.random.default_rng(seed), meta.cue_group.unique()
    count = np.zeros(A.shape[1])
    for _ in range(runs):
        r = meta.cue_group.isin(rng.choice(groups, len(groups) // 2, replace=False)).to_numpy()
        H = np.eye(y.max() + 1)[y[r]]
        H = H[:, H.sum(0) > 1]
        M = (H / H.sum(0)).T @ A[r]
        between = (H.sum(0)[:, None] * (M - A[r].mean(0)) ** 2).sum(0)
        F = between / (((A[r] - H @ M) ** 2).sum(0) + 1e-12)
        count += F >= np.quantile(F, 1 - keep)
    return np.argsort(-count)[: max(10, int(keep * A.shape[1]))]


def fit_grid(A, y, B, clf, classes, weight=None):
    """{setting: probabilities for B}"""
    A, B = scale(A, B)
    if clf == "lda":
        return {0: ShrinkageLDA().fit(A, y).predict_proba(B)}
    if clf in ("l1", "enet"):
        ratio = 1.0 if clf == "l1" else 0.5
        A, B = A * np.sqrt(A.shape[1]), B * np.sqrt(A.shape[1])
        make = lambda C: LogisticRegression(solver="saga", l1_ratio=ratio, C=C, class_weight="balanced", max_iter=150, tol=1e-2)
        return {C: make(C).fit(A, y).predict_proba(B) for C in (0.03, 0.1, 0.3)}
    A, B = rotate(A, B)
    if clf == "svm":
        return {C: softmax(LinearSVC(C=C, class_weight="balanced").fit(A, y).decision_function(B)) for C in (0.1, 1.0, 10.0)}
    return {C: LogisticRegression(C=C, class_weight="balanced", max_iter=300).fit(A, y, sample_weight=weight).predict_proba(B) for C in CS}


def loss(P, y):
    """Log loss with equal weight for each class."""
    q = -np.log(np.clip(P[np.arange(len(y)), y], 1e-6, 1))
    return np.mean([q[y == k].mean() for k in np.unique(y)])


def decode(task):
    """One or more feature families. Penalty from inner folds (log loss). Families: joined, averaged, or stacked."""
    import warnings

    warnings.filterwarnings("ignore")
    p, y, clf = task.params, task.y, task.params.get("clf", "l2")
    if p.get("live"):  # control windows and control channels are not in the cache
        task.live = {"cov": np.concatenate([covariances(x.astype(float))[1] for x in (task.X, task.X_test)])}
        tr, te = np.arange(len(task.X)), np.arange(len(task.X), len(task.X) + len(task.X_test))
    else:
        tr, te = rows(task)
    if p.get("shuffle"):  # control: labels of whole cue groups are exchanged in the training data
        g = task.meta.cue_group.to_numpy()
        names, first = np.unique(g, return_index=True)
        new = dict(zip(names, np.random.default_rng([task.seed, task.subject, task.fold]).permutation(y[first])))
        y = np.array([new[i] for i in g])
    blocks = p["features"]
    if p.get("join", "early") == "early":
        blocks = [blocks]
    else:
        blocks = [[b] for b in blocks]

    def grid(group, a, b, ya, meta):
        parts = [block(task, n, a, b, ya, q) for n, q in group]
        A, B = (np.concatenate([scale(*z)[i] for z in parts], 1) for i in (0, 1))
        if p.get("stable"):
            keep = stable(A, ya, meta, task.seed)
            A, B = A[:, keep], B[:, keep]
        return fit_grid(A, ya, B, clf, task.classes)

    inner = task.inner() if clf != "lda" or p.get("join") == "stack" else []
    outer, oof, chosen = [], [], []
    for group in blocks:
        held = []
        for a, b in inner:
            held.append(grid(group, tr[a], tr[b], y[a], task.meta.iloc[a].reset_index(drop=True)))
        final = grid(group, tr, te, y, task.meta)
        if held:
            yy = np.concatenate([y[b] for _, b in inner])
            losses = {C: loss(np.concatenate([h[C] for h in held]), yy) for C in held[0]}
            best = min(losses, key=losses.get)
            oof.append((np.concatenate([h[best] for h in held]), yy, losses[best]))
        else:
            best = next(iter(final))
        outer.append(final[best])
        chosen.append(best)
    if p.get("join") == "stack":  # weight = inner gain over the uniform guess, zero when there is no gain
        w = np.array([max(0, np.log(task.classes) - o[2]) for o in oof])
        w = w / w.sum() if w.sum() > 0 else np.ones(len(w)) / len(w)
    elif p.get("join") == "pick":  # the block with the lowest inner loss
        w = np.eye(len(oof))[int(np.argmin([o[2] for o in oof]))]
    else:
        w = np.ones(len(outer)) / len(outer)
    return sum(a * b for a, b in zip(w, outer))


def mdm(task):
    """Minimum distance to the Riemannian class mean, one distance for each band."""
    tr, te = rows(task)
    C, D = cached(task.condition, task.subject, "cov"), 0
    for b in range(len(BANDS)):
        P = spd(project(C[:, b], tr, task.params["k"])[0])
        D = D + MDM(metric="riemann").fit(P[tr], task.y).transform(P[te]) ** 2
    return softmax(-D / D.std())


def transfer(task):
    """Tangent vectors of other people, each person centred at the mean of that person, with a small weight from inner folds."""
    p, (tr, te) = task.params, rows(task)
    own = cached(task.condition, task.subject, "cov")
    pool = _others(task.condition, task.subject)

    def joint(a, b, ya):
        A, B, O = [], [], []
        for i in range(len(BANDS)):
            P, W = project(own[:, i], a, p["k"])
            z = tangent(P, a)
            A.append(z[a]), B.append(z[b])
            scaled = np.sqrt(np.einsum("ncc->c", own[a, i]) / len(a))
            extra = []
            for s, _ in pool:
                C = cached(task.condition, s, "cov")[:, i]
                V = W * (scaled / np.sqrt(np.einsum("ncc->c", C) / len(C) + 1e-9))[:, None]  # same filter, own electrode gains
                extra.append(tangent(V.T @ C @ V, np.arange(len(C))))
            O.append(np.concatenate(extra))
        A, B, O = (np.concatenate(q, 1) for q in (A, B, O))
        yo = np.concatenate([q for _, q in pool])
        _, B = scale(A, B)
        A, O = scale(A, O)
        out = {}
        A2, rest = rotate(np.concatenate([A, O]), B)
        for w in p["weights"]:
            weight = np.r_[np.full(len(a), float(w >= 0)), np.full(len(yo), abs(w) * len(a) / len(yo))]
            keep = weight > 0
            for C in CS[:4]:
                m = LogisticRegression(C=C, class_weight="balanced", max_iter=200)
                out[w, C] = m.fit(A2[keep], np.r_[ya, yo][keep], sample_weight=weight[keep]).predict_proba(rest)
        return out

    final, inner = joint(tr, te, task.y), task.inner(3)
    held = [joint(tr[a], tr[b], task.y[a]) for a, b in inner]
    yy = np.concatenate([task.y[b] for _, b in inner])
    return final[min(final, key=lambda k: loss(np.concatenate([h[k] for h in held]), yy))]


def repetitions(task):
    """araya only: each of the five repetitions is a training example, and the five probabilities are averaged."""
    tr, te = rows(task)
    F = cached(task.condition, task.subject, "tfr5")  # trials, bands, electrodes, repetition, 4 windows
    F = F.transpose(0, 3, 1, 2, 4).reshape(len(F), 5, -1)

    def grid(a, b, ya):
        G = fit_grid(F[a].reshape(-1, F.shape[-1]), np.repeat(ya, 5), F[b].reshape(-1, F.shape[-1]), "l2", task.classes)
        return {C: np.exp(np.log(P + 1e-9).reshape(len(b), 5, -1).mean(1)) for C, P in G.items()}

    norm = lambda P: P / P.sum(1, keepdims=True)
    held = [(grid(tr[a], tr[b], task.y[a]), task.y[b]) for a, b in task.inner()]
    yy = np.concatenate([q for _, q in held])
    best = min(CS, key=lambda C: loss(norm(np.concatenate([h[C] for h, _ in held])), yy))
    return norm(grid(tr, te, task.y)[best])


def subset(task):
    """One band, one region or one time window alone. The inner score selects it.

    The inner scores of all choices go to disk: they are the importance table (no test fold is used for it)."""
    tr, te = rows(task)
    model, r = task.params.get("model", "power"), places(task.condition)[1]
    areas = [g for g in REGIONS if (r == g).any()]
    if model == "riemann":
        choice = {("band", b): ("riemann", {"k": 16, "bands": [b]}) for b in BANDS}
        choice |= {("region", g): ("riemann", {"k": 8, "regions": [g]}) for g in areas if (r == g).sum() > 1}
        get = lambda q, a, b, y: block(task, q[0], a, b, y, q[1])
    else:
        F = cached(task.condition, task.subject, "tfr")
        choice = {("band", b): F[:, i] for i, b in enumerate(BANDS)}
        choice |= {("region", g): F[:, :, r == g] for g in areas}
        choice |= {("window", f"{k + 1} of 8"): F[..., k] for k in range(8)}
        get = lambda q, a, b, y: (q[a].reshape(len(a), -1), q[b].reshape(len(b), -1))
    out, inner = [], task.inner()
    for k, q in choice.items():
        acc = []
        for a, b in inner:
            A, B = get(q, tr[a], tr[b], task.y[a])
            acc.append(balanced(task.y[b], fit_grid(A, task.y[a], B, "lda", task.classes)[0]))
        out.append((*k, (np.mean(acc) - 1 / task.classes) / (1 - 1 / task.classes)))
    t = pd.DataFrame(out, columns=["kind", "name", "inner_kappa"]).assign(model=model, condition=task.condition, subject=task.subject, fold=task.fold)
    (CACHE / "inner").mkdir(exist_ok=True)
    t.to_csv(CACHE / f"inner/{model}_{task.condition}_{task.subject:02d}_{task.fold}.csv", index=False)
    best = t.loc[t.inner_kappa.idxmax()]
    A, B = get(choice[best.kind, best["name"]], tr, te, task.y)
    return fit_grid(A, task.y, B, "lda", task.classes)[0]


def balanced(y, P):
    return np.mean([(P[y == k].argmax(1) == k).mean() for k in np.unique(y)])


# ---------------------------------------------------------------- shortcuts: no EEG
def time_only(task):
    """Trial time, session and block only, or the training labels of the trials next to the test trial."""
    (tr, te), kind = rows(task), task.params["kind"]
    t = cached(task.condition, task.subject, "time")
    if kind == "knn":  # vote of the training trials nearest in time
        d = np.abs(t[te, 0][:, None] - t[tr, 0])
        w = np.exp(-d / task.params["width"]) + 1e-12
        P = w @ np.eye(task.classes)[task.y] / np.bincount(task.y, minlength=task.classes)
        return P / P.sum(1, keepdims=True)
    if kind == "smooth":  # ramp, waves and blocks
        x = t[:, 0] / t[:, 0].max()
        g = np.unique(t[:, 1:], axis=0, return_inverse=True)[1].ravel()
        F = np.c_[x, x**2, *[f(np.pi * k * x) for k in range(1, 9) for f in (np.cos, np.sin)], np.eye(g.max() + 1)[g]]
    else:  # "neighbours": labels of training trials at -3 to +3. Trials that are not in the training data give zeros
        known = {o: k for o, k in zip(t[tr, 0], task.y)}
        E = np.eye(task.classes + 1)[:, : task.classes]
        F = np.array([np.concatenate([E[known.get(o + l, task.classes)] for l in (-3, -2, -1, 1, 2, 3)]) for o in t[:, 0]])
    held = [(fit_grid(F[tr[a]], task.y[a], F[tr[b]], "l2", task.classes), task.y[b]) for a, b in task.inner()]
    yy = np.concatenate([q for _, q in held])
    best = min(CS, key=lambda C: loss(np.concatenate([h[C] for h, _ in held]), yy))
    return fit_grid(F[tr], task.y, F[te], "l2", task.classes)[best]


def position(task):
    """Word of other people at the same trial number: must be at chance before labels of other people are used."""
    _, te = rows(task)
    t = cached(task.condition, task.subject, "time")
    P = np.full((len(te), task.classes), 1e-3)
    for s, y in _others(task.condition, task.subject):
        o = cached(task.condition, s, "time")[:, 0]
        known = dict(zip(o, y))
        for i, r in enumerate(te):
            if t[r, 0] in known:
                P[i, known[t[r, 0]]] += 1
    return P / P.sum(1, keepdims=True)


# ---------------------------------------------------------------- stages
def run(name, features, fn=decode, conditions=None, seeds=(0,), family="neuro", part="eeg", **p):
    if features is not None:
        p["features"] = features
    return experiment(name, family, fn, p, conditions=conditions, seeds=seeds, workers=3, part=part)


OPEN = [c for c in DEV if c not in SAME_ORDER]


def controls():
    for kind, extra in (("knn", {"width": 3}), ("knn", {"width": 20}), ("smooth", {}), ("neighbours", {})):
        run("time_only", None, time_only, family="control", kind=kind, **extra)
    run("position_of_others", None, position, conditions=OPEN, family="control")


def screen():
    run("power", [["power", {}]])
    run("tfr", [["tfr", {}]])
    run("tfr_region", [["tfr", {"space": "region"}]])
    run("tfr_pca", [["tfr", {"pca": 30}]], clf="lda")
    run("slow", [["slow", {}]])
    run("xdawn", [["xdawn", {}]])
    run("phase", [["phase", {}]])
    run("pac", [["pac", {}]])
    for m in CONN:
        run("conn", [["conn", {"measure": m}]])
    run("riemann16", [["riemann", {"k": 16}]])


def phase():
    run("phase", [["phase", {}]])


def riemann():
    run("riemann16", [["riemann", {"k": 16}]], clf="lda")
    run("riemann8", [["riemann", {"k": 8}]])
    run("riemann32", [["riemann", {"k": 32}]])
    run("riemann16", [["riemann", {"k": 16, "centre": "session"}]])
    run("mdm", None, mdm, k=16)
    run("riemann16", [["riemann", {"k": 16}]], clf="svm")
    run("transfer", None, transfer, conditions=OPEN, k=12, weights=[0, 0.3, 1.0])
    run("transfer", None, transfer, conditions=OPEN, k=12, weights=[-1.0])  # other people only


def bands():
    for b in BANDS:
        run("riemann16_band", [["riemann", {"k": 16, "bands": [b]}]])
        run("power_band", [["power", {"bands": [b]}]])


RIEMANN, TFR = ["riemann", {"k": 16}], ["tfr", {"space": "region"}]
TRIO = [RIEMANN, ["conn", {"measure": "coh"}], ["xdawn", {}]]


def drift():
    for span in (10, 40):
        run("power_drift", [["power", {"drift": span}]])
        run("riemann16_drift", [["riemann", {"k": 16, "drift": span}]])
        run("tfr_region_drift", [["tfr", {"space": "region", "drift": span}]])


def sparse():
    run("power", [["power", {}]], clf="lda")
    run("power", [["power", {}]], clf="svm")
    run("power", [["power", {}]], clf="l1")
    run("power", [["power", {}]], clf="enet")
    run("tfr_region", [["tfr", {"space": "region"}]], clf="lda")
    run("tfr_stable", [["tfr", {}]], stable=True)
    run("riemann16_stable", [RIEMANN], stable=True)
    run("subset", None, subset)
    run("repetitions", None, repetitions, conditions=["araya_covert"])


def candidate():
    """Controls and ablations of the Riemann candidate."""
    run("riemann16_shuffled", [RIEMANN], seeds=range(5), family="neuro_control", shuffle=True)
    run("riemann16_live", [RIEMANN], conditions=["ds_inner", "agu_trad", "agu_game", "araya_covert"], family="neuro_control", part="pre", live=True)
    for part in ("eog", "emg"):
        run("riemann16_live", [RIEMANN], conditions=["ds_inner", "araya_covert"], family="neuro_control", part=part, live=True)
    for b in BANDS:
        run("riemann16_without", [["riemann", {"k": 16, "bands": [x for x in BANDS if x != b]}]])
    edge = ["prefrontal", "temporal_left", "temporal_right"]
    run("riemann16_places", [["riemann", {"k": 16, "regions": edge}]], conditions=[c for c in DEV if c != "coretto"])
    run("riemann16_places", [["riemann", {"k": 16, "regions": [r for r in REGIONS if r not in edge]}]])


def ensembles():
    families = [["power", {}], RIEMANN, TFR, ["slow", {}], ["xdawn", {}], ["conn", {"measure": "icoh"}], ["pac", {}]]
    for join in ("early", "mean", "stack"):
        run("all_families", families, join=join)


def small_ensembles():
    sizes = [["riemann", {"k": k}] for k in (8, 16, 32)]
    run("riemann_sizes", sizes, join="pick")
    run("riemann_sizes", sizes, join="mean")
    run("riemann_coh_xdawn", TRIO, join="mean")
    run("riemann_coh_xdawn_shuffled", TRIO, join="mean", seeds=range(2), family="neuro_control", shuffle=True)


def ranking():
    run("subset", None, subset, model="riemann")


def importance():
    """Mean inner score of each band, region and time window -> results/phase4/neuro_importance.csv"""
    t = pd.concat([pd.read_csv(f) for f in sorted((CACHE / "inner").glob("*.csv"))])
    person = t.groupby(["condition", "model", "kind", "name", "subject"]).inner_kappa.mean().reset_index()
    g = person.groupby(["condition", "model", "kind", "name"]).inner_kappa
    w = pd.DataFrame({"inner_kappa_x100": 100 * g.mean(), "sd_people_x100": 100 * g.std(), "people": g.size(), "people_above_0": g.apply(lambda v: int((v > 0).sum()))})
    w = w.reset_index()
    sets = w.groupby(["model", "kind", "name"]).agg(sets=("condition", "nunique"), inner_kappa_x100=("inner_kappa_x100", "mean"), sd_people_x100=("sd_people_x100", "mean"),
                                           people=("people", "sum"), people_above_0=("people_above_0", "sum")).reset_index().assign(condition="mean of sets")  # fmt: skip
    w = pd.concat([sets, w.assign(sets=1)])[["condition", "model", "kind", "name", "sets", *w.columns[4:]]].round(2)
    w.to_csv(ROOT / "results/phase4/neuro_importance.csv", index=False)
    print(w[w.condition == "mean of sets"].sort_values(["model", "kind", "inner_kappa_x100"], ascending=False).to_string(index=False))


def table():
    """All configurations of this area from the log: kappa x100 for each set, and a sign test style summary over people."""
    from scipy.stats import wilcoxon

    from src.phase4.harness import LOG

    t = pd.read_csv(LOG, keep_default_na=False)
    t = t[(t.error == "") & (t.people == "dev") & (t.name.isin(["noise", "time_only", "position_of_others"]) | t.family.isin(["neuro", "neuro_control", "classical"]))]
    t = t.assign(kappa=100 * t.kappa.astype(float), log_loss=t.log_loss.astype(float))
    out = []
    for (e, name, params), g in t.groupby(["experiment", "name", "params"], sort=False):
        person = g.groupby(["condition", "subject"]).kappa.mean()
        sets = person.groupby("condition").mean()
        out.append({"id": e, "name": name, "params": params.replace('"', ""), **sets.round(1), "sets": len(sets), "mean": round(sets.mean(), 2),
                    "without_agu_trad": round(sets.drop("agu_trad", errors="ignore").mean(), 2), "people_above_0": f"{(person > 0).sum()}/{len(person)}",
                    "p_people": round(wilcoxon(person, alternative="greater").pvalue, 3), "log_loss": round(g.log_loss.mean(), 3)})  # fmt: skip
    out = pd.DataFrame(out)
    out.to_csv(CACHE / "table.csv", index=False)
    print(out.to_string(index=False))


def null(runs=2000):
    """Permutation test of the saved predictions: labels of whole cue groups change places inside each test fold.

    All people of a set get the same random numbers, so people with one word order get one permutation. The corrected p value
    uses the largest mean kappa of all six-set configurations of this area in each permutation: it includes the search."""
    from src.phase4.harness import LOG, OUT

    t = pd.read_csv(LOG, keep_default_na=False)
    t = t[(t.family == "neuro") & (t.error == "") & (t.seed.astype(int) == 0)]
    names = t.groupby("experiment", sort=False).agg(name=("name", "first"), params=("params", "first"), sets=("condition", "nunique"), people=("subject", "size"))
    files = {e: np.load(OUT / f"predictions/{e}.npz") for e in names.index}
    total = np.full((len(names), len(DEV), runs + 1), np.nan)  # the last column is the real order
    for c_i, c in enumerate(DEV):
        has = [i for i, e in enumerate(names.index) if any(k.startswith(c + "|") for k in files[e].files)]
        people = np.zeros((len(has), len(DEV[c]), runs + 1))
        for s_i, s in enumerate(DEV[c]):
            meta = load(c, s)[1]
            base = files[names.index[has[0]]]
            y, fold = base[f"{c}|{s}|0|y"], base[f"{c}|{s}|0|fold"]
            assert (y == meta.label).all()
            pred = np.stack([files[names.index[i]][f"{c}|{s}|0|P"].argmax(1) for i in has])
            K, group = y.max() + 1, meta.cue_group.to_numpy()
            rng = np.random.default_rng([7, c_i])
            for f in np.unique(fold):
                r = np.flatnonzero(fold == f)
                _, first, inverse = np.unique(group[r], return_index=True, return_inverse=True)
                for b in range(runs + 1):
                    z = y[r][first][rng.permutation(len(first)) if b < runs else slice(None)][inverse]
                    n = np.bincount(z, minlength=K)
                    acc = ((pred[:, r] == z) / n[z]).sum(1) / (n > 0).sum()
                    people[:, s_i, b] += (acc - 1 / K) / (1 - 1 / K) / len(np.unique(fold))
        total[has, c_i] = people.mean(1)
        print(c, "done", flush=True)
    M = 100 * np.nanmean(total, 1)
    six = names.sets.to_numpy() == 6
    top = M[six, :-1].max(0)
    out = names.assign(kappa=M[:, -1], null_mean=M[:, :-1].mean(1), null_sd=M[:, :-1].std(1), p=(1 + (M[:, :-1] >= M[:, -1:]).sum(1)) / (runs + 1),
                       p_search=np.where(six, [(1 + (top >= v).sum()) / (runs + 1) for v in M[:, -1]], np.nan))  # fmt: skip
    for c_i, c in enumerate(DEV):
        out[f"p_{c}"] = [(1 + (r[:-1] >= r[-1]).sum()) / (runs + 1) if np.isfinite(r[-1]) else np.nan for r in total[:, c_i]]
    out.round(4).to_csv(CACHE / "null.csv")
    print(f"{six.sum()} six-set configurations; largest mean kappa without information: median {np.median(top):.2f}, 95 % {np.quantile(top, 0.95):.2f}")
    print(out.round(3).sort_values("kappa", ascending=False).to_string())


def check():
    """Self-check with made-up data: band filter, causal drift removal, no test data in fitted steps, classifier."""
    from types import SimpleNamespace

    rng, n = np.random.default_rng(0), 80
    x = np.sin(2 * np.pi * 10 * np.arange(320) / SF)[None, None]
    assert (np.abs(analytic(x, 8, 13)) ** 2).mean() > 50 * (np.abs(analytic(x, 13, 20)) ** 2).mean()
    F, time = rng.normal(size=(n, 5)), np.c_[rng.permutation(n), np.ones((n, 2))]
    G = F.copy()
    last = time[:, 0] >= 50
    G[last] += 9
    assert np.allclose(past_mean(F, time, 10)[~last], past_mean(G, time, 10)[~last])
    y, tr, te = rng.integers(0, 4, n), np.arange(60), np.arange(60, n)
    A = rng.normal(size=(n, 2, 8, 100))
    store = {"cov": np.repeat(A @ A.swapaxes(2, 3), 3, 1), "slow": rng.normal(size=(n, 8, 40)), "tfr": rng.normal(size=(n, 6, 8, 8)), "time": time}
    task, real = SimpleNamespace(condition="bcic", subject=1), globals()["cached"]
    try:
        for name in ("riemann", "power", "xdawn", "slow"):
            globals()["cached"] = lambda c, s, k: store[k]
            one = block(task, name, tr, te, y[tr], {"k": 4})[0]
            other = {k: v.copy() for k, v in store.items()}
            for k in ("cov", "slow", "tfr"):
                other[k][te] *= 7
            globals()["cached"] = lambda c, s, k: other[k]
            assert np.allclose(one, block(task, name, tr, te, y[tr], {"k": 4})[0]), f"{name}: training features depend on test trials"
    finally:
        globals()["cached"] = real
    n, tr, te = 200, np.arange(100), np.arange(100, 200)
    y, Z = rng.integers(0, 4, n), rng.normal(size=(n, 500))
    Z[:, :20] += 2 * np.eye(4)[y].repeat(5, 1)
    for clf in ("l2", "lda", "svm", "l1"):
        P = list(fit_grid(Z[tr], y[tr], Z[te], clf, 4).values())
        assert max((q.argmax(1) == y[te]).mean() for q in P) > 0.6, clf
    print("check passed")


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "cache":
        with ProcessPoolExecutor(3) as pool:
            list(pool.map(build, [(c, s) for c in DEV for s in DEV[c]]))
    else:
        globals()[stage]()
