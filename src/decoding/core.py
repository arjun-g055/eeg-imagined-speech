"""Shared core of phase 2: bands, band covariances and the split rules. Lead-owned; see documentation/phase2/plan.md."""

import numpy as np

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 40), "broad": (4, 40)}
CONDITIONS = {  # name: (dataset, paradigm)
    "ds_inner": ("ds003626", "inner"),
    "bcic": ("nm000113", "imagined"),
    "agu_trad": ("nm000174", "traditional"),
    "agu_game": ("nm000174", "game"),
}
OUTER, INNER = 5, 4


def band_covariances(X, sfreq):
    """(trials, bands, ch, ch) covariance in uV^2 per band, from each window alone, so no sample outside it is used."""
    n = X.shape[-1]
    t = np.linspace(-1, 1, n)
    X = X - X.mean(-1, keepdims=True)
    X = X - (X @ t / (t @ t))[..., None] * t
    taper = np.hanning(n)
    F = np.fft.rfft(X * taper, axis=-1)
    f = np.fft.rfftfreq(n, 1 / sfreq)
    scale = 2 / (n * (taper**2).sum())
    out = []
    for low, high in BANDS.values():
        k = F[..., (f >= low) & (f < high)]
        out.append((k @ k.conj().swapaxes(-1, -2)).real * scale)
    return np.stack(out, 1).astype(np.float32)


def log_power(C):
    """log band power, (trials, bands, ch), from ``band_covariances``."""
    return np.log(np.diagonal(C, axis1=-2, axis2=-1) + 1e-12)


def grouped_folds(meta, rows, k):
    """k folds over ``rows``. Each word's cue groups are cut, in recorded order, into k consecutive parts.

    A cue group (all repetitions after one cue) is never divided. Returns [(train rows, test rows)].
    """
    part = np.full(len(meta), -1)
    sub = meta.iloc[rows]
    for _, g in sub.groupby("label"):
        groups = g.sort_values("order").cue_group.drop_duplicates().to_numpy()
        for i, names in enumerate(np.array_split(groups, k)):
            part[rows[np.isin(sub.cue_group, names)]] = i
    return [(rows[part[rows] != i], rows[part[rows] == i]) for i in range(k)]


def outer_folds(meta, condition):
    """Outer folds for ONE participant: whole sessions for ds_inner, else 5 folds of cue groups."""
    rows = np.arange(len(meta))
    if condition == "ds_inner":
        s = meta.session.to_numpy()
        return [(rows[s != i], rows[s == i]) for i in np.unique(s)]
    return grouped_folds(meta, rows, OUTER)


def inner_folds(meta, train, condition):
    """Inner folds inside the outer training rows. ds_inner: each training session in two halves by run."""
    if condition == "ds_inner":
        m = meta.iloc[train]
        half = m.session.to_numpy() * 10 + (m.block.to_numpy() > 2)
        return [(train[half != h], train[half == h]) for h in np.unique(half)]
    return grouped_folds(meta, train, INNER)


def assert_no_leak(meta, train, test):
    for column in ("trial_id", "cue_group"):
        shared = set(meta[column].iloc[train]) & set(meta[column].iloc[test])
        if shared:
            raise ValueError(f"{column} on both sides of a split: {sorted(shared)[:3]}")
