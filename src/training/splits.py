"""Outer splits from the fixed analysis plan, and the check that they do not leak."""

import numpy as np


def make_folds(meta, split):
    """List of {fold, train, val, test} with positional row indices into ``meta``.

    within: test one session; val is the last run of that participant's remaining sessions.
    loso: test one participant; val is the next two participants in order (cyclic).
    Both validation rules are fixed in advance and do not depend on any score.
    """
    subject, session, run = (meta[c].to_numpy() for c in ("subject", "session", "run"))
    subjects = np.unique(subject)
    folds = []
    if split == "within":
        for sub in subjects:
            for ses in np.unique(session[subject == sub]):
                rest = (subject == sub) & (session != ses)
                last = max(zip(session[rest], run[rest]))
                val = rest & (session == last[0]) & (run == last[1])
                test = (subject == sub) & (session == ses)
                folds.append((f"sub-{sub:02d}_ses-{ses:02d}", rest & ~val, val, test))
    elif split == "loso":
        for i, sub in enumerate(subjects):
            val = np.isin(subject, [subjects[(i + k) % len(subjects)] for k in (1, 2)])
            test = subject == sub
            folds.append((f"sub-{sub:02d}", ~val & ~test, val, test))
    else:
        raise ValueError(f"unknown split {split!r}")
    return [
        {"fold": f, "train": np.flatnonzero(a), "val": np.flatnonzero(b), "test": np.flatnonzero(c)}
        for f, a, b, c in folds
    ]


def check_folds(folds, meta, split):
    """Raise ValueError if any trial, run, session or subject is on both sides of a boundary that forbids it."""

    def fail(why):
        raise ValueError(f"split integrity: {why}")

    if meta["trial_id"].duplicated().any():
        fail("duplicate trial_id in the data")
    # Units that may not be shared, for each pair of parts.
    if split == "within":
        forbidden = {("train", "test"): "session", ("val", "test"): "session", ("train", "val"): "run"}
    else:
        forbidden = dict.fromkeys([("train", "test"), ("val", "test"), ("train", "val")], "subject")
    levels = ["subject", "session", "run"]
    keys = {
        level: [tuple(r) for r in meta[levels[: levels.index(level) + 1]].itertuples(index=False)] for level in levels
    }
    ids = meta["trial_id"].to_numpy()
    for f in folds:
        parts = {p: f[p] for p in ("train", "val", "test")}
        for p, idx in parts.items():
            if len(idx) == 0:
                fail(f"{f['fold']}: empty {p}")
            if len(set(ids[idx])) != len(idx):
                fail(f"{f['fold']}: repeated trial in {p}")
        for (a, b), level in forbidden.items():
            if set(ids[parts[a]]) & set(ids[parts[b]]):
                fail(f"{f['fold']}: trial shared by {a} and {b}")
            if {keys[level][i] for i in parts[a]} & {keys[level][i] for i in parts[b]}:
                fail(f"{f['fold']}: {level} shared by {a} and {b}")
        used = np.concatenate(list(parts.values()))
        if split == "within" and meta["subject"].iloc[used].nunique() != 1:
            fail(f"{f['fold']}: more than one subject in a within-subject fold")
    tested = np.sort(np.concatenate([f["test"] for f in folds]))
    if not np.array_equal(tested, np.arange(len(meta))):
        fail("every trial must be tested exactly once")


def inner_groups(meta, rows, split):
    """Groups for the inner cross-validation: whole runs (within) or whole participants (loso)."""
    columns = ["subject", "session", "run"] if split == "within" else ["subject"]
    return meta.iloc[rows].groupby(columns).ngroup().to_numpy()


def shuffle_labels(y, meta, rows, rng):
    """Copy of ``y`` with the labels of ``rows`` permuted within each subject and session."""
    out = y.copy()
    for _, block in meta.iloc[rows].assign(row=rows).groupby(["subject", "session"])["row"]:
        block = block.to_numpy()
        out[block] = y[rng.permutation(block)]
    return out
