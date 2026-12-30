"""Outer splits from the fixed analysis plan, and the check that they do not leak."""

import hashlib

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


def other_participant(folds, meta, twins):
    """Size-matched comparison for the twin analysis: {test participant: first training participant not its twin}."""
    subject, out = meta["subject"].to_numpy(), {}
    for f in folds:
        test = int(subject[f["test"][0]])
        if test in twins:
            out[test] = min(int(s) for s in np.unique(subject[f["train"]]) if s != twins[test])
    return out


def remove_participants(folds, meta, removed):
    """The loso folds of the participants in ``removed`` {test: other}, without that other one in train and val."""
    subject = meta["subject"].to_numpy()
    return [
        f | {p: f[p][subject[f[p]] != removed[int(subject[f["test"][0]])]] for p in ("train", "val")}
        for f in folds
        if int(subject[f["test"][0]]) in removed
    ]


def check_folds(folds, meta, split, X=None, removed=None):
    """Raise ValueError if a trial, run, session or subject is on both sides of a boundary that forbids it.

    Also refuses inconsistent or copied trials, repeated fold names, and folds that leave out data. ``X``: the signals,
    to find copies. ``removed`` {test participant: other}: that other one, and nothing else, must be left out.
    """

    def fail(why):
        raise ValueError(f"split integrity: {why}")

    ids = meta["trial_id"].to_numpy()
    if meta["trial_id"].duplicated().any():
        fail("duplicate trial_id in the data")
    named = meta["trial_id"].str.extract(r"^sub-(\d+)_ses-(\d+)_t\d+$")
    if named.isna().any(axis=None) or not np.array_equal(named.astype(int), meta[["subject", "session"]]):
        fail("trial_id contradicts the subject or session column")
    if "trial_in_run" in meta and meta.duplicated(["subject", "session", "run", "trial_in_run"]).any():
        fail("two trials at the same place in a run")
    if X is not None and len({hashlib.sha256(x.tobytes()).digest() for x in X}) != len(meta):
        fail("two trials have identical signals")
    names = [f["fold"] for f in folds]
    if len(set(names)) != len(names):
        fail("two folds have the same name")

    # Units that may not be shared, for each pair of parts.
    if split == "within":
        forbidden = {("train", "test"): "session", ("val", "test"): "session", ("train", "val"): "run"}
    else:
        forbidden = dict.fromkeys([("train", "test"), ("val", "test"), ("train", "val")], "subject")
    levels = ["subject", "session", "run"]
    keys = {
        level: [tuple(r) for r in meta[levels[: levels.index(level) + 1]].itertuples(index=False)] for level in levels
    }
    subject = meta["subject"].to_numpy()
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
        tested = set(subject[f["test"]])
        if len(tested) != 1:
            fail(f"{f['fold']}: more than one test participant")
        available = subject == min(tested) if split == "within" else np.ones(len(meta), dtype=bool)
        if removed is not None:
            available &= subject != removed[int(min(tested))]
        if not np.array_equal(np.sort(np.concatenate(list(parts.values()))), np.flatnonzero(available)):
            fail(f"{f['fold']}: not exactly the trials this split should use")
    expected = np.arange(len(meta)) if removed is None else np.flatnonzero(np.isin(subject, list(removed)))
    if not np.array_equal(np.sort(np.concatenate([f["test"] for f in folds])), expected):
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
