"""Checks of the phase 2 selection on synthetic data. Synthetic data never enters results/."""

import numpy as np
import pandas as pd
import pytest
from sklearn.covariance import ledoit_wolf_shrinkage

from src.decoding import personalize as P
from src.decoding.core import band_covariances, inner_folds, log_power, outer_folds
from src.decoding.models import lda_fit, make_decoder


def synthetic(condition="agu_trad", signal=0.0, n_groups=10, reps=3, n_ch=12, seed=0, n_words=4, shared=0.0):
    """Noise EEG; ``signal`` adds a 20 Hz rhythm on electrode ``label``; ``shared`` is noise common to a cue group."""
    rng = np.random.default_rng(seed)
    sessions = 3 if condition == "ds_inner" else 1
    rows = []
    for s in range(1, sessions + 1):
        order = rng.permutation(np.arange(n_groups * n_words) % n_words)
        rows += [(s, 1 + 4 * g // len(order), f"s{s}g{g}", r, w) for g, w in enumerate(order) for r in range(reps)]
    meta = pd.DataFrame(rows, columns=["session", "block", "cue_group", "rep", "label"])
    meta["order"] = np.arange(len(meta))
    meta["trial_id"] = [f"t{i}" for i in meta.order]
    meta["word"] = [f"w{w}" for w in meta.label]
    X = rng.standard_normal((len(meta), n_ch, 180)) * 5
    if shared:
        gain = {g: np.exp(shared * rng.standard_normal((n_ch, 1))) for g in meta.cue_group.unique()}
        X *= np.stack([gain[g] for g in meta.cue_group])
    X[np.arange(len(meta)), meta.label] += signal * np.sin(2 * np.pi * 20 * np.arange(180) / 128)
    return band_covariances(X, 128), meta


def run(C, meta, condition="agu_trad", **kw):
    return P.analyse(log_power(C).astype(float), meta, condition, np.arange(4, 12), outer_folds(meta, condition), **kw)


@pytest.mark.parametrize("condition", ["agu_trad", "ds_inner"])
def test_selection_never_sees_test_rows(condition):
    C, meta = synthetic(condition, signal=2.0)
    folds = outer_folds(meta, condition)
    clean = run(C, meta, condition)
    for f, (train, test) in enumerate(folds):
        rng = np.random.default_rng(f)
        bad = C.copy()
        bad[test] *= rng.lognormal(0, 3, bad[test].shape[:1] + (1,) + bad.shape[2:])
        labels = meta.label.to_numpy().copy()
        labels[test] = rng.permutation(labels[test])
        dirty = P.analyse(log_power(bad).astype(float), meta.assign(label=labels), condition, np.arange(4, 12), [folds[f]])[0]
        # seed of the tie-break depends on the fold number, so compare with the same number
        np.testing.assert_array_equal(clean[f]["inner"], dirty["inner"])
        assert P.select(clean[f]["inner"], 12, 0) == P.select(dirty["inner"], 12, 0)
        for a, b in zip(clean[f]["electrodes"], dirty["electrodes"]):
            assert all(np.array_equal(i, j) for i, j in zip(a, b))
        assert not np.array_equal(clean[f]["held"], dirty["held"])


def test_planted_signal_is_found():
    C, meta = synthetic(signal=6.0)
    folds = run(C, meta)
    for arm in ("peak", "stability"):
        assert np.mean([f["held"][f["chosen"][arm]] for f in folds]) > 0.9
        assert all(P.BAND_NAMES[f["chosen"][arm][1]] in ("beta", "broad") for f in folds)
    p, b, k = folds[0]["chosen"]["stability"]
    assert set(folds[0]["pairs"][p]) <= set(folds[0]["electrodes"][p][k][b][:4])


def test_noise_stays_at_chance_after_the_full_selection():
    """Repetitions of a cue share a strong random pattern here, so a split inside a cue group would score high."""
    held, inner = [], []
    for seed in range(24):
        C, meta = synthetic(seed=seed, shared=0.5)
        folds = run(C, meta)
        held.append(np.mean([f["held"][f["chosen"]["peak"]] for f in folds]))
        inner.append(np.mean([f["inner"][:, 0].mean(0)[f["chosen"]["peak"]] for f in folds]))
    assert abs(np.mean(held) - 0.5) < 3 * np.std(held) / np.sqrt(24) + 0.01
    assert abs(np.mean(held) - 0.5) < 0.04
    assert np.mean(inner) > 0.6  # the optimism that the outer folds remove


def test_shuffle_respects_cue_groups():
    C, meta = synthetic(signal=3.0)
    train, test = outer_folds(meta, "agu_trad")[0]
    m = P.shuffle_words(meta, np.random.default_rng(0), train)
    assert (m.groupby("cue_group").label.nunique() == 1).all()
    assert (m.label.to_numpy()[test] == meta.label.to_numpy()[test]).all()
    assert (m.label.to_numpy()[train] != meta.label.to_numpy()[train]).mean() > 0.5
    count = lambda x: x.iloc[train].drop_duplicates("cue_group").label.value_counts().sort_index().tolist()  # noqa: E731
    assert count(m) == count(meta)
    scores = [np.mean([f["held"][f["chosen"]["stability"]] for f in run(C, meta, shuffle=[i])]) for i in range(20)]
    assert abs(np.mean(scores) - 0.5) < 0.08


def test_shift_moves_whole_cues():
    _, meta = synthetic()
    m = P.shift_words(meta, 3)
    assert (m.groupby("cue_group").label.nunique() == 1).all()
    np.testing.assert_array_equal(m.label.to_numpy()[9:], meta.label.to_numpy()[:-9])  # 3 cues of 3 repetitions
    values = P.shift_values(meta)
    assert len(set(values)) == 20 and 0 < min(values) and max(values) < 40


def test_half_and_inner_folds_keep_groups_whole():
    _, meta = synthetic()
    train, test = outer_folds(meta, "agu_trad")[0]
    for a, b in inner_folds(meta, train, "agu_trad"):
        half = P.half_of(meta, a)
        assert set(half) < set(a) and not set(a) & set(b) and not set(a) & set(test)
        assert meta.iloc[half].groupby("cue_group").size().eq(3).all()


def test_fixed_pair_ignores_the_person():
    means = {1: np.array([1.0, 0.5]), 2: np.array([0.4, 0.6]), 3: np.array([0.4, 0.6])}
    assert P.fixed_pair(means, 1) == 1
    assert P.fixed_pair({**means, 1: np.array([0.0, 9.0])}, 1) == 1


@pytest.mark.parametrize("p", [5, 90])
def test_lda_matches_direct_formula(p):
    """The primal and the dual solution against the textbook formula, with scikit-learn's shrinkage value."""
    rng = np.random.default_rng(0)
    y = np.arange(60) % 3
    X = rng.standard_normal((60, p)) @ rng.standard_normal((p, p)) + y[:, None] * 0.3
    W, b = lda_fit(X, y, 3)
    M = np.stack([X[y == c].mean(0) for c in range(3)])
    R = X - M[y]
    sd = np.sqrt((R**2).mean(0))
    a = ledoit_wolf_shrinkage(R / sd, assume_centered=True)
    S = (1 - a) * (R / sd).T @ (R / sd) / 60 + a * np.eye(p)
    w = np.linalg.solve(S, (M / sd).T).T
    s = (X / sd) @ w.T - 0.5 * (w * (M / sd)).sum(1)
    ours = X @ W.T + b
    np.testing.assert_allclose(ours - ours.mean(1, keepdims=True), s - s.mean(1, keepdims=True), atol=1e-6)


@pytest.mark.parametrize("name", ["lda", "logreg", "fbcsp", "riemann"])
def test_decoders(name):
    C, meta = synthetic(signal=4.0, n_groups=12, n_ch=8)
    train, test = outer_folds(meta, "agu_trad")[0]
    y = meta.label.to_numpy()
    p = make_decoder(name).fit(C[train], y[train]).predict_proba(C[test])
    assert p.shape == (len(test), 4)
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
    assert (p.argmax(1) == y[test]).mean() > 0.8
