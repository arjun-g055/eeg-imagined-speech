import json

import numpy as np
import pandas as pd
import pytest

from src.decoding.core import BANDS
from src.evidence.accumulate import Accumulator, fit, posterior_paths, stop_counts
from src.evidence.run import decide, ece_brier, make_sequences, nested, subject_table
from src.evidence.simulate import draw

NEUTRAL = {"slope": 1.0, "bias": [0, 0], "prior": [0.5, 0.5], "discount": 1.0, "threshold": 0.9, "maximum": 3}


def feed(acc, sequence):
    for p in sequence:
        state = acc.update(p)
        if acc.done:
            return state
    return state


def test_two_classes_match_walds_test():
    s = feed(Accumulator(NEUTRAL), [[0.2, 0.8], [0.3, 0.7]])
    odds = (0.8 / 0.2) * (0.7 / 0.3)
    assert s.posterior[1] == pytest.approx(odds / (1 + odds))
    assert (s.decision, s.reason, s.count) == (1, "threshold", 2)


def test_rules_ties_and_abstention():
    weak = [[0.45, 0.55], [0.6, 0.4], [0.5, 0.5]]
    assert feed(Accumulator(NEUTRAL, "single"), weak).decision == 1
    assert feed(Accumulator(NEUTRAL, "fixed"), weak).decision == 0
    assert feed(Accumulator(NEUTRAL), weak).decision is None
    assert feed(Accumulator(NEUTRAL), weak).reason == "abstained at maximum"
    assert feed(Accumulator(NEUTRAL, abstain=False), weak).decision == 0
    votes = [[0.01, 0.99], [0.6, 0.4], [0.6, 0.4]]
    assert feed(Accumulator(NEUTRAL, "majority"), votes).decision == 0  # two weak votes win
    assert feed(Accumulator(NEUTRAL, "fixed"), votes).decision == 1  # the strong one wins
    tie = NEUTRAL | {"maximum": 2}
    assert feed(Accumulator(tie, "majority"), votes).decision == 1  # 1-1: highest posterior


def test_three_classes_reset_json_and_bad_input():
    P = np.random.default_rng(0).dirichlet([1, 1, 1], (60, 5))
    params = fit(P, np.arange(60) % 3, np.arange(60) // 3 % 4)
    acc = Accumulator(json.loads(json.dumps(params)), "fixed")
    paths = posterior_paths(P, params)
    for sequence, path in zip(P[:5], paths):
        acc.reset()
        for t, p in enumerate(sequence):  # the state after t observations never depends on later ones
            np.testing.assert_allclose(acc.update(p).posterior, path[t])
    with pytest.raises(RuntimeError):
        acc.update(P[0, 0])
    acc.reset()
    for bad in ([0.5, 0.5], [np.nan, 0.5, 0.5], [0.9, 0.9, 0.9], [-0.1, 0.6, 0.5]):
        with pytest.raises(ValueError):
            acc.update(bad)


def test_streaming_and_vectorised_stops_agree():
    P, y = draw(np.random.default_rng(1), 80, 6, 0.8, 0.2)
    params, arms = decide(P, y, np.arange(80) // 2 % 4, P)
    best = posterior_paths(P, params).max(-1)
    np.testing.assert_array_equal(arms["adaptive"][0], stop_counts(best, params["threshold"]))
    assert (arms["adaptive"][1] >= 0).all()
    assert abs(arms["adaptive"][0].mean() - 3.5) < 0.6


def test_known_truth_simulated():
    rng = np.random.default_rng(2)
    gain, fold = [], np.arange(400) // 2 % 4
    for _ in range(10):
        (Po, yo), (P, y) = draw(rng, 400, 20, 0.8, 0), draw(rng, 400, 20, 0.8, 0)
        _, arms = decide(Po, yo, fold, P)
        d = pd.concat([pd.DataFrame({"subject": 0, "fold": 0, "y": y, "arm": a, "count": n, "decision": k})
                       for a, (n, k) in arms.items()])  # fmt: skip
        t = subject_table(d, lambda n: (n, n)).set_index("arm")
        assert t.loc["fixed_matched", "mean_count"] == pytest.approx(t.loc["adaptive", "mean_count"])
        gain.append(t.loc["adaptive_matched", "score"] - t.loc["fixed_matched", "score"])
    assert np.mean(gain) > 0.02
    # correlated: the plain sum is too sure; one constant factor for all counts removes most of that, not all
    (Po, yo), (P, y) = draw(rng, 2000, 20, 0.8, 0.3), draw(rng, 2000, 20, 0.8, 0.3)
    params = fit(Po, yo, np.arange(2000) // 2 % 4)
    ece = [ece_brier(posterior_paths(P, params | {"discount": d})[:, -1, 1], y, np.zeros(2000, int), 2)["ece"]
           for d in (1.0, params["discount"])]  # fmt: skip
    assert params["discount"] < 0.5 and ece[0] > 0.15 and ece[1] < 0.5 * ece[0]
    # no signal: chance, and each wrong output is counted
    (Po, yo), (P, y) = draw(rng, 2000, 4, 0, 0), draw(rng, 2000, 4, 0, 0)
    n, k = decide(Po, yo, np.arange(2000) // 2 % 4, P)[1]["adaptive"]
    assert abs((k == y).mean() - 0.5) < 0.04


class Mean:
    """Stand-in decoder with learned state, so that a leak would change its output."""

    def fit(self, C, y):
        x = np.log(C[:, 0, 0, 0])
        self.m = x[y == 0].mean(), x[y == 1].mean()
        return self

    def predict_proba(self, C):
        s = (np.log(C[:, 0, 0, 0]) - np.mean(self.m)) * (self.m[1] - self.m[0])
        p = 1 / (1 + np.exp(-s))
        return np.stack([1 - p, p], 1)


def recording(condition, seed=0):
    reps = 3 if condition == "agu_trad" else 1
    n = 40 * reps * 2
    g = np.arange(n) // reps
    meta = pd.DataFrame({"trial_id": np.arange(n).astype(str), "cue_group": g, "rep": np.arange(n) % reps, "order": np.arange(n),
                         "label": g % 4, "session": 1 + g // 27, "block": 1 + g // 5 % 5})  # fmt: skip
    X = np.random.default_rng(seed).normal(size=(n, 2, 320)) * (1 + 0.3 * (meta.label.to_numpy() % 2))[:, None, None]
    return X, meta


@pytest.mark.parametrize("condition", ["agu_trad", "ds_inner"])
def test_test_rows_never_change_calibration_discount_or_threshold(condition):
    X, meta = recording(condition)
    config = [{"words": [0, 1], "band": "broad", "channels": ["a", "b"], "decoder": "x", "ch_names": ["a", "b"]}] * (5 if condition == "agu_trad" else 3)

    def params(X, meta, k):
        C, row, seqs, _ = make_sequences(condition, X, meta)
        (P, y, fold), test = list(nested(meta, condition, config, C, row, seqs, lambda _: Mean()))[k]
        return fit(P, y, fold), {r for r in row[seqs[np.isin(seqs[:, 0], test[2])]].ravel()}

    for k in (0, 2):
        before, test_rows = params(X, meta, k)
        assert len(test_rows) > 5
        broken = X.copy()
        broken[list(test_rows)] *= 50
        assert params(broken, meta, k)[0] == before
        train_row = next(i for i in range(len(X)) if i not in test_rows and meta.label[i] < 2)
        broken[train_row] *= 50
        assert params(broken, meta, k)[0] != before  # the check can fail


def test_sequences_are_whole_cue_groups_in_order():
    X, meta = recording("agu_trad")
    meta = meta.sample(frac=1, random_state=0).iloc[1:].reset_index(drop=True)  # one group is now incomplete
    _, _, seqs, left_out = make_sequences("agu_trad", X[1:], meta)
    assert left_out == 1 and seqs.shape == (79, 3)
    assert (meta.rep.to_numpy()[seqs] == [0, 1, 2]).all()
    assert (np.ptp(meta.cue_group.to_numpy()[seqs], axis=1) == 0).all()
    assert make_sequences("ds_inner", X[:4], meta[:4])[2].shape == (4, 7)
    assert list(BANDS)[-1] == "broad"
