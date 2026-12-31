import numpy as np
import pandas as pd
import pytest

from src.decoding.core import assert_no_leak, band_covariances, inner_folds, log_power, outer_folds


def meta(groups=20, reps=4, words=5):
    n = groups * words
    g = np.repeat(np.arange(n), reps)
    return pd.DataFrame({"trial_id": np.arange(n * reps).astype(str), "cue_group": g, "label": g % words,
                         "order": np.arange(n * reps), "session": 1, "block": 1}).sample(frac=1, random_state=0).reset_index(drop=True)  # fmt: skip


def test_folds_keep_cue_groups_whole_and_cover_everything():
    m = meta()
    seen = []
    for train, test in outer_folds(m, "bcic"):
        assert_no_leak(m, train, test)
        assert m.label.iloc[test].value_counts().nunique() == 1
        seen += list(test)
        for a, b in inner_folds(m, train, "bcic"):
            assert_no_leak(m, a, b)
            assert not set(b) & set(test) and not set(a) & set(test)
    assert sorted(seen) == list(range(len(m)))


def test_leak_is_reported():
    m = meta()
    with pytest.raises(ValueError):
        assert_no_leak(m, np.arange(0, 200), np.arange(200, 400))


def test_band_power_finds_the_right_band_and_scale():
    t = np.arange(320) / 128
    X = np.stack([10 * np.sin(2 * np.pi * 10 * t), np.zeros_like(t) + 5])[None]
    P = np.exp(log_power(band_covariances(X, 128)))[0]
    assert P[2, 0] == pytest.approx(50, rel=0.02)
    assert P[[0, 1, 3, 4], 0].max() < 0.5 and P[:, 1].max() < 1e-6
