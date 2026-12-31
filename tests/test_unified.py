"""The phase 2 loader: shapes, metadata, window limits, filters, cue groups. Data tests skip when the files are absent."""

import numpy as np
import pandas as pd
import pytest

from src.decoding.core import assert_no_leak, inner_folds, outer_folds
from src.preprocessing import cue_groups as links
from src.preprocessing import unified
from src.preprocessing.unified import SUBJECTS, load

SHAPES = {"ds_inner": (None, 128, 320), "bcic": (400, 64, 398), "agu_trad": (120, 22, 180), "agu_game": (120, 22, 180)}
TABLE = links.OUT


def get(condition, subject, *args):
    try:
        return load(condition, subject, *args)
    except FileNotFoundError as error:
        pytest.skip(str(error))


@pytest.mark.parametrize("condition", SHAPES)
def test_shapes_and_metadata(condition):
    for subject in (SUBJECTS[condition][0], SUBJECTS[condition][-1]):
        X, meta, info = get(condition, subject)
        assert X.shape[1:] == SHAPES[condition][1:] and len(X) == len(meta) == (SHAPES[condition][0] or len(meta))
        assert X.dtype == np.float32 and np.isfinite(X).all() and 3 < np.median(X.std(-1)) < 40  # microvolts
        assert list(meta.columns) == unified.COLUMNS and meta.trial_id.is_unique and (meta.subject == subject).all()
        assert [unified.WORDS[condition][k] for k in meta.label] == list(meta.word)
        assert meta.label.value_counts().nunique() == 1  # balanced
        assert len(info["ch_names"]) == X.shape[1] and len(info["times"]) == X.shape[2]
        assert info["positions"].shape == (X.shape[1], 3) and np.linalg.norm(info["positions"], axis=1).max() < 0.15
        assert len(info["fixed8"]) == 8
        for key in ("fixed8", "frontal", "temporal"):
            assert info[key] and set(info[key]) <= set(info["ch_names"])


@pytest.mark.parametrize("condition", SHAPES)
def test_windows_stay_inside_their_limits(condition):
    start, stop = {"ds_inner": (1.0, 3.5), "bcic": (0, 795 / 256)}.get(condition, (0, 1.4))
    t = get(condition, 1)[2]["times"]
    assert t[0] >= start and t[-1] < stop
    X, _, info = load(condition, 1, (1.1, 1.3))
    full, _, whole = load(condition, 1)
    inside = (whole["times"] >= 1.1) & (whole["times"] < 1.3)
    assert np.array_equal(X, full[..., inside]) and np.array_equal(info["times"], whole["times"][inside])
    if condition != "ds_inner":
        with pytest.raises(ValueError):
            load(condition, 1, (0, 5))


def test_control_windows():
    assert get("ds_inner", 1, "control")[2]["times"][-1] < 0.5
    X, meta, info = get("agu_trad", 1, "control")
    assert info["times"][-1] < -5.6
    first = X[(meta.rep == 0).to_numpy()]
    for rep in (1, 2):  # the same rest, before the same cue; the event times are not on the 128 Hz grid
        same = X[(meta.rep == rep).to_numpy()]
        assert np.median([np.corrcoef(a.ravel(), b.ravel())[0, 1] for a, b in zip(first, same)]) > 0.9
    assert get("agu_game", 1, "control")[2]["times"][-1] < -1.4
    assert load("ds_inner", 1, "eog")[0].shape[1] == 4 and load("ds_inner", 1, "emg")[0].shape[1] == 2
    for bad in (("bcic", 1, "control"), ("agu_game", 1, "eog"), ("bcic", 16), ("other", 1)):
        with pytest.raises(ValueError):
            load(*bad)


def test_bcic_epochs_are_filtered_alone():
    X = np.random.default_rng(0).normal(size=(3, 2, 795)) + 500
    changed = X.copy()
    changed[1] += 1e4
    a, b = unified._filter_bcic(X), unified._filter_bcic(changed)
    assert np.array_equal(a[[0, 2]], b[[0, 2]]) and np.allclose(a[1], b[1], atol=1e-6)  # the DC level does not matter
    t = np.arange(795) / 256
    gain = [unified._filter_bcic(np.sin(2 * np.pi * f * t)[None])[0, 80:-80].std() * 2**0.5 for f in (10, 60)]
    assert gain[0] == pytest.approx(1, abs=0.02) and gain[1] < 0.03  # -30 dB at the mains frequency


def test_agu_filter_does_not_look_ahead():
    d = np.random.default_rng(0).normal(size=(2, 4000))
    later = d.copy()
    later[:, 3000:] += 1000  # the spoken word
    a, b = unified.filter_agu(d, 500.0), unified.filter_agu(later, 500.0)
    assert np.array_equal(a[:, :3000], b[:, :3000]) and not np.allclose(a[:, 3000:], b[:, 3000:])


def simulated_cues():
    """Two words, 3 cues each, 4 repetitions; slow drift on 64 channels; epochs are then shuffled."""
    rng = np.random.default_rng(1)
    n_cue, starts, where, word = 6, [], [], []
    t0 = 0
    for cue in range(n_cue):
        t0 += 1500
        for rep in range(4):
            starts.append(t0)
            where.append((cue, rep))
            word.append("ab"[cue % 2])
            t0 += int(rng.choice([740, 780, 805, 815]))
    drift = np.cumsum(rng.normal(size=(64, t0 + 2000)), 1) * 3
    raw = np.round((drift + rng.normal(size=drift.shape)) / 0.02) * 0.02
    p = rng.permutation(len(starts))
    X = np.stack([raw[:, starts[k] : starts[k] + links.T] for k in p])
    t = pd.DataFrame(dict(run=0, official_split="train", word=np.array(word)[p], step=0.02))
    return X, t, np.array(where)[p]


def test_links_find_the_cues_of_a_simulation():
    X, t, where = simulated_cues()
    found, m = links.solve(X, t)
    assert (where[m.i, 0] == where[m.j, 0]).all() and (where[m.i, 1] + 1 == where[m.j, 1]).all()
    assert (found.evidence == "exact").any() and (found.evidence == "inferred").any()
    truth = pd.Series(where[:, 0])
    assert (truth.groupby(found.cue_group).nunique() >= 1).all()
    assert (found.cue_group.groupby(truth).nunique() == 1).all()  # no true cue is divided
    clear = found[~found.merged]
    assert (clear.position.to_numpy() == where[clear.epoch, 1]).all()


@pytest.mark.skipif(not TABLE.exists(), reason="cue group table is absent")
def test_saved_cue_groups():
    g = pd.read_csv(TABLE)
    assert g.groupby("subject").epoch.apply(lambda e: list(e) == list(range(400))).all()
    c = g.groupby(["subject", "chain"])
    assert (c.word.nunique() == 1).all() and (c.size() <= 4).all() and (c.cue_group.nunique() == 1).all()
    assert (g.groupby(["subject", "cue_group"]).word.nunique() == 1).all()
    assert (g.groupby(["subject", "word"]).chain.nunique() == 20).all()
    assert not g.duplicated(["subject", "cue_group", "rep"]).any()


@pytest.mark.parametrize("condition", SHAPES)
def test_folds_never_divide_a_cue_group(condition):
    for subject in SUBJECTS[condition]:
        meta = get(condition, subject)[1]
        folds = outer_folds(meta, condition)
        assert sorted(np.concatenate([test for _, test in folds])) == list(range(len(meta)))
        for train, test in folds:
            assert_no_leak(meta, train, test)
            assert set(meta.label.iloc[test]) == set(meta.label)
            for a, b in inner_folds(meta, train, condition):
                assert_no_leak(meta, a, b)
                assert not set(test) & (set(a) | set(b))


def test_no_raw_sample_is_on_both_sides_of_a_bcic_fold():
    """Independent of the table: search the raw epochs of one participant for shared samples across the folds."""
    meta = get("bcic", 1)[1]
    X, t, _ = links.read_epochs(1)
    m = links.exact_matches(X, t.step.to_numpy())
    m = m[m.err <= 1.01]
    assert len(m) == 199
    for train, _ in outer_folds(meta, "bcic"):
        inside = np.isin(np.arange(400), train)
        assert (inside[m.i] == inside[m.j]).all()
