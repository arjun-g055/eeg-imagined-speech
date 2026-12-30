"""Data pipeline tests. Synthetic tests always run; tests on real files skip when data/derived is absent."""

import io
import pickle

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import build, events, loader

SFREQ = events.SFREQ_RAW


# ---- synthetic ----


def test_causal_filter_in_chunks_equals_one_pass():
    rng = np.random.default_rng(0)
    x = 20_000 + rng.standard_normal((3, 10 * SFREQ)).cumsum(1)
    whole = loader.CausalFilter(SFREQ, 3).process(x)
    stream = loader.CausalFilter(SFREQ, 3)
    cuts = np.sort(rng.choice(x.shape[1], 40, replace=False))
    parts = np.concatenate([stream.process(c) for c in np.split(x, cuts, axis=1)], axis=1)
    assert whole.shape == (3, 1280)
    np.testing.assert_array_equal(parts, whole)


def test_causal_filter_ignores_the_future():
    x = np.random.default_rng(1).standard_normal((1, 4 * SFREQ))
    y = x.copy()
    y[:, 2 * SFREQ :] = 1000
    a, b = (loader.CausalFilter(SFREQ, 1).process(v) for v in (x, y))
    np.testing.assert_array_equal(a[:, :256], b[:, :256])
    assert not np.allclose(a[:, 256:], b[:, 256:])


@pytest.mark.parametrize("hz, low_db, high_db", [(1, -3, 0.1), (10, -0.5, 0.1), (30, -0.5, 0.1), (50, -300, -60),
                                                 (68, -300, -59), (100, -300, -59), (150, -300, -59)])  # fmt: skip
def test_causal_filter_gain_measured_after_decimation(hz, low_db, high_db):
    """Aliases would appear in the decimated output, so the gain is measured there."""
    t = np.arange(60 * SFREQ) / SFREQ
    y = loader.CausalFilter(SFREQ, 1).process(np.sin(2 * np.pi * hz * t)[None])[0, 40 * 128 :]
    gain = 20 * np.log10(y.std() * np.sqrt(2))
    assert low_db <= gain <= high_db


@pytest.mark.parametrize("config", ["model", "causal", "broad"])
def test_epoch_timing(config):
    """The value stored at time t is the recording's value at onset + t."""
    grid = 8 if config == "causal" else 1
    ramp = np.arange(0, 60 * SFREQ, grid, dtype=float)[None]
    onsets = np.array([10_000, 20_003, 30_005])
    sfreq = build.SFREQ[config]
    x, times = build.epoch(ramp, 1 if grid == 8 else SFREQ // sfreq, grid, onsets, sfreq)
    assert times[0] == -1.0 and times[-1] == pytest.approx(4.5 - 1 / sfreq) and len(times) == 5.5 * sfreq
    error = x[:, 0] - (onsets[:, None] + times * SFREQ)
    assert np.abs(error).max() <= grid / 2


def test_trials_from_triggers():
    s = SFREQ
    codes = [(0, 65536), (s, 15), (s + 20, 21)]
    for k, cue in enumerate((33, 31)):
        t = (3 + 7 * k) * s
        codes += [(t, 42), (t + 563, cue), (t + 1127, 44), (t + 3738, 45), (t + 4813, 46)]
    codes += [(17 * s, 16), (18 * s, 15), (18 * s + 20, 22), (20 * s + 563, 34), (20 * s + 1127, 44)]
    trials = events.trials_from_triggers(np.array([(a, 0, b) for a, b in codes]))
    assert trials["label"].tolist() == [2, 0, 3]
    assert trials["run"].tolist() == [1, 1, 2] and trials["trial_in_run"].tolist() == [1, 2, 1]
    assert trials["condition"].tolist() == [0, 0, 1]
    assert trials["onset"].tolist()[:2] == [3 * s, 10 * s]
    assert np.isnan(trials["onset"][2]) and np.isnan(trials["relax"][2])  # not taken from the previous trial


def test_words_and_label_codes():
    assert loader.WORDS == ("arriba", "abajo", "derecha", "izquierda")
    assert events.CUES == (31, 32, 33, 34)  # up, down, right, left


def test_unpickler_accepts_numpy_and_refuses_anything_else(tmp_path):
    good, bad = tmp_path / "good", tmp_path / "bad"
    # written with the module names of the NumPy version that the authors used
    good.write_bytes(pickle.dumps(np.arange(4), protocol=2).replace(b"numpy._core", b"numpy.core"))
    np.testing.assert_array_equal(events.restricted_load(good), np.arange(4))
    bad.write_bytes(pickle.dumps(io.StringIO))
    with pytest.raises(pickle.UnpicklingError, match="refused"):
        events.restricted_load(bad)


def test_montages_are_nested_and_unique():
    sizes = sorted(loader.MONTAGES)
    assert sizes == [8, 16, 32, 64, 128]
    for n in sizes:
        assert len(set(loader.MONTAGES[n])) == len(loader.MONTAGES[n]) == n
    for small, large in zip(sizes, sizes[1:]):
        assert set(loader.MONTAGES[small]) < set(loader.MONTAGES[large])


def test_sites_are_the_nearest_biosemi_electrodes():
    import mne

    def unit(name):
        pos = mne.channels.make_standard_montage(name).get_positions()["ch_pos"]
        return list(pos), np.array([p / np.linalg.norm(p) for p in pos.values()])

    (sites, a), (electrodes, b) = unit("biosemi64"), unit("biosemi128")
    nearest = {s: electrodes[i] for s, i in zip(sites, (a @ b.T).argmax(1))}
    assert loader.SITES == nearest


# ---- real files ----

needs_data = pytest.mark.skipif(not (loader.DERIVED / "events.csv").exists(), reason="data/derived is absent")


@pytest.fixture(scope="module", params=["model", "causal", "broad"])
def config(request):
    return request.param


@needs_data
def test_trials_and_arrays_line_up(config):
    meta = pd.read_csv(loader.DERIVED / config / "trials.csv")
    assert list(meta.columns) == build.COLUMNS
    assert meta["trial_id"].is_unique
    assert (meta["word"] == meta["label"].map(dict(enumerate(loader.WORDS)))).all()
    assert meta.notna().all().all()
    ids = []
    for file in sorted((loader.DERIVED / config).glob("*.npz")):
        with np.load(file) as z:  # reads only the small arrays
            ids += z["trial_id"].tolist()
            assert z["ch_names"].tolist() == loader.EEG_CHANNELS and z["exg_names"].tolist() == loader.EXG_CHANNELS
            assert z["sfreq"] == build.SFREQ[config]
    assert ids == meta["trial_id"].tolist()


@needs_data
def test_load_trials(config):
    x, meta, info = loader.load_trials(config, "pronounced", [1], "action", ["EXG7", "A1", "EXG3"])
    assert x.dtype == np.float32 and x.shape == (len(meta), 3, 2.5 * info["sfreq"])
    assert np.isfinite(x).all()
    assert info["times"][0] == 1.0 and info["times"][-1] < 3.5
    assert (meta["condition"] == "pronounced").all() and meta.index.tolist() == list(range(len(meta)))
    for i, name in enumerate(["EXG7", "A1", "EXG3"]):
        alone, _, _ = loader.load_trials(config, "pronounced", [1], "action", [name])
        np.testing.assert_array_equal(alone[:, 0], x[:, i])


@needs_data
def test_classes_are_balanced_in_every_session_and_condition():
    meta = pd.read_csv(loader.DERIVED / "model/trials.csv")
    counts = meta.groupby(["subject", "session", "condition"])["label"].value_counts().unstack()
    assert (counts.nunique(axis=1) == 1).all()


def test_eye_signs_and_twins_cover_the_participants():
    for signs in (loader.HEOG_SIGN, loader.VEOG_SIGN):
        assert sorted(signs) == list(range(1, 11)) and set(signs.values()) == {1, -1}
    assert all(loader.TWINS[loader.TWINS[s]] == s for s in loader.TWINS)


@needs_data
def test_twins_are_exactly_the_participants_with_repeated_word_orders():
    meta = pd.read_csv(loader.DERIVED / "model/trials.csv")
    orders = meta.groupby(["subject", "session", "run"])["label"].agg(lambda x: "".join(map(str, x))).reset_index()
    pairs = orders.merge(orders, on="label").query("subject_x < subject_y")
    assert set(zip(pairs["subject_x"], pairs["subject_y"])) == {(4, 6), (5, 9)}
    within = orders.groupby("subject")["label"].nunique()
    assert (within == 15).all()


@needs_data
def test_causal_config_equals_streaming_the_recording():
    """First minutes of one recording, fed in 100 ms chunks, against the stored `causal` trials."""
    import mne

    path = events.bdf_path(1, 3)
    table = pd.read_csv(loader.DERIVED / "events.csv")
    table = table[(table["subject"] == 1) & (table["session"] == 3)].head(5)
    if table.empty or not path.exists():
        pytest.skip("sub-01 ses-03 is absent")
    raw = mne.io.read_raw_bdf(path, verbose="error").crop(0, 80)
    raw.pick(["A1", "D32", "EXG1", "EXG2"]).load_data(verbose="error").set_eeg_reference(
        ["EXG1", "EXG2"], verbose="error"
    )
    data = raw.pick(["A1", "D32"]).get_data(units="uV")
    stream = loader.CausalFilter(SFREQ, 2)
    out = np.concatenate([stream.process(data[:, i : i + 102]) for i in range(0, data.shape[1], 102)], axis=1)
    got, _ = build.epoch(out, 1, 8, table["onset"].to_numpy(), 128)
    want, _, _ = loader.load_trials("causal", None, [1], (-1.0, 4.5), ["A1", "D32"])
    meta = pd.read_csv(loader.DERIVED / "causal/trials.csv").query("subject == 1").reset_index(drop=True)
    rows = meta.index[meta["trial_id"].isin(table["trial_id"])]
    np.testing.assert_allclose(got, want[rows], rtol=0, atol=1e-3)
