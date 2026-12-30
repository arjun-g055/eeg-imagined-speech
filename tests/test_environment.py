"""Toolchain smoke tests: each library does a small piece of real work, offline, on synthetic data.

Passing means the environment works. It says nothing about imagined-speech decoding.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import pytest
import torch

SFREQ = 128.0
CH_NAMES = ["C3", "Cz", "C4", "P3", "Pz", "P4"]


def _raw(seconds=60, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SFREQ)) / SFREQ
    data = 1e-6 * (10 * np.sin(2 * np.pi * 10 * t) + rng.normal(size=(len(CH_NAMES), t.size)))
    info = mne.create_info(CH_NAMES, SFREQ, "eeg")
    return mne.io.RawArray(data, info, verbose="error").set_montage("colin27_1020")


def test_mne_filter_and_psd_find_the_10_hz_peak():
    psd = _raw().filter(1, 40, verbose="error").compute_psd(fmin=2, fmax=40, verbose="error")
    assert psd.freqs[psd.get_data().mean(0).argmax()] == pytest.approx(10, abs=0.5)


def test_mne_bids_round_trip(tmp_path):
    from mne_bids import BIDSPath, read_raw_bids, write_raw_bids

    raw = _raw()
    raw.info["line_freq"] = 60
    raw.set_annotations(mne.Annotations([5, 10], [1, 1], ["a", "b"]))
    path = BIDSPath(subject="01", task="test", datatype="eeg", root=tmp_path)
    write_raw_bids(raw, path, allow_preload=True, format="BrainVision", verbose="error")
    back = read_raw_bids(path, verbose="error")
    assert back.ch_names == CH_NAMES
    np.testing.assert_allclose(back.get_data(), raw.get_data(), atol=1e-7)


def test_scipy_filter_removes_line_noise():
    from scipy.signal import butter, sosfiltfilt

    t = np.arange(0, 10, 1 / 500)
    slow, line = np.sin(2 * np.pi * 10 * t), np.sin(2 * np.pi * 60 * t)
    out = sosfiltfilt(butter(4, 30, fs=500, output="sos"), slow + line)
    assert np.std(out[500:-500] - slow[500:-500]) < 0.05


def test_neurokit2_counts_heartbeats():
    import neurokit2 as nk

    ecg = nk.ecg_simulate(duration=30, sampling_rate=250, heart_rate=60, random_state=1)
    _, info = nk.ecg_peaks(ecg, sampling_rate=250)
    assert 27 <= len(info["ECG_R_Peaks"]) <= 33


def test_sklearn_grouped_cv_keeps_subjects_apart():
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import LeaveOneGroupOut, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(0)
    y, groups = np.tile([0, 1], 60), np.repeat(np.arange(6), 20)
    X = rng.normal(size=(120, 4)) + 2 * y[:, None]
    for train, test in LeaveOneGroupOut().split(X, y, groups):
        assert not set(groups[train]) & set(groups[test])
    model = make_pipeline(StandardScaler(), LogisticRegression())
    assert cross_val_score(model, X, y, groups=groups, cv=LeaveOneGroupOut()).mean() > 0.9


def test_pandas_seaborn_matplotlib_write_a_figure(tmp_path):
    import seaborn as sns

    df = pd.DataFrame({"subject": list("aabb"), "score": [0.4, 0.5, 0.6, 0.7]})
    assert df.groupby("subject")["score"].mean()["b"] == pytest.approx(0.65)
    fig, ax = plt.subplots()
    sns.stripplot(df, x="subject", y="score", ax=ax)
    fig.savefig(tmp_path / "f.png")
    plt.close(fig)
    assert (tmp_path / "f.png").stat().st_size > 1000


def test_torchaudio_matches_torch():
    # braindecode depends on torchaudio; a binary mismatch with torch shows up here.
    import torchaudio.functional as F

    assert F.lowpass_biquad(torch.randn(1, 1000), 250, 40).isfinite().all()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no Apple MPS device")
def test_mps_matches_cpu():
    a = torch.randn(256, 256, generator=torch.Generator().manual_seed(0))
    out = a.to("mps") @ a.to("mps")
    assert out.device.type == "mps"
    torch.testing.assert_close(out.cpu(), a @ a, rtol=1e-3, atol=1e-3)


def test_braindecode_learns_a_separable_problem():
    from braindecode import EEGClassifier
    from braindecode.models import EEGNet

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    t = np.arange(256) / SFREQ
    y = np.tile([0, 1], 64).astype("int64")
    X = rng.normal(size=(128, 6, 256)).astype("float32")
    X[y == 1, :3] += 2 * np.sin(2 * np.pi * 10 * t).astype("float32")
    clf = EEGClassifier(
        EEGNet(n_chans=6, n_outputs=2, n_times=256),
        optimizer=torch.optim.AdamW,
        optimizer__lr=0.01,
        batch_size=32,
        max_epochs=15,
        train_split=None,
        device=device,
        classes=[0, 1],
        verbose=0,
    ).fit(X[:96], y[:96])
    assert next(clf.module_.parameters()).device.type == device
    assert clf.score(X[96:], y[96:]) > 0.8


def test_moabb_cross_subject_evaluation(tmp_path):
    from moabb.datasets.fake import FakeDataset
    from moabb.evaluations import CrossSubjectEvaluation
    from moabb.paradigms import LeftRightImagery
    from pyriemann.classification import MDM
    from pyriemann.estimation import Covariances
    from sklearn.pipeline import make_pipeline

    dataset = FakeDataset(["left_hand", "right_hand"], n_subjects=3, n_sessions=1, n_runs=1, paradigm="imagery")
    results = CrossSubjectEvaluation(
        paradigm=LeftRightImagery(), datasets=[dataset], overwrite=True, hdf5_path=str(tmp_path)
    ).process({"cov+mdm": make_pipeline(Covariances("oas"), MDM())})
    assert results["subject"].nunique() == 3
    assert results["score"].between(0, 1).all()


def test_streamlit_app_reacts_to_input():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string("import streamlit as st\nst.write(st.slider('n', 0, 10, 2) * 2)").run()
    app.slider[0].set_value(5).run()
    assert not app.exception
    assert app.markdown[0].value.strip("`") == "10"
