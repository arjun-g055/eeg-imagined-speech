"""The replay gives the same predictions as offline processing, and the page starts."""

from pathlib import Path

import json

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from demo import stream, train
from src.preprocessing.events import SFREQ_RAW, bdf_path
from src.preprocessing.loader import WINDOWS, WORDS, CausalFilter, load_trials

APP = Path(stream.__file__).with_name("app.py")
HAVE_DATA = bdf_path(1, 1).exists() and (stream.CHECKPOINTS / "pronounced.pt").exists()


class FakeRecording:
    """Random signal with four trials, one of them without a relax trigger."""

    def __init__(self):
        self.n_samples = 70 * SFREQ_RAW
        self.x = np.random.default_rng(0).normal(scale=20, size=(3, self.n_samples)) + 30_000
        onset = np.array([40_003, 47_001, 54_006, 61_004])
        self.trials = pd.DataFrame({"trial_id": list("abcd"), "label": [2, 0, 3, 1], "onset": onset, "cue": onset + 550,
                                    "action": onset + 1100, "relax": [*(onset[:3] + 3700), np.nan], "rest": onset + 4700})  # fmt: skip

    def read(self, start, stop):
        return self.x[:, start:stop]


def fake_classifier(x):
    p = np.abs(x[0, :4]) + 1e-3
    return p / p.sum()


def run_to_end(replay):
    while not replay.finished:
        replay.advance()
    return pd.DataFrame(replay.history)


def test_stream_equals_offline_on_a_fake_recording():
    source = FakeRecording()
    got = run_to_end(stream.Replay(source, fake_classifier))
    offline = CausalFilter(SFREQ_RAW, 3).process(source.x)
    begin, end = (round(s * 128) for s in WINDOWS["action"])
    for row, onset, label in zip(got.itertuples(), source.trials["onset"], source.trials["label"]):
        k = int(np.round(onset / 8))
        want = fake_classifier(offline[:, k + begin : k + end])
        np.testing.assert_allclose([getattr(row, w) for w in WORDS], want, atol=1e-6)
        assert row.truth == WORDS[label] and row.prediction == WORDS[want.argmax()]
    assert got["running_accuracy"].iloc[-1] == pytest.approx(got["correct"].mean())


def test_phase_and_latency():
    replay = stream.Replay(FakeRecording(), fake_classifier)
    assert replay.now() == ("before the first trial", None)
    seen = []
    while not replay.finished:
        replay.advance()
        seen.append(replay.now())
    assert ("cue on screen", "derecha") in seen and ("rest", "izquierda") in seen
    assert ("action", "abajo") in seen and ("relax", "abajo") not in seen
    assert len(replay.inference_ms) == 4 and min(replay.filter_ms) > 0


def test_inner_demo_waits_for_the_primary_runs(tmp_path):
    names = [f"{m}__{s}__inner__action__eeg" for m in ("bandpower_lr", "eegnet", "eegtcnet") for s in ("within", "loso")]
    (tmp_path / "results/predictions").mkdir(parents=True)
    for name in names:
        assert not train.primary_runs_complete(tmp_path)
        folder = tmp_path / "experiments" / name
        folder.mkdir(parents=True)
        (tmp_path / f"results/predictions/{name}.csv").touch()
        (folder / "splits.json").write_text(json.dumps([{}, {}]))
        (folder / "config.json").write_text(json.dumps({"seeds": [0], "fits": [{}]}))  # one of two fits
        assert not train.primary_runs_complete(tmp_path)
        (folder / "config.json").write_text(json.dumps({"seeds": [0], "fits": [{}, {}]}))
    assert train.primary_runs_complete(tmp_path)


def test_speech_does_not_crash_without_say(monkeypatch):
    stream.spanish_voice.cache_clear()
    monkeypatch.setattr(stream.shutil, "which", lambda name: None)
    stream.speak("arriba")
    stream.spanish_voice.cache_clear()


@pytest.mark.skipif(not HAVE_DATA, reason="needs the raw recording and the demo checkpoint")
def test_stream_equals_offline_on_the_recording():
    classify = stream.Classifier("pronounced")
    replay = stream.Replay(stream.Recording(1, 1, "pronounced"), classify)
    got = run_to_end(replay)
    X, meta, _ = load_trials("causal", "pronounced", [1])
    here = meta["session"] == 1
    offline = np.stack([classify(x) for x in X[here]])
    assert got["trial_id"].tolist() == meta["trial_id"][here].tolist()
    np.testing.assert_allclose(got[list(WORDS)], offline, atol=1e-3)
    assert got["prediction"].tolist() == [WORDS[i] for i in offline.argmax(1)]
    assert got["correct"].sum() == classify.info["held_out_correct"]


@pytest.mark.skipif(not HAVE_DATA, reason="needs the raw recording and the demo checkpoint")
def test_page_starts_and_plays():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    assert "Not live EEG" in app.warning[0].value and "not a medical device" in app.warning[0].value
    before = app.session_state["replay"].position
    app.toggle(key="play").set_value(True).run()
    app.session_state["clock"] -= 2  # as if two seconds had passed
    app.run()
    assert not app.exception
    assert app.session_state["replay"].position - before >= 2 * SFREQ_RAW
