"""Schedules hide the word from the cue, only EEG and only past trials reach the decoder, and all is a simulation."""

import json

import numpy as np
import pytest

from src.neurofeedback.decoder import FeedbackDecoder, UpdateRule, eeg_only
from src.neurofeedback.schedule import GO, check_balance, make_schedule
from src.neurofeedback.session import Config, Session, Synthetic, make_session

WORDS = ("avanzar", "retroceder")


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("words", [WORDS, ("a", "b", "c")])
def test_a_symbol_does_not_predict_the_word(seed, words):
    s = make_schedule(seed, words, cycles=2)
    assert check_balance(s) == {"symbol": pytest.approx(0), "delay_s": pytest.approx(0)}
    assert s["go"].nunique() == 1 and s["go"].iloc[0] == GO
    blocks = s.drop_duplicates("block")["mapping"].tolist()
    assert all(a != b for a, b in zip(blocks, blocks[1:]))  # a new mapping in each block
    test = s["phase"] == "test"
    assert not set(s.loc[test, "symbol"]) & set(s.loc[~test, "symbol"])  # held-out cue mappings
    counts = s.groupby(["block", "kind", "word"]).size().unstack()
    assert (counts.nunique(axis=1) == 1).all()  # each block has the same number of trials for each word
    cue_only = s[s["kind"] == "cue_only"]
    delays = cue_only.groupby(["block", "word"])["delay_s"].apply(lambda d: tuple(sorted(d))).unstack()
    assert (delays.nunique(axis=1) == 1).all()


def test_schedule_depends_on_the_seed_only():
    assert make_schedule(3, WORDS).equals(make_schedule(3, WORDS))
    assert not make_schedule(3, WORDS).equals(make_schedule(4, WORDS))
    for bad in (dict(words=("a", "a")), dict(imagery_s=0.5), dict(trials_per_word=5)):
        with pytest.raises(ValueError):
            make_schedule(**{"seed": 1, "words": WORDS} | bad)


def test_eye_and_muscle_channels_never_enter_the_decoder():
    names, types = Synthetic.ch_names, Synthetic.ch_types
    assert [names[i] for i in eeg_only(names, types)] == names[:8]
    for wanted in (["Cz", "HEOG"], ["EMG1"], ["unknown"], []):
        with pytest.raises(ValueError):
            FeedbackDecoder(names, types, 128, WORDS, channels=wanted)
    with pytest.raises(ValueError):  # a wrong type does not help: the name is checked also
        FeedbackDecoder(names, ["eeg"] * 12, 128, WORDS, channels=["VEOG"])
    assert len(eeg_only(names, ["eeg"] * 12)) == 8

    rng = np.random.default_rng(0)
    trials = [(i, rng.normal(size=(12, 384)), WORDS[i % 2]) for i in range(12)]

    def result(spoil):
        d = FeedbackDecoder(names, types, 128, WORDS)
        for i, x, w in trials:
            x = x.copy()
            x[8:] = x[8:] + spoil * (1 + 50 * (w == WORDS[0]))
            d.learn(i, x, w, "calibration")
        return d.windows(12, trials[0][1])

    np.testing.assert_array_equal(result(0), result(1000))


def test_updates_use_only_past_labelled_trials():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(12, 384))
    d = FeedbackDecoder(Synthetic.ch_names, Synthetic.ch_types, 128, WORDS, UpdateRule("adaptive", every=4))
    assert d.windows(0, x) is None
    for i in range(8):
        d.learn(i, rng.normal(size=(12, 384)), WORDS[i % 2], "calibration")
    before = d.windows(8, x)
    with pytest.raises(ValueError, match="already learned"):
        d.windows(7, x)
    with pytest.raises(ValueError, match="time order"):
        d.learn(7, x, WORDS[0], "training")
    with pytest.raises(ValueError, match="test trials"):
        d.learn(9, x, WORDS[0], "test")
    np.testing.assert_array_equal(before, d.windows(8, x))
    updated = [d.learn(8 + i, rng.normal(size=(12, 384)), WORDS[i % 2], "training") for i in range(4)]
    assert updated == [False, False, False, True]

    static = FeedbackDecoder(Synthetic.ch_names, Synthetic.ch_types, 128, WORDS)
    for i in range(8):
        static.learn(i, x + i, WORDS[i % 2], "calibration")
    model = static.model
    assert not any(static.learn(8 + i, x, WORDS[0], "training") for i in range(8)) and static.model is model


def test_memory_keeps_the_newest_trials():
    d = FeedbackDecoder(Synthetic.ch_names, Synthetic.ch_types, 128, WORDS, UpdateRule("adaptive", 2, memory=10))
    for i in range(30):
        d.learn(i, np.random.default_rng(i).normal(size=(12, 384)), WORDS[i % 2], "training")
    assert [t[0] for t in d.trials] == list(range(20, 30))
    with pytest.raises(ValueError):
        UpdateRule("adaptive", memory=3)


@pytest.mark.parametrize("condition", ["feedback", "practice", "sham"])
@pytest.mark.parametrize("mode", ["static", "adaptive"])
def test_a_session_runs_and_is_labelled_simulation(condition, mode, tmp_path):
    session = make_session(Config(condition=condition, mode=mode, sham_note_read=True))
    events = list(session.run())
    times = [e["t"] for e in events]
    assert times == sorted(times)
    assert any(e["type"] == "feedback" for e in events) == (condition != "practice")
    # no word name on the participant's screen between the cue and the end of a trial
    assert not any(w in json.dumps(e) for e in events if e["type"] in ("cue", "wait", "go", "feedback") for w in WORDS)
    path = session.save(tmp_path)
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert path.name.startswith("simulation_") and all(line["label"] == "simulation" for line in lines)
    assert len(lines) == len(session.schedule) + 2
    assert lines[0]["decoder_channels"] == Synthetic.ch_names[:8]
    versions = [line["classifier_version"] for line in lines[1:-1] if line["phase"] == "training"]
    assert (len(set(versions)) > 1) == (mode == "adaptive")


def test_sham_shows_the_curves_of_the_donor():
    session = make_session(Config(condition="sham", sham_note_read=True))
    list(session.run())
    assert session.feedback[0] == session.donor[0]
    with pytest.raises(PermissionError, match="ethics"):
        Config(condition="sham")
    with pytest.raises(ValueError):
        Session(Config(), donor=[[0.5]])


def test_no_session_with_a_person():
    with pytest.raises(ValueError, match="ethics approval"):
        Config(simulation=False)


def test_a_simulated_cue_response_does_not_decode_as_a_word():
    """With no word effect and a large response to the symbol, new symbols and cue-only trials stay near chance."""
    hits = []
    for seed in range(12):
        s = make_session(Config(seed=seed, effect=0, cue_response=40, trials_per_word=8, cue_only_per_word=2))
        list(s.run())
        hits.append(s.summary()["held_out_mapping"]["accuracy"])
    assert abs(np.mean(hits) - 0.5) < 0.1
