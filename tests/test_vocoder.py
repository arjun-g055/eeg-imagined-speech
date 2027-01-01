"""The protocol, the pipeline, the decoder and the pages of Vocoder do what the proposal says. All signals here are synthetic."""

import json
import time
import uuid
from datetime import date

import numpy as np
import pytest
import torch
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app import server
from src.vocoder import decoder as dec
from src.vocoder import evaluate as ev
from src.vocoder import pipeline as pl
from src.vocoder import sources, speech, store
from src.vocoder.protocol import CHANNELS, SFREQ, Protocol, assign_groups, make_schedule, window_count, window_start
from src.vocoder.session import Communicator, Recorder
from src.vocoder.sources import Live, Script, Simulated, Stored

SMALL = dict(trials_per_word=8, cue_only_per_word=2, training_sessions=2, participants=2, cue_s=0.5, blank_s=(0.5, 1.0), rest_s=2.0, instruction_s=0.2)
APPROVAL = dict(ethics_reference="TEST", consent=True, hardware_review=True)


def study(root, mode="simulated", **more):
    s = store.Study(mode, root)
    s.create(Protocol(**SMALL | more), seed=3)
    return s


def record(s, person, phase, decoder=None, effect=0.5, session=None, **more):
    index = s.next_session(person, phase)
    source = Simulated(1, s.protocol.words, session or index + 10 * (phase == "training") + 20 * (phase == "evaluation"), effect, speed=None)
    r = Recorder(s, person, phase, source, seed=index, decoder=decoder, **more)
    return r, [e for e in r.run() if e]


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """One simulated participant with a large word effect, through the complete study."""
    torch.set_num_threads(4)
    s = study(tmp_path_factory.mktemp("vocoder"))
    s.set_group("P01", "neurofeedback")
    s.set_group("P02", "control")
    out = dict(study=s, events={})
    for k in (1, 2):
        out["events"][f"calibration-{k}"] = record(s, "P01", "calibration")[1]
    d = dec.calibrate(s.sessions("P01"), s.protocol.words, "simulated")
    for k in (1, 2):
        out["events"][f"training-{k}"] = record(s, "P01", "training", d)[1]
        dec.update(d, s.sessions("P01"))
    out["events"]["evaluation-1"] = record(s, "P01", "evaluation", d)[1]
    return out | dict(decoder=d)


# ---------- protocol ----------


def test_defaults_are_those_of_the_proposal():
    p = Protocol()
    assert (p.participants, p.calibration_sessions, p.training_sessions, p.trials_per_word) == (8, 2, 5, 40)
    assert len(p.words) == 4 and p.blank_s == (2.0, 4.0) and p.imagery_s == 5.0
    assert CHANNELS == ["F7", "FC5", "T7", "CP5", "Fz", "Cz", "FC6", "CP6"] and SFREQ == 250
    assert window_count(1250) == 17  # the first after 1 s, then four each second
    assert [window_start(k) for k in range(5)] == [0, 62, 125, 187, 250]
    assert dec.Network(range(8)).net(torch.zeros(2, 8, 250)).shape == (2, 2)
    for bad in (dict(words=("a", "b", "c")), dict(words=("a", "a", "b", "c")), dict(blank_s=(4, 2)), dict(trials_per_word=41), dict(participants=0), dict(participants=3), dict(calibration_sessions=1)):
        with pytest.raises(ValueError):
            Protocol(**bad)


@pytest.mark.parametrize("seed", range(5))
def test_schedule(seed):
    p = Protocol()
    s = make_schedule(p, "calibration", p.words, seed)
    imagery, cue = ([t for t in s if t["kind"] == k] for k in ("imagery", "cue_only"))
    assert all(sum(t["word"] == w for t in imagery) == 40 and sum(t["word"] == w for t in cue) == 10 for w in p.words)
    assert all(len({t["kind"] for t in s if t["block"] == b}) == 1 for b in {t["block"] for t in s})  # cue-only trials have their own blocks
    assert all(len({t["split"] for t in s if t["block"] == b}) == 1 for b in {t["block"] for t in s})  # a block is never divided
    assert sum(t["split"] == "validation" for t in imagery) == 40
    delays = [t["blank_s"] for t in s]
    assert 2 <= min(delays) < 2.2 and 3.8 < max(delays) <= 4 and len(set(delays)) == len(s)
    words = [t["word"] for t in s]
    assert words != [t["word"] for t in make_schedule(p, "calibration", p.words, seed + 100)]
    training = make_schedule(p, "training", p.words[:2], seed)
    assert len(training) == 80 and {t["kind"] for t in training} == {"imagery"}
    assert {t["split"] for t in make_schedule(p, "evaluation", p.words[:2], seed)} == {"test"}


def test_groups_are_equal_and_random():
    ids = [f"P{i}" for i in range(8)]
    groups = [assign_groups(ids, seed) for seed in range(10)]
    assert all(list(g.values()).count("control") == 4 for g in groups) and len({tuple(g.values()) for g in groups}) > 5


def test_trial_timing_and_order_on_the_signal_clock(tmp_path):
    s = study(tmp_path, blank_s=(2.0, 4.0), cue_s=1.5, rest_s=3.0, trials_per_word=4, cue_only_per_word=2)
    r, events = record(s, "P01", "calibration")
    screens = [(e["screen"], e["sample"]) for e in events if e["type"] == "screen" and e["screen"] not in ("ready", "instruction", "end")]
    assert [n for n, _ in screens] == ["word", "blank", "cross", "rest"] * len(r.schedule)
    for i, (t, plan) in enumerate(zip(r.saved.info["trials"], r.schedule)):
        at = [sample for _, sample in screens[4 * i : 4 * i + 4]]
        assert at == [t["cue"], t["blank"], t["onset"], t["end"]]
        assert t["blank"] - t["cue"] == 375 and t["end"] - t["onset"] == 1250 and t["rest_end"] - t["end"] == 750
        assert t["onset"] - t["blank"] == round(plan["blank_s"] * 250) and 500 <= t["onset"] - t["blank"] <= 1000
    assert r.saved.raw.shape == (12, events[-2]["sample"])
    assert not any("circle" in json.dumps(e) or "symbol" in json.dumps(e) for e in events if e["type"] == "screen")


# ---------- signal path ----------


def test_stream_equals_offline_and_is_causal():
    x = Simulated(1, Protocol().words, speed=None)
    raw = np.concatenate([x.read(250) for _ in range(12)], 1) + 5000
    weights = np.full((8, 2), 0.1)
    whole = pl.Stream(weights, (8, 13))(raw)
    stream, parts, rng, at = pl.Stream(weights, (8, 13)), [], np.random.default_rng(0), 0
    while at < raw.shape[1]:
        n = int(rng.integers(1, 90))
        parts.append(stream(raw[:, at : at + n]))
        at += n
    for k in whole:
        np.testing.assert_allclose(np.concatenate([p[k] for p in parts], 1), whole[k], atol=1e-8)
    changed = raw.copy()
    changed[:, 2000:] = 1e4
    after = pl.Stream(weights, (8, 13))(changed)
    for k in whole:
        np.testing.assert_array_equal(after[k][:, :2000], whole[k][:, :2000])


def test_band_pass_is_1_to_45_hz():
    t = np.arange(20 * 250) / 250
    gain = {}
    for hz in (0.2, 10, 30, 100):
        raw = np.zeros((12, len(t)))
        raw[:8] = np.sin(2 * np.pi * hz * t)
        gain[hz] = pl.Stream()(raw)["eeg"][0, 2500:].std() * np.sqrt(2)
    assert gain[0.2] < 0.01 and gain[100] < 0.05 and abs(gain[10] - 1) < 0.01 and abs(gain[30] - 1) < 0.05


def test_eog_regression_and_limits():
    rng = np.random.default_rng(0)
    eog, brain, mix = rng.normal(size=(2, 5000)) * 50, rng.normal(size=(8, 5000)) * 5, rng.uniform(0.1, 0.4, (8, 2))
    w = pl.eog_regression(brain + mix @ eog, eog)
    np.testing.assert_allclose(w, mix, atol=0.01)
    assert pl.eog_share(brain + mix @ eog, eog).min() > 0.4 and pl.eog_share(brain + mix @ eog - w @ eog, eog).max() < 1e-3
    sizes = np.abs(rng.normal(20, 2, (500, 5)))
    sizes[7, 1], sizes[:, 3] = 300, 0
    limits = pl.artifact_limits(sizes)
    over = pl.exceeded(sizes, limits)
    assert over[7].tolist() == [False, True, False, False, False] and limits[3] is None and over.mean() < 0.01


def test_eog_and_emg_never_reach_a_classifier(trained):
    """The aux channels change only the correction (fixed weights, here 0) and the rejection, never an input."""
    d, seen = trained["decoder"], []
    s = trained["study"].sessions("P01", "evaluation")[0]
    weights, limits = np.zeros((8, 2)), None
    plain = dec.trials_of(s, weights, limits=limits)

    class Spoiled:
        info, key = s.info, s.key
        raw = np.array(s.raw)

    Spoiled.raw[8:] = np.random.default_rng(0).normal(size=Spoiled.raw[8:].shape) * 500
    for a, b in zip(plain, dec.trials_of(Spoiled, weights, limits=limits)):
        np.testing.assert_array_equal(a["eeg"], b["eeg"])
        np.testing.assert_array_equal(a["decoder"], b["decoder"])
        seen.append(a["decoder"].shape[1:])
    assert set(seen) == {(8, 250)} and max(d.net.picks) < 8
    assert d.intention.lda.coef_.shape[1] == 8 * len(pl.SUB_BANDS)


# ---------- data separation ----------


def test_training_validation_and_test_trials_are_apart(trained):
    d, s = trained["decoder"], trained["study"]
    train, val = set(d.info["train_ids"]), set(d.info["validation_ids"])
    assert train and val and not train & val and not any("evaluation" in k for k in train | val)
    blocks = lambda ids: {(k.rsplit("/", 1)[0], t["block"]) for k in ids for x in s.sessions("P01") if x.key == k.rsplit("/", 1)[0] for t in x.info["trials"] if t["trial"] == int(k.rsplit("/", 1)[1])}  # noqa: E731
    assert not blocks(train) & blocks(val)
    with pytest.raises(ValueError, match="evaluation session"):
        dec.update(d, s.sessions("P01"))
    with pytest.raises(ValueError, match="evaluation session"):
        dec.calibrate(s.sessions("P01"), s.protocol.words, "simulated")


def test_evaluation_data_change_no_model_and_no_threshold(trained):
    """Destroyed evaluation recordings change the scores, and nothing that was learned."""
    d, sessions = trained["decoder"], trained["study"].sessions("P01")
    real = ev.evaluate(d, sessions)

    class Spoiled:
        def __init__(self, s):
            self.info, self.key, self.raw = s.info, s.key, np.random.default_rng(1).normal(size=s.raw.shape) * 10

    spoiled = ev.evaluate(d, [Spoiled(s) if s.info["phase"] == "evaluation" else s for s in sessions])
    assert real["methods"]["current"]["interval_accuracy"] > 0.8 and real["intention_accuracy"] > 0.8
    assert abs(spoiled["methods"]["current"]["interval_accuracy"] - 0.5) < 0.35
    assert real["methods"]["current"]["threshold"] == d.info["threshold"]  # the evaluation tests the decoder that the participant uses
    assert {m: v["threshold"] for m, v in real["methods"].items()} == {m: v["threshold"] for m, v in spoiled["methods"].items()}
    d.info["train_ids"].append("simulated/P01/evaluation-1/0")
    with pytest.raises(ValueError, match="has seen"):
        ev.evaluate(d, sessions)
    d.info["train_ids"].pop()


def test_shuffled_words_give_chance_and_no_speech(tmp_path):
    s = study(tmp_path, trials_per_word=16)
    for _ in range(2):
        record(s, "P01", "calibration", effect=0)
    scores = []
    for seed in range(3):
        d = dec.calibrate(s.sessions("P01"), s.protocol.words, "simulated", seed=seed, shuffle=True)
        scores.append(d.info["validation"]["balanced_accuracy"])
        assert d.info["threshold"] is None
    assert abs(np.mean(scores) - 0.5) < 0.25
    # Every later step, also the training of the comparison decoders, sees the shuffled words and never the true ones.
    later = {t["id"]: t["word"] for t in d.trials(s.sessions("P01")) if t["kind"] == "imagery"}
    true = {t["id"]: t["word"] for x in s.sessions("P01") for t in dec.trials_of(x) if t["kind"] == "imagery"}
    assert later == d.info["shuffled"] and later != true and sorted(later.values()) == sorted(true.values())


def test_groups_stay_random_and_each_training_session_needs_its_update(tmp_path):
    live = study(tmp_path, "live")
    with pytest.raises(ValueError, match="do not change"):
        live.set_group("P01", "control")
    s = study(tmp_path, trials_per_word=4)
    for _ in range(2):
        record(s, "P01", "calibration")
    d = dec.calibrate(s.sessions("P01"), s.protocol.words, "simulated")
    record(s, "P01", "training", d)
    with pytest.raises(ValueError, match="training-1 first"):
        record(s, "P01", "training", d)
    nets = len(d.nets)
    row = dec.update(d, s.sessions("P01"))
    assert len(d.nets) == nets + row["accepted"] and len(d.info["validation_ids"]) > d.info["validation"]["n"] - 1
    record(s, "P01", "training", d)


def test_modes_do_not_mix(trained, tmp_path):
    path = tmp_path / "decoder.pt"
    trained["decoder"].save(path)
    again = dec.Decoder.load(path, "simulated")
    x = np.random.default_rng(0).normal(size=(3, 8, 250)).astype(np.float32)
    torch.testing.assert_close(again.net.logits(x), trained["decoder"].net.logits(x))
    np.testing.assert_allclose(again.intention(x), trained["decoder"].intention(x))
    with pytest.raises(ValueError, match="cannot be used for live"):
        dec.Decoder.load(path, "live")
    with pytest.raises(ValueError, match="mix"):
        dec.calibrate(trained["study"].sessions("P01", "calibration"), Protocol().words, "live")


def test_order_of_the_sessions(tmp_path):
    s = study(tmp_path, mode="live")
    with pytest.raises(ValueError, match="calibration sessions first"):
        s.next_session("P01", "training")
    raw, info = np.zeros((12, 10)), dict(complete=True, trials=[])
    s.save("P01", "calibration", 1, raw, date="2027-02-01", **info)
    with pytest.raises(ValueError, match="different days"):
        s.next_session("P01", "calibration", today=date(2027, 2, 1))
    assert s.next_session("P01", "calibration", today=date(2027, 2, 2)) == 2
    with pytest.raises(FileExistsError):
        s.save("P01", "calibration", 1, raw, date="2027-02-02", **info)
    s.save("P01", "calibration", 2, raw, date="2027-02-02", complete=False, trials=[])
    assert len(s.sessions("P01")) == 1  # a stopped recording is kept apart and never used
    with pytest.raises(ValueError, match="training sessions first"):
        s.next_session("P01", "evaluation")
    with pytest.raises(ValueError, match="fixed"):
        s.create(Protocol(), 1)


def test_a_live_recording_needs_approval(tmp_path):
    s = study(tmp_path, mode="live")
    source = Simulated(1, s.protocol.words, speed=None)
    for bad in (None, {}, APPROVAL | dict(consent=False), APPROVAL | dict(ethics_reference="")):
        with pytest.raises(PermissionError, match="ethics"):
            Recorder(s, "P01", "calibration", source, 1, approval=bad)
    Recorder(s, "P01", "calibration", source, 1, approval=APPROVAL)


# ---------- neurofeedback ----------


def test_feedback_each_250_ms_for_the_neurofeedback_group_only(trained, tmp_path):
    events = trained["events"]
    windows = [e for e in events["training-1"] if e["type"] == "window"]
    assert sum(e["feedback"] for e in windows) == 17 * 12 and sum(not e["feedback"] for e in windows) == 17 * 4  # the validation block has none
    samples, cross, due = 0, None, []
    for e in events["training-1"]:
        if e["type"] == "samples":
            samples = e["first"] + len(e["eeg"][0])
        elif e["type"] == "screen":
            cross = e["sample"] if e["screen"] == "cross" else None
        elif e["type"] == "window":
            due.append(samples - cross)
    assert due[:17] == [250 + window_start(k) for k in range(17)]
    for name in ("calibration-1", "evaluation-1"):
        assert not any(e.get("feedback") for e in events[name])
        assert all("target" not in e for e in events[name] if e["type"] == "window")
    assert all(t["target_probability"] is None for t in trained["study"].sessions("P01", "evaluation")[0].info["trials"])
    control = trained["study"]
    for phase in ("calibration", "calibration"):
        record(control, "P02", phase)
    assert control.person("P02")["group"] == "control"
    _, e = record(control, "P02", "training", trained["decoder"])
    assert not any(x.get("feedback") for x in e) and sum(x["type"] == "trial" for x in e) == 16  # the same exercise


def test_participant_sees_no_word_in_the_imagery_and_no_score(trained):
    for name, events in trained["events"].items():
        for e in events:
            m = server.for_participant(e)
            if m and m.get("screen") != "word":
                assert not any(v in Protocol().words for v in m.values())
            if m and m["type"] == "feedback":
                assert name.startswith("training") and set(m) == {"type", "value"} and 0 <= m["value"] <= 1


def test_update_is_accepted_only_if_validation_improves(trained, monkeypatch):
    import copy

    s = [x for x in trained["study"].sessions("P01") if x.info["phase"] != "evaluation"]
    d = copy.deepcopy(trained["decoder"])
    assert len(d.info["updates"]) == 2 and all(u["accepted"] == (u["version"] in d.nets and u["version"] > 0 and u["candidate"]["log_loss"] < u["before"]["log_loss"] - dec.GAIN
                                                                 and u["candidate"]["balanced_accuracy"] >= u["before"]["balanced_accuracy"]) for u in d.info["updates"])  # fmt: skip
    with pytest.raises(ValueError, match="no new training session"):
        dec.update(d, s)
    for better in (False, True):
        d = copy.deepcopy(trained["decoder"])
        d.info["updates"].pop()
        before, used = copy.deepcopy(d.info), []
        scores = iter([dict(balanced_accuracy=0.7, log_loss=0.6, n=4), dict(balanced_accuracy=0.7, log_loss=0.5 if better else 0.6, n=4)])
        monkeypatch.setattr(dec, "trial_scores", lambda *a: next(scores))
        real = dec.Network.updated
        monkeypatch.setattr(dec.Network, "updated", lambda self, X, y, **k: used.append(len(X)) or real(self, X, y, **k))
        row = dec.update(d, s)
        monkeypatch.undo()
        assert row["accepted"] == better and used
        if better:
            assert d.info["version"] == max(d.nets) and {"calibration-1", "training-1", "training-2"} <= {k.split("/")[-1] for k in d.info["trained_on"]}
        else:
            free = ("updates", "validation", "validation_ids", "temperature", "threshold")  # only these follow the new validation trials
            assert {k: v for k, v in d.info.items() if k not in free} == {k: v for k, v in before.items() if k not in free}
            assert d.net is d.nets[before["version"]]


# ---------- adaptive stopping and speech ----------


def attempt(P, **k):
    P = np.array([[p, 1 - p] for p in P])
    return speech.run_trial(P, k.pop("intent", np.full(len(P), 0.9)), k.pop("rejected", np.zeros(len(P), bool)), k.pop("threshold", 0.7), 0.6, **k)


def test_adaptive_stopping():
    a = attempt([0.9] * 17)
    assert a.decision == 0 and a.seen == 3 and a.elapsed_s == 1.5
    assert attempt([0.9] * 17, rule="fixed").elapsed_s == 5.0
    assert attempt([0.9] * 16 + [0.1], rule="fixed").decision == 0  # one chance at the end, so no agreement rule
    a = attempt([0.6] * 17)
    assert a.decision is None and a.seen == 17 and a.elapsed_s == 5.0 and "below" in a.reason
    a = attempt([0.55, 0.6, 0.6, 0.9, 0.95, 0.95, 0.95, 0.95] + [0.9] * 9)  # the mean crosses 0.7 later
    assert a.decision == 0 and 3 < a.seen < 17 and a.mean[0] >= 0.7
    a = attempt([0.99, 0.99, 0.99, 0.99][:2] + [0.3] + [0.99] * 14)
    assert a.seen == 6  # a disagreeing window delays the word until three windows agree
    assert attempt([0.1] * 17).decision == 1
    assert "intention" in attempt([0.9] * 17, intent=np.full(17, 0.2)).reason
    a = attempt([0.9] * 17, rejected=np.array([True] * 4 + [False] * 13))
    assert a.seen == 7 and len(a.p) == 3
    assert "artifacts" in attempt([0.9] * 17, rejected=np.ones(17, bool)).reason
    assert "validation" in attempt([0.99] * 17, threshold=None).reason


def test_threshold_needs_evidence():
    rng = np.random.default_rng(0)

    def trials(strength, n=40):
        out = []
        for i in range(n):
            p = 1 / (1 + np.exp(-(rng.normal(size=17) * 0.5 + strength * (1 if i % 2 else -1))))
            out.append((np.c_[1 - p, p], np.full(17, 0.9), np.zeros(17, bool), i % 2))
        return out

    quiet = [[(P, np.full(17, 0.1), r) for P, _, r, _ in trials(0)], []]
    assert speech.fit_threshold(trials(1.5), quiet, 0.6) is not None
    assert sum(speech.fit_threshold(trials(0), quiet, 0.6) is not None for _ in range(20)) <= 1
    words = trials(1.5)
    assert speech.fit_threshold(words, [quiet[0] * 9, [w[:3] for w in words]], 0.6) is None  # silent in rest, but it speaks in cue-only trials
    assert speech.fit_threshold(trials(1.5), quiet, None) is None
    assert speech.fit_intent_threshold([0.9] * 10, [[0.2] * 10, []]) == 0.55 and speech.fit_intent_threshold([0.5] * 10, [[0.5] * 9 + [0.9]]) is None
    assert speech.fit_intent_threshold([0.9] * 10, [[0.2] * 90, [0.95] * 10]) is None


def test_listener_speaks_once_for_one_word_and_never_in_rest():
    listener = speech.Listener(["yes", "no"], 0.7, 0.6)
    p = np.array([0.9, 0.1])
    out = [listener.step(p, 0.1) for _ in range(40)]
    assert all(o["state"] == "resting" and o["word"] is None for o in out)
    out = [listener.step(p, 0.95) for _ in range(17)] + [listener.step(p, 0.1) for _ in range(12)]
    assert [o["word"] for o in out if o["ended"]] == ["yes"] and out[-1]["state"] == "resting"
    out = [listener.step(np.array([0.5, 0.5]), 0.95) for _ in range(20)]
    assert [(o["word"], o["elapsed_s"]) for o in out if o["ended"]] == [(None, 5.0)]
    assert "withholding a prediction" in {o["state"] for o in out} and "collecting evidence" in {o["state"] for o in out}
    listener = speech.Listener(["yes", "no"], 0.7, 0.6)  # a long artifact after a word, then rest: the old intention has gone
    out = [listener.step(p, 0.95) for _ in range(6)] + [listener.step(p, 0.95, True) for _ in range(20)] + [listener.step(p, 0.1) for _ in range(5)]
    assert [o["word"] for o in out if o["ended"]] == ["yes"] and all(o["state"] == "resting" for o in out[-5:])
    listener = speech.Listener(["yes", "no"], 0.7, 0.6)  # a short artifact inside one imagined word does not make it a second word
    out = [listener.step(p, 0.95) for _ in range(6)] + [listener.step(p, 0.95, True) for _ in range(4)] + [listener.step(p, 0.95) for _ in range(7)]
    assert [o["word"] for o in out if o["ended"]] == ["yes"]


def test_communication_speaks_each_accepted_word_one_time(trained):
    source = Script(Simulated(1, Protocol().words, 40, 0.5, speed=None), trained["decoder"].words, seed=1)
    c, events = Communicator(source, trained["decoder"]), []
    for e in c.run():
        if e:
            events.append(e)
        if source.position > 120 * SFREQ:
            c.stopped = True
    speak, tries = ([e for e in events if e["type"] == k] for k in ("speak", "attempt"))
    assert speak and [(e["number"], e["word"]) for e in speak] == [(e["number"], e["word"]) for e in tries if e["word"]]
    assert np.mean([e["word"] == e["truth"] for e in tries if e["word"]]) > 0.7
    ticks = [e["sample"] for e in events if e["type"] == "decode"]
    assert set(np.diff(ticks)) == {62, 63}  # four predictions each second
    trained["decoder"].info["threshold"], kept = None, trained["decoder"].info["threshold"]
    s = trained["study"].sessions("P01", "evaluation")[0]
    c = Communicator(Stored(s.raw, s.info["trials"], trained["decoder"].words, None), trained["decoder"])
    assert not any(e and e["type"] == "speak" for e in c.run())
    trained["decoder"].info["threshold"] = kept


# ---------- evaluation numbers ----------


def test_measure_counts():
    good, wrong, held = attempt([0.9] * 17), attempt([0.1] * 17), attempt([0.6] * 17)
    m = ev.measure([good, wrong, held, good], [0, 0, 0, 1], [("rest", good, 875), ("rest", held, 875), ("cue_only", held, 1250)], rest_s=4, interval=[0, 0, 0, 1])
    assert m["rejection_rate"] == 0.25 and m["spoken"] == 3 and m["spoken_correct"] == 1 and m["latency_s"] == 1.5
    assert m["decision_accuracy"] == pytest.approx((2 / 3 + 0) / 2) and m["interval_accuracy"] == 1
    assert m["correct_per_min"] == pytest.approx(1 / ((3 * 5.5 + 9) / 60)) and m["rest_activations_per_min"] == pytest.approx(1 / (7 / 60))
    assert m["cue_only_activation_rate"] == 0
    d, p = ev.group_difference([0.9, 0.9, 0.8, 0.8], [0.5, 0.5, 0.6, 0.6])
    assert d == pytest.approx(0.3) and p == pytest.approx(2 / 70)


# ---------- server ----------


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(store, "ROOT", tmp_path)
    monkeypatch.setattr(server, "lab", server.Lab())
    with TestClient(server.app, base_url="http://127.0.0.1") as c:
        yield c


def until(ws, kind, **match):
    while True:
        m = ws.receive_json()
        assert m["type"] != "error" or kind == "error", m
        if m["type"] == kind and all(m.get(k) == v for k, v in match.items()):
            return m


HOST = {"host": "127.0.0.1"}


def test_pages_and_origin(client):
    page = client.get("/").text
    assert "<title>Vocoder</title>" in page and "Replay Bench" not in page
    for name in ("Overview", "Calibration", "Neurofeedback training", "Experimental evaluation", "Real-time communication"):
        assert name in page
    assert client.get("/static/vocoder.js").headers["cache-control"] == "no-cache"
    assert client.get("/participant").status_code == 200 and client.get("/", headers={"host": "evil.example"}).status_code == 400
    for role, headers in (("researcher", HOST | {"origin": "http://evil.example"}), ("other", HOST)):
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(f"/ws/{role}", headers=headers) as ws:
                ws.receive_json()


def test_session_over_the_server(client):
    small = Protocol(**SMALL | dict(trials_per_word=4)).to_dict()
    with client.websocket_connect("/ws/researcher", headers=HOST) as ws, client.websocket_connect("/ws/participant", headers=HOST) as screen:
        assert until(ws, "constants")["channels"] == CHANNELS
        assert until(ws, "state")["exists"] is False
        ws.send_json(dict(command="create", protocol=small))
        state = until(ws, "state")
        assert sorted(p["group"] for p in state["participants"]) == ["control", "neurofeedback"]
        ws.send_json(dict(command="record", phase="training", speed="max"))
        assert "calibration sessions first" in until(ws, "error")["text"]
        until(ws, "state")
        screen.send_json(dict(command="record", phase="calibration", speed="max"))  # a participant page cannot start anything
        ws.send_json(dict(command="record", phase="calibration", speed="max"))
        until(ws, "recording", index=1)
        assert until(ws, "saved")["complete"]
        assert until(ws, "state", busy=None)["participants"][0]["done"]["calibration"] == 1
        seen = []
        while not seen or seen[-1]["screen"] != "end":
            m = screen.receive_json()
            if m["type"] == "screen":
                seen.append(m)
        assert all(m["mode"] == "simulated" for m in seen) and "word blank cross rest word blank cross rest" in " ".join(m["screen"] for m in seen)
        ws.send_json(dict(command="record", phase="calibration", speed=1))
        until(ws, "recording", index=2)
        ws.send_json(dict(command="select", mode="live"))
        assert "Stop the current activity" in until(ws, "error")["text"]
        ws.send_json(dict(command="stop"))
        assert until(ws, "saved")["complete"] is False
        assert until(ws, "state", busy=None)["participants"][0]["done"]["calibration"] == 1


def test_a_lost_signal_keeps_the_recording_apart(tmp_path):
    s = study(tmp_path)
    source = Simulated(1, s.protocol.words, 1, speed=None)
    read = source.read

    def fails(n):
        if source.position > 20 * SFREQ:
            raise ConnectionError("lost")
        return read(n)

    source.read = fails
    r = Recorder(s, "P01", "calibration", source, seed=1)
    with pytest.raises(ConnectionError):
        list(r.run())
    assert r.saved.info["complete"] is False and r.saved.raw.shape[1] > 19 * SFREQ and not s.sessions("P01")


def test_two_researcher_pages_and_a_late_participant_page(client, monkeypatch):
    monkeypatch.setattr(server, "lab", lab := server.Lab())
    with client.websocket_connect("/ws/researcher", headers=HOST) as one, client.websocket_connect("/ws/researcher", headers=HOST) as two:
        for ws in (one, two):
            until(ws, "state")
        for m in (dict(type="screen", screen="cross", word="yes", feedback=True), dict(type="window", target=0.7, feedback=True), dict(type="speak", number=1, word="yes")):
            client.portal.call(lab.broadcast, m)
        client.portal.call(lab.broadcast, dict(type="progress", text="end"))
        got = []
        for ws in (one, two):
            got.append([])
            while not got[-1] or got[-1][-1] != "progress":
                got[-1].append(ws.receive_json()["type"])
        assert sorted("speak" in g for g in got) == [False, True]  # each word sounds once
        with client.websocket_connect("/ws/participant", headers=HOST) as late:
            m = late.receive_json()
            assert m["screen"] == "cross" and "word" not in m


def test_stop_while_a_session_opens(client, monkeypatch):
    with client.websocket_connect("/ws/researcher", headers=HOST) as ws:
        until(ws, "state")
        ws.send_json(dict(command="create", protocol=Protocol(**SMALL).to_dict()))
        until(ws, "state", exists=True)
        opening = server.Lab.source
        monkeypatch.setattr(server.Lab, "source", lambda *a: (time.sleep(0.5), opening(*a))[1])
        ws.send_json(dict(command="record", phase="calibration", speed="max"))
        until(ws, "state", busy="calibration recording")
        ws.send_json(dict(command="stop"))
        assert until(ws, "saved") == dict(type="saved", complete=False, session=None, trials=0)


def test_live_stream_loopback_and_its_checks():
    """A real LSL stream on this computer. No EEG amplifier was tested."""
    from mne_lsl.lsl import StreamInfo, StreamOutlet, local_clock

    def outlet(names, sfreq=250, unit="microvolts"):
        name = f"vocoder-test-{uuid.uuid4().hex[:8]}"
        info = StreamInfo(name, "eeg", len(names), sfreq, "float32", name)
        info.set_channel_names(names)
        info.set_channel_units(unit)
        return name, StreamOutlet(info)

    with pytest.raises(ConnectionError):
        Live("vocoder-no-such-stream", timeout=0.3)
    for bad, text in (((CHANNELS[:7],), "CP6"), ((CHANNELS, 500), "250 Hz"), ((CHANNELS, 250, "unknown"), "unit")):
        name, out = outlet(*bad)
        with pytest.raises(ValueError, match=text):
            Live(name)
        del out
    names = ["VEOG", *CHANNELS[::-1]]  # another order, and no EMG
    name, out = outlet(names, unit=["volts", *["microvolts"] * 8])  # each channel has its own unit
    source = Live(name)
    try:
        assert source.missing == ["HEOG", "EMG1", "EMG2"] and out.wait_for_consumers(5)
        x = np.arange(9)[:, None] + np.zeros((9, 100), np.float32)
        out.push_chunk(np.ascontiguousarray(x.T.astype(np.float32)))
        got, tries = [], 0
        while sum(g.shape[1] for g in got) < 100 and tries < 500:
            got.append(source.read(12))
            tries += 1
            time.sleep(0.005)
        y = np.concatenate(got, 1)
        assert max(g.shape[1] for g in got) <= 12 and y.shape == (12, 100)
        np.testing.assert_array_equal(y[:, 0], [8, 7, 6, 5, 4, 3, 2, 1, 0, 0, 0, 0])
        out.push_chunk(np.ones((5, 9), np.float32), timestamp=local_clock() + 10)
        with pytest.raises(ConnectionError, match="lost"):
            for _ in range(200):
                source.read(12)
                time.sleep(0.005)
        source._heard -= sources.SILENCE_S
        with pytest.raises(ConnectionError, match="no sample"):
            source.read(12)
    finally:
        source.close()
