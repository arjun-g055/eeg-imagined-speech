"""Streaming is causal and does not depend on chunk size, replay decoders never see their test trials, and the page works."""

import json
import time
import uuid

import numpy as np
import pandas as pd
import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app import server
from src.streaming import replay
from src.streaming.recordings import RAW, Participant, StreamFilter, load_participant
from src.streaming.sources import LSLSource, ReplaySource

HAVE_DATA = (RAW / "nm000174/sub-1").exists()
FS = 500


@pytest.fixture(scope="module")
def person():
    """A synthetic agu_trad participant: 40 cues with 3 repetitions, four words, 6 channels."""
    rng = np.random.default_rng(0)
    onset = np.array([20_000 + c * 5000 + r * 700 for c in range(40) for r in range(3)])
    words = np.repeat(rng.permutation(np.repeat(["avanzar", "retroceder", "derecha", "izquierda"], 10)), 3)
    x = rng.normal(scale=20, size=(6, onset[-1] + 3000)) + 9000
    t = np.arange(700) / FS
    for o, w in zip(onset, words):
        if w == "retroceder":
            x[2, o : o + 700] += 15 * np.sin(2 * np.pi * 10 * t)
    f = StreamFilter(FS, 6, 60)
    y = f.process(x)
    first = np.round(onset / f.step).astype(int)
    order = np.arange(120)
    meta = pd.DataFrame(dict(trial_id=[f"t{i}" for i in order], cue_group=[f"c{i // 3}" for i in order], rep=order % 3,
                             order=order, word=words, onset=onset, session=1, block=1))  # fmt: skip
    meta["sequence"] = meta["cue_group"]
    meta["label"] = [["avanzar", "retroceder", "derecha", "izquierda"].index(w) for w in words]
    names = ["Fz", "Cz", "Pz", "C3", "C4", "Oz"]
    return Participant("agu_trad", 1, FS, 60, names, names[:4], meta, np.stack([y[:, i : i + 175] for i in first]),
                       lambda _, a, b: x[:, a:b], {1: x.shape[1]}, [])  # fmt: skip


@pytest.fixture(autouse=True)
def no_selection(monkeypatch, tmp_path):
    monkeypatch.setattr(replay, "SELECTED", tmp_path / "none.json")


def run(engine, chunk, change_after=None, stop=None):
    """Push the replay in chunks of ``chunk`` samples. Returns (filtered samples, messages without timings)."""
    source, out, messages = engine.source, [], []
    rng = np.random.default_rng(chunk)
    while source.position < (stop or source.stop):
        n = min(int(rng.integers(1, 2 * chunk)), (stop or source.stop) - source.position)
        a, source.position = source.position, source.position + n
        x = np.array(source._read(a, a + n))
        if change_after is not None and a + n > change_after:
            x[:, max(0, change_after - a) :] = 1e5
        for m in engine.push(a, x):
            if m["type"] == "eeg":
                out.append(m["x"])
            else:
                messages.append({k: v for k, v in m.items() if k != "compute_ms"})
    return np.concatenate(out, 1), messages


def test_chunk_size_does_not_matter(person):
    decoders, _ = replay.calibrate(person)
    small, a = run(replay.open_replay(person, decoders, 1), 17)
    large, b = run(replay.open_replay(person, decoders, 1), 900)
    np.testing.assert_allclose(small, large, atol=1e-6)
    assert len(a) == len(b) and sum(m["type"] == "decision" for m in a) == 20
    for m, n in zip(a, b):
        assert m.keys() == n.keys()
        for k in m:
            assert m[k] == pytest.approx(n[k], abs=1e-9) if k in ("probabilities", "posterior", "path") else True
        assert (m["type"], m.get("prediction"), m.get("span"), m.get("delay_s")) == (
            n["type"], n.get("prediction"), n.get("span"), n.get("delay_s"))  # fmt: skip


def test_future_samples_do_not_change_earlier_output(person):
    decoders, _ = replay.calibrate(person)
    cut = int(person.meta["onset"].iloc[60]) + 333
    plain, a = run(replay.open_replay(person, decoders, 1), 100)
    changed, b = run(replay.open_replay(person, decoders, 1), 100, change_after=cut)
    engine = replay.open_replay(person, decoders, 1)
    n = -(-(cut - engine.source.position) // person.step)
    np.testing.assert_array_equal(plain[:, :n], changed[:, :n])
    assert not np.allclose(plain[:, n + 5 :], changed[:, n + 5 :])
    before = [m for m in a if m["type"] == "observation" and m["span"][1] <= engine.output_index(cut)]
    assert before and before == [m for m in b if m["type"] == "observation"][: len(before)]


def test_replay_equals_offline_and_no_trial_is_seen_in_training(person):
    decoders, total = replay.calibrate(person)
    assert total["held_out"] > 0.8  # the synthetic word difference is large
    seen = {}
    for d in decoders:
        assert not d.train_ids & d.test_ids
        groups = person.meta.set_index("trial_id")["cue_group"]
        assert not set(groups[list(d.train_ids)]) & set(groups[list(d.test_ids)])
    engine = replay.open_replay(person, decoders, 1)
    _, messages = run(engine, 64)
    for m in messages:
        if m["type"] == "observation":
            seen[m["trial_id"]] = m["probabilities"]
    rows = person.meta.set_index("trial_id")
    for trial, p in seen.items():
        d = next(d for d in decoders if trial in d.test_ids)
        np.testing.assert_allclose(p, d(person.X[rows.index.get_loc(trial)], person.sfreq), atol=2e-3)
    assert all(rows.loc[r["trial_id"], "word"] == r["truth"] for r in engine.decisions)


def test_engine_refuses_a_trial_from_training(person):
    decoders, _ = replay.calibrate(person)
    engine = replay.open_replay(person, decoders, 1)
    engine.queue[0][0]["decoder"] = next(d for d in decoders if engine.queue[0][0]["trial_id"] in d.train_ids)
    with pytest.raises(RuntimeError, match="has seen this trial"):
        run(engine, 200)


def test_not_sure_when_the_threshold_is_not_reached(person):
    decoders, _ = replay.calibrate(person, "shown", ["Fz", "Cz"])  # no word difference here
    engine = replay.open_replay(person, decoders, 1, threshold=0.99)
    run(engine, 200)
    unsure = [r for r in engine.decisions if r["prediction"] is None]
    assert unsure and all(r["correct"] is None and r["observations"] == 3 for r in unsure)
    totals = replay.summary(engine)
    assert totals["finished"] == 20 and totals["accepted"] == 20 - len(unsure)


def test_epochs_are_filtered_alone():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(3, 795 * 4)) + np.repeat([0, 500, -300, 90], 795)
    source = ReplaySource(lambda a, b: x[:, a:b], 256, list("abc"), 0, x.shape[1], boundaries=[0, 795, 1590, 2385])
    y, _ = run(replay.Engine(source, 60), 300)
    alone = [StreamFilter(256, 3, 60).process(x[:, k * 795 : (k + 1) * 795]) for k in range(4)]
    np.testing.assert_allclose(y, np.concatenate(alone, 1), atol=1e-8)


def test_replay_source_follows_the_clock_and_speed():
    now = [0.0]
    x = np.arange(10_000)[None]
    s = ReplaySource(lambda a, b: x[:, a:b], 1000, ["a"], 0, 10_000, clock=lambda: now[0])
    assert s.read()[1].shape == (1, 0)
    now[0] = 0.5
    first, got = s.read()
    assert first == 0 and got.shape[1] == 500
    s.set_speed(4)
    now[0] = 0.75
    assert s.read()[1][0, -1] == 1499
    s.pause(True)
    now[0] = 2.0
    assert s.read()[1].shape[1] == 0


def test_lsl_loopback():
    """A real LSL stream on this computer. No EEG amplifier was tested."""
    from mne_lsl.lsl import StreamInfo, StreamOutlet

    name = f"mitthink-test-{uuid.uuid4().hex[:8]}"
    info = StreamInfo(name, "eeg", 3, 256, "float32", name)
    info.set_channel_names(["C3", "Cz", "C4"])
    info.set_channel_units("microvolts")
    outlet = StreamOutlet(info)
    source = LSLSource(name)
    try:
        assert source.info["ch_names"] == ["C3", "Cz", "C4"] and source.info["sfreq"] == 256
        assert outlet.wait_for_consumers(5)
        x = np.random.default_rng(0).normal(scale=10, size=(3, 512)).astype(np.float32)
        engine, got = replay.Engine(source, 60), []
        for k in range(8):
            outlet.push_chunk(np.ascontiguousarray(x[:, k * 64 : (k + 1) * 64].T))
            time.sleep(0.03)
            got += [m["x"] for m in engine.step()]
        deadline = time.time() + 5
        while source.position < 512 and time.time() < deadline:
            time.sleep(0.02)
            got += [m["x"] for m in engine.step()]
        assert source.position == 512
        np.testing.assert_allclose(np.concatenate(got, 1), StreamFilter(256, 3, 60).process(x), atol=1e-4)
    finally:
        source.close()


# ---------- server ----------


@pytest.fixture
def client(person, monkeypatch, tmp_path):
    monkeypatch.setattr(server, "load_participant", lambda condition, subject: person)
    monkeypatch.setattr(server.nf, "LOGS", tmp_path)
    return TestClient(server.app, base_url="http://127.0.0.1")


def receive(ws, kind):
    while True:
        m = ws.receive_json()
        assert m["type"] != "error" or kind == "error", m
        if m["type"] == kind:
            return m


def test_page_has_the_permanent_banner(client):
    assert server.BANNER in client.get("/").text
    assert client.get("/api/options").json()["banner"] == server.BANNER
    assert client.get("/", headers={"host": "evil.example"}).status_code == 400


def test_another_site_cannot_connect(client):
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws", headers={"host": "127.0.0.1", "origin": "http://evil.example"}):
            pass


def test_replay_session_and_exports(client, monkeypatch):
    monkeypatch.setattr(server, "TICK_S", 0)
    monkeypatch.setattr(server, "SPEEDS", (1, 5000))
    with client.websocket_connect("/ws", headers={"host": "127.0.0.1"}) as ws:
        ws.send_json(dict(command="open", condition="agu_trad", subject=1, speed=5000))
        ready = receive(ws, "ready")
        assert len(ready["parts"]) == 5 and ready["total"]["chance"] == 0.5
        receive(ws, "started")
        ws.send_json(dict(command="pause", value=False))
        decision = receive(ws, "decision")
        assert {"truth", "decoder_held_out", "chance", "confidence"} <= decision.keys()
        receive(ws, "finished")
        ws.send_json(dict(command="export", kind="csv"))
        text = receive(ws, "export")["text"].splitlines()
        assert len(text) == 21 and all(line.startswith(server.BANNER) for line in text[1:])
        ws.send_json(dict(command="export", kind="json"))
        saved = json.loads(receive(ws, "export")["text"])
        assert len(saved["rows"]) == 20 and saved["note"] == server.BANNER
        # predictions only: no list of samples anywhere in the rows
        assert all(isinstance(v, str | int | float | bool | None) for r in saved["rows"] for v in r.values())
        ws.send_json(dict(command="open", condition="agu_trad", subject=1, setup="wrong"))
        assert "unknown decoder setup" in receive(ws, "error")["text"]


def test_practice_is_labelled_simulation(client, tmp_path):
    with client.websocket_connect("/ws", headers={"host": "127.0.0.1"}) as ws:
        ws.send_json(dict(command="practice", condition="sham", speed=60))
        assert "ethics" in receive(ws, "error")["text"]
        ws.send_json(dict(command="practice", condition="feedback", speed=60))
        assert receive(ws, "nf_ready")["balance"] == {"symbol": 0.0, "delay_s": 0.0}
        assert receive(ws, "nf_block")["label"] == "simulation"


@pytest.mark.skipif(not HAVE_DATA, reason="raw data not downloaded")
@pytest.mark.parametrize("condition", ["agu_trad", "agu_game", "ds_inner", "bcic"])
def test_recordings_match_the_unified_trials(condition):
    unified = pytest.importorskip("src.preprocessing.unified")
    p, (_, meta, info) = load_participant(condition, 1), unified.load(condition, 1)
    ours, theirs = p.meta.sort_values("order"), meta.sort_values("order")
    for column in ("trial_id", "cue_group", "label", "word", "rep"):
        assert ours[column].tolist() == theirs[column].tolist()
    assert p.fixed8 == info["fixed8"] and p.ch_names == info["ch_names"]
    decoders, _ = replay.calibrate(p)
    session = int(p.meta["session"].iloc[0])
    engine = replay.open_replay(p, decoders, session)
    stop = engine.trials[3]["onset"] + round(4 * p.sfreq_in)
    run(engine, 300, stop=min(stop, p.n_samples[session]))
    # The replay starts 30 s before the first trial, and training filters the whole recording: nearly the same signal.
    for t in engine.trials[:2]:
        i = p.meta.index[p.meta["trial_id"] == t["trial_id"]][0]
        a = engine.output_index(t["onset"]) - engine.first if condition != "bcic" else None
        if a is not None and a >= 0:
            n = min(p.X.shape[2], engine.buffer.shape[1] - a)
            assert np.corrcoef(engine.buffer[:8, a : a + n].ravel(), p.X[i, :8, :n].ravel())[0, 1] > 0.99


@pytest.mark.skipif(not HAVE_DATA, reason="raw data not downloaded")
@pytest.mark.parametrize("condition", ["agu_trad", "agu_game", "ds_inner", "bcic"])
def test_personal_choice_comes_from_the_same_fold(condition, monkeypatch):
    """Fold k of selected.json must hold out the same trials as fold k here. If not, the choice saw the test trials."""
    decoding = RAW.parents[1] / "results/phase2/decoding"
    file = decoding / f"predictions/{condition}__stability.csv"
    if not file.exists() or not (decoding / "selected.json").exists():
        pytest.skip("the decoding results do not exist yet")
    monkeypatch.setattr(replay, "SELECTED", decoding / "selected.json")
    theirs = pd.read_csv(file)
    theirs = theirs[theirs["subject"] == 1]
    decoders, _ = replay.calibrate(load_participant(condition, 1))
    for d in decoders:
        rows = theirs[theirs["fold"] == d.config["fold"] + 1]
        assert set(rows["trial_id"]) == d.test_ids
        assert rows["pair"].str.contains(d.config["words"][0]).all()


@pytest.mark.skipif(not HAVE_DATA, reason="raw data not downloaded")
@pytest.mark.parametrize("subject", [1, 8])
def test_bcic_cues_stay_together(subject):
    """Epochs of one cue share samples: they are on one side of each split, and they play in repetition order."""
    p = load_participant("bcic", subject)
    decoders, _ = replay.calibrate(p)
    groups = p.meta.set_index("trial_id")["cue_group"]
    assert groups.nunique() < len(groups) / 2
    for d in decoders:
        assert not set(groups[list(d.train_ids)]) & set(groups[list(d.test_ids)])
    trials = replay.replay_trials(p, decoders, 1)
    cues = [t["sequence"] for t in trials]
    assert sum(a != b for a, b in zip(cues, cues[1:])) == len(set(cues)) - 1
    rep = p.meta.set_index("trial_id")["rep"]
    assert all(rep[a["trial_id"]] < rep[b["trial_id"]] for a, b in zip(trials, trials[1:])
               if a["sequence"] == b["sequence"])  # fmt: skip
