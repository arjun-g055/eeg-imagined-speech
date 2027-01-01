"""Prerecorded real EEG: the public silent-speech data set ds003626 (Nieto et al. 2022, CC0) in the format of this application.

    uv run python -m src.vocoder.recorded          # imports 10 people, then tests the full pipeline: results/vocoder/prerecorded.csv

Differences from the proposal that no software can remove: the imagery interval has 2.5 s, the cue is an arrow, the three
sessions are on one day, there are no cue-only trials and no training sessions. Session 3 is the evaluation session.
Earlier phases of this project used these data, so the scores are exploratory. Research prototype. Not a medical device.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import mne
import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, sosfilt

from src.preprocessing.events import SFREQ_RAW, bdf_path
from src.preprocessing.loader import DERIVED, HEOG_SIGN, MONTAGES, VEOG_SIGN
from src.vocoder import decoder as dec
from src.vocoder.evaluate import evaluate, summarise
from src.vocoder.protocol import SFREQ, Protocol
from src.vocoder.store import Study, replace

WORDS = ("arriba", "abajo", "derecha", "izquierda")
SESSIONS = {1: ("calibration", 1), 2: ("calibration", 2), 3: ("evaluation", 1)}
OUT = DERIVED.parents[1] / "results/vocoder"
DATASET = "OpenNeuro ds003626 v2.1.2"


def resample(x):
    """1024 Hz to 250 Hz with past samples only: low-pass at 110 Hz, then linear interpolation."""
    y = sosfilt(butter(8, 110, "lowpass", fs=SFREQ_RAW, output="sos"), x - x[:, :1], axis=-1)
    at = np.arange(int(x.shape[1] / SFREQ_RAW * SFREQ)) * SFREQ_RAW / SFREQ
    k = np.minimum(at.astype(int), x.shape[1] - 2)
    return y[:, k] + (y[:, k + 1] - y[:, k]) * (at - k)


def read(subject, session):
    """The 12 channels of the application: earlobe reference, bipolar EOG, two mouth electrodes as EMG."""
    raw = mne.io.read_raw_bdf(bdf_path(subject, session), verbose="error")
    get = lambda names: raw.get_data(names, units="uV", verbose="error")  # noqa: E731
    exg = get([f"EXG{i}" for i in range(1, 9)])
    reference = exg[:2].mean(0)
    eye = np.stack([HEOG_SIGN[subject] * (exg[2] - exg[3]), VEOG_SIGN[subject] * (exg[5] - exg[4])])
    picks = [raw.ch_names.index(c) for c in MONTAGES[8]]  # MONTAGES[8] keeps the order of CHANNELS
    eeg = raw.get_data(picks, units="uV", verbose="error")
    return resample(np.concatenate([eeg - reference, eye, exg[6:] - reference]))


def import_person(study, subject):
    participant, events = f"sub-{subject:02d}", pd.read_csv(DERIVED / "events.csv")
    for session, (phase, index) in SESSIONS.items():
        if (study.folder / participant / f"{phase}-{index}").exists():
            continue
        rows = events[(events.subject == subject) & (events.session == session) & (events.condition == "inner")].dropna(subset=["action", "relax", "rest"])
        trials = []
        at = lambda sample: round(sample / SFREQ_RAW * SFREQ)  # noqa: E731
        for i, r in enumerate(rows.itertuples()):
            onset = at(r.action)
            trials.append(dict(trial=i, block=int(r.run), kind="imagery", word=r.word, split="test" if phase == "evaluation" else "train", cue=at(r.cue),
                               blank=onset, onset=onset, end=onset + round(2.5 * SFREQ), rest_start=at(r.rest), rest_end=at(r.rest) + round(1.5 * SFREQ)))  # fmt: skip
        if phase == "calibration":  # the last quarter of the session in time
            first = len(trials) - len(trials) // 4
            for t in trials[first:]:
                t["split"] = "validation"
        study.save(participant, phase, index, read(subject, session), complete=True, date="2022", seed=None, group=None, words=list(WORDS),
                   protocol=study.protocol.to_dict(), trials=trials, decoder_version=None, approval=None, missing_channels=[], dataset=DATASET)  # fmt: skip


def create(root=None):
    study = Study("prerecorded", root)
    if not study.data:
        protocol = Protocol(words=WORDS, participants=10, training_sessions=0, trials_per_word=20, cue_s=0.5, imagery_s=2.5, rest_s=1.5)
        study.create(protocol, 0, [f"sub-{i:02d}" for i in range(1, 11)])
    return study


def person(job):
    subject, shuffle = job
    torch.set_num_threads(1)
    study, name = create(), f"sub-{subject:02d}"
    decoder = dec.calibrate(study.sessions(name, "calibration"), WORDS, "prerecorded", shuffle=shuffle)
    result = evaluate(decoder, study.sessions(name))
    if not shuffle:
        decoder.save(study.path(name, "decoder.pt"))
        replace(study.path(name, "evaluation.json"), lambda part: part.write_text(json.dumps(result)))
    return result | dict(selection_score=decoder.info["selection_score"], channels=decoder.info["channels"], band=decoder.info["band"], shuffled=shuffle)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    study, rows = create(), []
    for subject in range(1, 11):
        import_person(study, subject)
        print("imported", subject, flush=True)
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(person, [(s, k) for k in (False, True) for s in range(1, 11)]))
    for r in results:
        for m, v in r["methods"].items():
            rows.append(dict(participant=r["participant"], words="/".join(r["words"]), band=r["band"], electrodes=" ".join(r["channels"]), shuffled_words=r["shuffled"],
                             method=m, **v, artifact_only_accuracy=r["artifact_only_accuracy"], intention_accuracy=r["intention_accuracy"], artifact_only_intention=r["artifact_only_intention"], selection_score=r["selection_score"]))  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "prerecorded.csv", index=False, float_format="%.4f")
    summary = {name: summarise([r for r in results if r["shuffled"] == k]) for name, k in (("real_words", False), ("shuffled_words", True))}
    (OUT / "prerecorded_summary.json").write_text(json.dumps(dict(dataset=DATASET, note=__doc__.split("\n\n")[2], seed=0, device="cpu", torch=torch.__version__, **summary), indent=1))
    for name, s in summary.items():
        print(name, {m: (round(v["interval_accuracy"]["mean"], 3), [round(c, 3) for c in v["interval_accuracy"]["ci"]]) for m, v in s["methods"].items()})


if __name__ == "__main__":
    main()
