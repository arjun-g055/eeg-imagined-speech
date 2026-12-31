"""Phase 4 data: the phase 2 sets, coretto, and two new sets. Sealed people cannot be loaded by accident.

    from src.phase4.data import load, DEV
    X, meta, info = load("araya_covert", 1)      # X float32 (trials, channels, samples) at 128 Hz, microvolts

Research prototype. Not a medical device.
"""

import os
import re
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy import signal

from src.preprocessing import unified

ROOT = Path(__file__).resolve().parents[2]
RAW, CACHE = ROOT / "data/raw", ROOT / "data/derived/phase4"
SFREQ = 128
COLOURS = ["green", "magenta", "orange", "violet", "yellow"]
ARROWS = ["Up", "Down", "Left", "Right", "Select"]
ARAYA = ("araya_covert", "araya_minimallyovert", "araya_overt")

odd = lambda n: [s for s in range(1, n + 1) if s % 2]
even = lambda n: [s for s in range(1, n + 1) if not s % 2]
# Development people: every experiment. Held-back people: one score for each finalist. Sealed: one score for the last method.
DEV = {"ds_inner": odd(10), "bcic": odd(15), "agu_trad": odd(15), "agu_game": odd(15), "coretto": odd(15), "araya_covert": [1, 2, 3]}
HELD_BACK = {"ds_inner": even(10), "bcic": even(15), "agu_trad": even(15), "agu_game": even(15), "coretto": even(15)}
SEALED = {"araya_covert": [4, 5, 6, 7, 8, 9], "areeg": list(range(12))}


def allowed(condition, subject):
    if condition in ARAYA:
        condition = "araya_covert"  # spoken data of a sealed person are sealed too
    level = os.environ.get("PHASE4_UNLOCK", "")
    return (subject in DEV.get(condition, []) or (level in ("held_back", "sealed") and subject in HELD_BACK.get(condition, []))
            or (level == "sealed" and subject in SEALED.get(condition, [])))  # fmt: skip


def causal(d, sfreq, line):
    """0.5-45 Hz and a notch at the mains frequency, forward only."""
    sos = np.concatenate([signal.butter(2, 0.5, "highpass", fs=sfreq, output="sos"), signal.tf2sos(*signal.iirnotch(line, 30, fs=sfreq)),
                          signal.butter(8, 45, "lowpass", fs=sfreq, output="sos")])  # fmt: skip
    return signal.sosfilt(sos, d, axis=1, zi=signal.sosfilt_zi(sos)[:, None, :] * d[None, :, :1])[0]


def windows(d, sfreq, onsets, start, seconds):
    """(events, channels, samples) at 128 Hz by linear interpolation, so no sample after the window is used."""
    at = np.asarray(onsets)[:, None] + start + np.arange(int(seconds * SFREQ)) / SFREQ
    grid = np.arange(d.shape[1]) / sfreq
    if at.min() < 0 or at.max() > grid[-1] + 0.5:  # one spoken trial ends 0.16 s after its file: the last value repeats
        raise ValueError(f"window outside the recording: {at.min():.2f} to {at.max():.2f} s of {grid[-1]:.2f} s")
    return np.stack([np.interp(at, grid, c) for c in d], 1).astype(np.float32)


def frame(condition, subject, session, block, words, vocabulary, order):
    n = np.arange(len(words))
    ids = [f"{condition}-{subject}-{o:04d}" for o in order]
    return pd.DataFrame({"trial_id": ids, "cue_group": ids, "subject": subject, "session": session, "block": block, "order": order,
                         "label": [vocabulary.index(w) for w in words], "word": words}, index=n)  # fmt: skip


def _araya(condition, subject, part):
    """One trial = 6.25 s with five repetitions of one word (1.25 s each). ``part``: eeg, or controls emg, eog, pre."""
    task, X, metas, order = condition.removeprefix("araya_"), [], [], 0
    files = sorted((RAW / f"ds007591/sub-{subject}").glob(f"ses-*/eeg/*_task-{task}_*_events.tsv"))
    for run, path in enumerate(files):  # calibration sorts before online
        stem = str(path).removesuffix("_events.tsv")
        eeg = next(Path(stem + "_eeg" + s) for s in (".edf", ".set", ".bdf", ".vhdr") if Path(stem + "_eeg" + s).exists())
        raw = mne.io.read_raw(eeg, preload=False, verbose="error")
        table = pd.read_csv(stem + "_channels.tsv", sep="\t")
        kinds = dict(zip(table.name, table.type.str.upper()))
        want = {"emg": "EMG", "eog": "EOG"}.get(part, "EEG")
        names = [c for c in raw.ch_names if kinds.get(c) == want]
        ev = pd.read_csv(path, sep="\t")
        ev = ev[ev.trial_type.isin(COLOURS)].reset_index(drop=True)
        if eeg.suffix == ".edf":  # people 1 to 3 (documentation/phase4/plan.md, amendment 1)
            joined = ev.onset.iloc[0] == 0  # person 3, day 2: 11.25 s pieces joined, and the speech is the last 6.25 s
            ev["onset"] += 5 if joined else -6.25  # other files: the marker is the END of the speech
        d = raw.get_data(names) * 1e6
        if want == "EEG":
            d -= np.median(d, axis=0, keepdims=True)  # robust common reference, each sample alone
        else:
            d = np.concatenate([d[i : i + 1] - d[i + 1 : i + 2] for i in range(0, len(d) - 1, 2)])
            names = [f"{want}{i + 1}" for i in range(len(d))]
        if part == "emg":  # muscle: envelope of the band above the EEG band
            sos = signal.butter(4, 20, "highpass", fs=raw.info["sfreq"], output="sos")
            d = np.abs(signal.sosfilt(sos, d, axis=1))
        d = causal(d, raw.info["sfreq"], 50)
        start, seconds = (-1.5, 1.25) if part == "pre" else (0, 6.25)  # "pre" can contain the cue: not a baseline without the word
        ev = ev[ev.onset + 6.25 <= d.shape[1] / raw.info["sfreq"] + 0.5].reset_index(drop=True)  # a few last trials are cut off
        X.append(windows(d, raw.info["sfreq"], ev.onset, start, seconds))
        session = int(re.search(r"ses-(\d+)", path.name)[1])
        metas.append(frame(condition, subject, session, run, ev.trial_type.tolist(), COLOURS, order + np.arange(len(ev)))
                     .assign(online="acq-online" in path.name))  # fmt: skip
        order += len(ev)
    return np.concatenate(X), pd.concat(metas, ignore_index=True), names


def _areeg(subject, part):
    """5 s with the written word on the screen. Sessions are in recorded order; the release does not give the days."""
    X, metas, order = [], [], 0
    for s in sorted(int(p.name[4:]) for p in (RAW / f"ds005262/sub-{subject}").glob("ses-*")):
        raw = mne.io.read_raw_brainvision(RAW / f"ds005262/sub-{subject}/ses-{s}/eeg/sub-{subject}_ses-{s}_task-innerspeech_eeg.vhdr", preload=True, verbose="error")
        marks = [(o, d.split("/")[-1]) for o, d in zip(raw.annotations.onset, raw.annotations.description)]
        marks = [(o, w) for o, w in marks if w in ARROWS]
        d = causal(raw.get_data(), raw.info["sfreq"], 50)  # the files hold microvolts with the unit "V"
        end = d.shape[1] / raw.info["sfreq"]
        start, seconds = (-1.0, 1.0) if part == "pre" else (0, 4.8)
        marks = [(o, w) for o, w in marks if o + start + seconds <= end]
        if not marks:  # one session of person 2 has no words
            continue
        X.append(windows(d, raw.info["sfreq"], [o for o, _ in marks], start, seconds))
        metas.append(frame("areeg", subject, s, s, [w for _, w in marks], ARROWS, order + np.arange(len(marks))))
        order += len(marks)
    return np.concatenate(X), pd.concat(metas, ignore_index=True), ["Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8"]


def load(condition, subject, part="eeg"):
    """``part``: "eeg" (the only decoder input), or a control: "emg", "eog", "pre" (before the word), where the set has it."""
    if not allowed(condition, subject):
        raise PermissionError(f"{condition} person {subject} is held back or sealed (documentation/phase4/plan.md)")
    if condition in unified.SUBJECTS:
        X, meta, info = unified.load(condition, subject, window={"eeg": "main", "pre": "control"}.get(part, part))
        return X, meta.reset_index(drop=True), info
    if condition == "coretto":
        if part != "eeg":
            raise ValueError("coretto has only EEG")
        from src.evaluation.phase3_test import load as coretto

        X, meta, info = coretto(subject)
        codes = np.unique(meta.label)
        meta["label"] = np.searchsorted(codes, meta.label)
        return X.astype(np.float32), meta.assign(session=1, block=1, subject=subject), info
    path = CACHE / f"{condition}_{subject:02d}_{part}"
    if not path.with_suffix(".npz").exists():
        X, meta, names = _areeg(subject, part) if condition == "areeg" else _araya(condition, subject, part)
        CACHE.mkdir(parents=True, exist_ok=True)
        meta.to_csv(path.with_suffix(".csv"), index=False)
        temporary = path.with_name(f"{path.name}.{os.getpid()}.npz")
        np.savez(temporary, X=X, ch_names=names)
        temporary.replace(path.with_suffix(".npz"))
    with np.load(path.with_suffix(".npz")) as z:
        return z["X"], pd.read_csv(path.with_suffix(".csv")), {"ch_names": z["ch_names"].tolist(), "sfreq": float(SFREQ), "fixed8": None}
