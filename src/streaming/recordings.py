"""Raw recordings of the four conditions, and the same trials after the causal filter that the replay uses.

A decoder for the replay is trained on ``Participant.X``. ``X`` comes from the same causal filter as the stream, so
training and replay see the same kind of signal.
"""

from dataclasses import dataclass
from functools import lru_cache

import mne
import numpy as np
import pandas as pd
from scipy import signal

from src.preprocessing.events import SFREQ_RAW, bdf_path
from src.preprocessing.loader import DERIVED, EEG_CHANNELS, MONTAGES, CausalFilter, load_trials
from src.preprocessing.unified import load as load_unified

RAW = DERIVED.parent / "raw"
CONDITIONS = {
    "ds_inner": "Silent words, Spanish (ds003626)",
    "bcic": "Phrases, English (nm000113)",
    "agu_trad": "Written cue, Spanish (nm000174)",
    "agu_game": "Maze game, Spanish (nm000174)",
}
WORDS = {
    "ds_inner": ["arriba", "abajo", "derecha", "izquierda"],
    "bcic": ["Hello", "Help me", "Stop", "Thank you", "Yes"],
    "agu_trad": ["avanzar", "retroceder", "derecha", "izquierda"],
    "agu_game": ["avanzar", "retroceder", "derecha", "izquierda"],
}
SUBJECTS = {"ds_inner": range(1, 11), "bcic": range(1, 16), "agu_trad": range(1, 16), "agu_game": range(1, 16)}
STEPS = [round(0.25 * i, 2) for i in range(7)]
# Seconds from the trial onset of each observation. Plan section 5: repetitions, or 1 s windows with a 0.25 s step.
OBSERVATIONS = {
    "ds_inner": [(1.0 + s, 2.0 + s) for s in STEPS],
    "bcic": [(0.0, 3.1)],
    "agu_trad": [(0.0, 1.4)],
    "agu_game": [(0.0, 1.0), (0.25, 1.25)],
}
EPOCH_BCIC = 795  # samples of one released epoch at 256 Hz


class StreamFilter(CausalFilter):
    """The phase 1 causal filter for any input rate, with the local mains frequency. Output rate: ``self.sfreq``."""

    def __init__(self, sfreq_in, n_channels, mains=50):
        self.step = max(1, round(sfreq_in / self.SFREQ_OUT))
        self.sfreq = sfreq_in / self.step
        if sfreq_in < 2 * self.STOP_HZ + 1:
            raise ValueError(f"the stream needs more than {2 * self.STOP_HZ} Hz, got {sfreq_in}")
        self.sos = np.concatenate(
            [
                signal.butter(2, 0.5, "highpass", fs=sfreq_in, output="sos"),
                signal.tf2sos(*signal.iirnotch(mains, Q=30, fs=sfreq_in)),
                signal.cheby2(8, self.STOP_DB, self.STOP_HZ, fs=sfreq_in, output="sos"),
            ]
        )
        self.n_channels = n_channels
        self.state = None
        self.seen = 0


@dataclass
class Participant:
    condition: str
    subject: int
    sfreq_in: float
    mains: int
    ch_names: list
    fixed8: list
    meta: pd.DataFrame  # interface columns, plus onset (raw sample) and sequence (one evidence unit)
    X: np.ndarray  # (trials, channels, times), causal, from the trial onset
    read: object  # read(session, start, stop) -> (channels, samples) in microvolts
    n_samples: dict  # session -> raw samples
    boundaries: list  # raw samples where an unrelated epoch starts; empty for a continuous recording

    @property
    def step(self):
        return max(1, round(self.sfreq_in / CausalFilter.SFREQ_OUT))

    @property
    def sfreq(self):
        return self.sfreq_in / self.step

    @property
    def positions(self):
        """Head-map x, y of each electrode; the top of the map is the nose."""
        montage = mne.channels.make_standard_montage("biosemi128" if self.condition == "ds_inner" else "standard_1005")
        p = np.array([montage.get_positions()["ch_pos"][c] for c in self.ch_names])
        p = p - (0 if self.condition == "ds_inner" else [0, -0.018, 0.04])  # head centre of the MNE template
        r = np.linalg.norm(p, axis=1)
        angle = np.arccos(np.clip(p[:, 2] / r, -1, 1)) / (np.pi / 2)
        flat = p[:, :2] / np.maximum(np.linalg.norm(p[:, :2], axis=1, keepdims=True), 1e-9)
        return flat * angle[:, None] / max(1, angle.max())


def samples(window, sfreq):
    return round(window[0] * sfreq), round(window[1] * sfreq)


def _finish(meta, condition):
    meta["sequence"] = meta["cue_group"] if condition in ("bcic", "agu_trad") else meta["trial_id"]
    meta["label"] = [WORDS[condition].index(w) for w in meta["word"]]
    return meta.reset_index(drop=True)


def _ds_inner(subject):
    X, meta, info = load_trials("causal", "inner", [subject], window=(0.0, 3.6))
    assert abs(info["times"][0]) < 1e-9
    events = pd.read_csv(DERIVED / "events.csv").set_index("trial_id")
    meta = meta.assign(onset=events.loc[meta["trial_id"], "onset"].to_numpy(), block=meta["run"], rep=0,
                       cue_group=meta["trial_id"], order=np.arange(len(meta)), paradigm="inner")  # fmt: skip
    raws = {s: mne.io.read_raw_bdf(bdf_path(subject, s), verbose="error") for s in (1, 2, 3)}

    def read(session, start, stop):
        raw = raws[session]
        picks = [raw.ch_names.index(c) for c in [*EEG_CHANNELS, "EXG1", "EXG2"]]
        x = raw.get_data(picks, start, stop, units="uV", verbose="error")
        return x[:128] - x[128:].mean(0)

    lengths = {s: raw.n_times for s, raw in raws.items()}
    return dict(sfreq_in=SFREQ_RAW, mains=50, ch_names=EEG_CHANNELS, fixed8=MONTAGES[8], X=X, meta=meta, read=read,
                n_samples=lengths, boundaries=[])  # fmt: skip


def _aguilera(subject, condition):
    session = 1 if condition == "agu_trad" else 2
    stem = f"nm000174/sub-{subject}/ses-{session}/eeg/sub-{subject}_ses-{session}_task-imagery_run-0"
    raw = mne.io.read_raw_brainvision(RAW / f"{stem}_eeg.vhdr", verbose="error")
    names = [c for c in raw.ch_names if c not in ("M1", "M2")]
    signals = raw.get_data(names, units="uV") - raw.get_data(["M1", "M2"], units="uV").mean(0)
    events = pd.read_csv(RAW / f"{stem}_events.tsv", sep="\t", encoding="utf-8-sig")
    # 120 trials: participant 1 has an extra game event after the common sequence (see unified.py).
    events = events[events["trial_type"].isin(WORDS[condition])].reset_index(drop=True).iloc[:120]
    reps, i, short = 3 if condition == "agu_trad" else 1, np.arange(120), condition.removeprefix("agu_")
    meta = pd.DataFrame({
        "trial_id": [f"{short}-{subject:02d}-{k:03d}" for k in i], "subject": subject, "session": session,
        "paradigm": "traditional" if reps == 3 else "game", "block": 1, "rep": i % reps, "order": i,
        "cue_group": [f"{short}-{subject:02d}-c{k:03d}" for k in i // reps], "word": events["trial_type"],
        "onset": events["sample"],
    })  # fmt: skip
    f = StreamFilter(500, len(names), mains=60)
    filtered = f.process(signals)
    first = np.round(meta["onset"] / f.step).astype(int)
    n = round(1.4 * f.sfreq)
    X = np.stack([filtered[:, k : k + n] for k in first]).astype(np.float32)
    # The 22-electrode cap has no FC5, CP5, FC6 or CP6. The same replacements as in unified.py.
    return dict(sfreq_in=500, mains=60, ch_names=names, fixed8=["F7", "F3", "T7", "P3", "Fz", "Cz", "F4", "P4"], X=X,
                meta=meta, boundaries=[], read=lambda _, a, b: signals[:, a:b],
                n_samples={session: signals.shape[1]})  # fmt: skip


def _bcic(subject):
    """The release is separate shuffled epochs, so each epoch is filtered alone and replayed alone."""
    epochs, rows = [], []
    for run, split in enumerate(("train", "validation", "test")):
        stem = RAW / f"nm000113/sub-{subject:02d}/eeg/sub-{subject:02d}_task-imaginedSpeech_run-{run:02d}"
        raw = mne.io.read_raw_edf(f"{stem}_eeg.edf", verbose="error")
        x = raw.get_data(units="uV")
        for r in pd.read_csv(f"{stem}_events.tsv", sep="\t", encoding="utf-8-sig").itertuples():
            epochs.append(x[:, r.sample : r.sample + EPOCH_BCIC])
            rows.append({"word": r.trial_type, "official_split": split})
    meta = pd.DataFrame(rows).assign(subject=subject, session=1, block=1, paradigm="imagined", rep=0,
                                     order=np.arange(len(rows)))  # fmt: skip
    # Epochs of one cue share samples. Without the cue groups a split would leak, so there is no fallback.
    found = load_unified("bcic", subject)[1]
    if found["word"].tolist() != meta["word"].tolist():
        raise ValueError(f"bcic participant {subject}: the cue groups do not match the released epochs")
    for column in ("trial_id", "cue_group", "rep", "order"):
        meta[column] = found[column].to_numpy()
    by_cue = np.lexsort([meta["rep"], meta["cue_group"].map(meta.groupby("cue_group")["order"].min())])
    meta = meta.iloc[by_cue].reset_index(drop=True)
    epochs = np.stack(epochs)[by_cue]
    meta["onset"] = np.arange(len(meta)) * EPOCH_BCIC
    X = np.stack([StreamFilter(256, 64, mains=60).process(e) for e in epochs]).astype(np.float32)
    joined = epochs.transpose(1, 0, 2).reshape(64, -1)
    fixed = ["F7", "FC5", "T7", "CP5", "Fz", "Cz", "FC6", "CP6"]
    return dict(sfreq_in=256, mains=60, ch_names=raw.ch_names, fixed8=fixed, X=X, meta=meta,
                read=lambda _, a, b: joined[:, a:b], n_samples={1: joined.shape[1]},
                boundaries=meta["onset"].tolist())  # fmt: skip


@lru_cache(maxsize=2)
def load_participant(condition, subject):
    if condition not in CONDITIONS or subject not in SUBJECTS[condition]:
        raise ValueError(f"unknown recording: {condition!r}, participant {subject!r}")
    if condition == "ds_inner":
        parts = _ds_inner(subject)
    elif condition == "bcic":
        parts = _bcic(subject)
    else:
        parts = _aguilera(subject, condition)
    parts["meta"] = _finish(parts["meta"], condition)
    return Participant(condition=condition, subject=subject, **parts)
