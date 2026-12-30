"""Read processed trials, electrode montages, and the causal filter used by the `causal` config."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

DERIVED = Path(__file__).resolve().parents[2] / "data/derived"
WORDS = ("arriba", "abajo", "derecha", "izquierda")
# Seconds from trigger 42. In the recordings the triangle is on screen from 0.55 to 1.10 s, not 0.5 to 1.0 s
# (documentation/dataset.md), so "action" still contains its last 0.1 s and "late_action" does not.
WINDOWS = {
    "precue": (-1.0, 0.5),
    "cue": (0.5, 1.0),
    "action": (1.0, 3.5),
    "late_action": (1.5, 3.5),
    "end_action": (2.5, 3.5),  # methodology amendment 9: cue response gone after the high-pass filter
}

EEG_CHANNELS = [f"{bank}{i}" for bank in "ABCD" for i in range(1, 33)]
EXG_CHANNELS = [f"EXG{i}" for i in range(3, 9)]

# 10-10 site -> nearest BioSemi-128 electrode by angle on MNE's biosemi64 and biosemi128 templates, which share one
# sphere. Largest distance 12.0 degrees (P9, P10); every site of the 32, 16 and 8 sets is within 8.4 degrees.
# tests/test_data.py recomputes it.
SITES = {
    "Fp1": "C29", "AF7": "C30", "AF3": "C27", "F1": "C25", "F3": "D4", "F5": "D6", "F7": "D7", "FT7": "D8",
    "FC5": "D10", "FC3": "D12", "FC1": "C24", "C1": "D14", "C3": "D19", "C5": "D21", "T7": "D23", "TP7": "D24",
    "CP5": "D26", "CP3": "D28", "CP1": "D17", "P1": "A5", "P3": "A7", "P5": "D30", "P7": "D31", "P9": "D32",
    "PO7": "A10", "PO3": "A17", "O1": "A15", "Iz": "A25", "Oz": "A23", "POz": "A21", "Pz": "A19", "CPz": "A3",
    "Fpz": "C17", "Fp2": "C16", "AF8": "C8", "AF4": "C14", "AFz": "C19", "Fz": "C21", "F2": "C12", "F4": "C4",
    "F6": "C6", "F8": "C7", "FT8": "B27", "FC6": "B29", "FC4": "B31", "FC2": "B32", "FCz": "C23", "Cz": "A1",
    "C2": "B20", "C4": "B22", "C6": "B24", "T8": "B26", "TP8": "B14", "CP6": "B16", "CP4": "B18", "CP2": "B19",
    "P2": "A32", "P4": "B4", "P6": "B12", "P8": "B11", "P10": "B10", "PO8": "B7", "PO4": "A30", "O2": "A28",
}  # fmt: skip
# 8: left inferior frontal (F7, FC5), left temporal and temporo-parietal (T7, CP5), right mirrors of FC5 and CP5 to show
# whether an effect is left-sided (FC6, CP6), and the midline near the supplementary motor area (Fz, Cz). All are on
# ordinary 32-channel caps. Reasoning in documentation/dataset.md.
SITES_8 = ["F7", "FC5", "T7", "CP5", "Fz", "Cz", "FC6", "CP6"]
SITES_16 = SITES_8 + ["F3", "F4", "F8", "C3", "C4", "T8", "Pz", "Oz"]
SITES_32 = SITES_16 + [
    "Fp1",
    "Fp2",
    "AF3",
    "AF4",
    "FC1",
    "FC2",
    "CP1",
    "CP2",
    "P3",
    "P4",
    "P7",
    "P8",
    "PO3",
    "PO4",
    "O1",
    "O2",
]  # fmt: skip  (the BioSemi 32-channel cap)
MONTAGES = {
    128: EEG_CHANNELS,
    64: list(SITES.values()),
    32: [SITES[s] for s in SITES_32],
    16: [SITES[s] for s in SITES_16],
    8: [SITES[s] for s in SITES_8],
}

# The eye electrodes are not wired the same way in every participant. HEOG_SIGN[subject] * (EXG3 - EXG4) is positive for
# gaze to the right, VEOG_SIGN[subject] * (EXG6 - EXG5) for gaze up and for blinks. Derived from correlations with scalp
# electrodes, without word labels; `describe.electrode_signs` recomputes them (documentation/dataset.md).
HEOG_SIGN = {1: 1, 2: -1, 3: -1, 4: 1, 5: -1, 6: 1, 7: 1, 8: -1, 9: -1, 10: -1}
VEOG_SIGN = {subject: -1 if subject == 6 else 1 for subject in range(1, 11)}
# Participants who received the same word order: 5 and 9 in all 15 runs, 4 and 6 in session 1 and runs 1-2 of session 2.
TWINS = {4: 6, 6: 4, 5: 9, 9: 5}

PICKS = {"eeg": EEG_CHANNELS, "eog": EXG_CHANNELS[:4], "emg": EXG_CHANNELS[4:]}


def load_trials(config="model", condition="inner", subjects=None, window="action", picks="eeg"):
    """X float32 (n, channels, times) in microvolts, meta DataFrame (index 0..n-1), info dict.

    condition: a condition name, or None for all. window: a WINDOWS name or (start, stop) in seconds, stop excluded.
    picks: "eeg", "eog" (EXG3-6), "emg" (EXG7-8) or a list of channel names, which sets the channel order.
    """
    meta = pd.read_csv(DERIVED / config / "trials.csv")
    if subjects is not None:
        meta = meta[meta["subject"].isin(subjects)]
    if condition is not None:
        meta = meta[meta["condition"] == condition]
    if meta.empty:
        raise ValueError(f"no trials for condition={condition!r}, subjects={subjects!r}")
    start, stop = WINDOWS[window] if isinstance(window, str) else window
    names = PICKS[picks] if isinstance(picks, str) else list(picks)
    if unknown := set(names) - set(EEG_CHANNELS + EXG_CHANNELS):
        raise ValueError(f"unknown channels: {sorted(unknown)}")
    groups = {k: g for k, g in (("eeg", EEG_CHANNELS), ("exg", EXG_CHANNELS)) if set(g) & set(names)}
    order = [sum(groups.values(), []).index(n) for n in names]

    blocks = []
    for (subject, session), rows in meta.groupby(["subject", "session"], sort=False):
        with np.load(DERIVED / config / f"sub-{subject:02d}_ses-{session:02d}.npz") as z:
            index = pd.Index(z["trial_id"]).get_indexer(rows["trial_id"])
            assert (index >= 0).all(), f"trials.csv and the npz of sub-{subject} ses-{session} do not match"
            times, sfreq = z["times"], float(z["sfreq"])
            keep = (times >= start) & (times < stop)
            blocks.append(np.concatenate([z[k][index][..., keep] for k in groups], axis=1)[:, order])
    info = dict(sfreq=sfreq, ch_names=names, times=times[keep])
    return np.concatenate(blocks), meta.reset_index(drop=True), info


class CausalFilter:
    """Causal 0.5-40 Hz band-pass with a 50 Hz notch, decimated to 128 Hz. Filter state is kept between chunks.

    Input is already referenced; output has the unit of the input. The first output sample is the first input sample.
    """

    SFREQ_OUT = 128
    STOP_HZ, STOP_DB = 60, 60  # everything that could alias (64 Hz and up) is at least 60 dB down

    def __init__(self, sfreq_in, n_channels):
        self.step = int(sfreq_in // self.SFREQ_OUT)
        if self.step * self.SFREQ_OUT != sfreq_in:
            raise ValueError(f"sfreq_in must be a multiple of {self.SFREQ_OUT} Hz, got {sfreq_in}")
        self.sos = np.concatenate(
            [
                signal.butter(2, 0.5, "highpass", fs=sfreq_in, output="sos"),
                signal.tf2sos(*signal.iirnotch(50, Q=30, fs=sfreq_in)),
                signal.cheby2(8, self.STOP_DB, self.STOP_HZ, fs=sfreq_in, output="sos"),
            ]
        )
        self.n_channels = n_channels
        self.state = None
        self.seen = 0

    def process(self, chunk):
        chunk = np.asarray(chunk, dtype=np.float64)
        if chunk.ndim != 2 or chunk.shape[0] != self.n_channels:
            raise ValueError(f"expected ({self.n_channels}, n) samples, got {chunk.shape}")
        if chunk.shape[1] == 0:
            return chunk
        if self.state is None:  # start settled at the first sample: the electrode offset is tens of millivolts
            self.state = signal.sosfilt_zi(self.sos)[:, None, :] * chunk[None, :, :1]
        filtered, self.state = signal.sosfilt(self.sos, chunk, axis=1, zi=self.state)
        first = -self.seen % self.step
        self.seen += chunk.shape[1]
        return filtered[:, first :: self.step]
