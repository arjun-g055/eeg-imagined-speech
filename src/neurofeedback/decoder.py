"""The feedback decoder. It reads EEG channels only, and it learns from past labelled trials only."""

import re
from dataclasses import dataclass

import numpy as np

from src.decoding.core import BANDS, band_covariances, log_power
from src.decoding.models import ShrinkageLDA

NOT_EEG = re.compile(r"eog|emg|ecg|exg|gsr|resp|mouth|jaw|lip|chin", re.IGNORECASE)
USE_BANDS = [list(BANDS).index(b) for b in ("theta", "alpha", "beta")]


def eeg_only(ch_names, ch_types, channels=None):
    """Indices of the decoder channels. Raises if one of them is not EEG by its type or by its name."""
    if len(ch_names) != len(ch_types):
        raise ValueError("each channel needs a type")
    is_eeg = [t == "eeg" and not NOT_EEG.search(n) for n, t in zip(ch_names, ch_types)]
    wanted = [n for n, ok in zip(ch_names, is_eeg) if ok] if channels is None else list(channels)
    refused = [n for n in wanted if n not in ch_names or not is_eeg[ch_names.index(n)]]
    if refused or not wanted:
        raise ValueError(f"only EEG channels can enter the decoder, refused: {refused}")
    return [ch_names.index(n) for n in wanted]


def features(x, sfreq):
    """Log band power of the 1 s windows (step 0.25 s) of one trial: (windows, features)."""
    n, step = round(sfreq), round(sfreq / 4)
    windows = np.stack([x[:, i : i + n] for i in range(0, x.shape[1] - n + 1, step)])
    return log_power(band_covariances(windows, sfreq)[:, USE_BANDS]).reshape(len(windows), -1)


@dataclass(frozen=True)
class UpdateRule:
    mode: str = "static"  # "static": calibration trials only. "adaptive": training trials also
    every: int = 4  # new labelled trials between two updates
    memory: int | None = None  # newest trials that are kept; None keeps all
    min_per_word: int = 4  # trials of each word before the first fit

    def __post_init__(self):
        if self.mode not in ("static", "adaptive") or self.every < 1 or self.min_per_word < 2:
            raise ValueError(f"invalid update rule: {self}")
        if self.memory is not None and self.memory < 2 * self.min_per_word:
            raise ValueError("the memory is too short for the minimum number of trials")


class FeedbackDecoder:
    def __init__(self, ch_names, ch_types, sfreq, words, rule=UpdateRule(), channels=None):
        self.picks = eeg_only(list(ch_names), list(ch_types), channels)
        self.sfreq, self.words, self.rule = sfreq, list(words), rule
        self.trials, self.updates, self.model, self.new, self.fitted_to = [], [], None, 0, -1

    def learn(self, order, x, word, phase):
        """Add one finished trial. ``order`` must increase. Returns True after an update of the classifier."""
        if self.trials and order <= self.trials[-1][0]:
            raise ValueError("labelled trials must arrive in time order")
        if phase == "test":
            raise ValueError("test trials never train the decoder")
        if phase != "calibration" and self.rule.mode == "static":
            return False
        self.trials.append((order, features(x[self.picks], self.sfreq), self.words.index(word)))
        if self.rule.memory:
            self.trials = self.trials[-self.rule.memory :]
        self.new += 1
        counts = np.bincount([y for *_, y in self.trials], minlength=len(self.words))
        if self.new < self.rule.every or counts.min() < self.rule.min_per_word:
            return False
        X = np.concatenate([f for _, f, _ in self.trials])
        y = np.concatenate([np.full(len(f), k) for _, f, k in self.trials])
        self.model, self.new, self.fitted_to = ShrinkageLDA().fit(X, y), 0, order
        self.updates.append(order)
        return True

    def windows(self, order, x):
        """Word probabilities of each window of trial ``order``; None before the first fit."""
        if order <= self.fitted_to:
            raise ValueError("the decoder has already learned from this trial or from a later one")
        return None if self.model is None else self.model.predict_proba(features(x[self.picks], self.sfreq))
