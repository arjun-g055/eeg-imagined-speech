"""Replay of a recorded session as a simulated stream. No Streamlit here, so tests can run it.

Each step takes one 125 ms chunk of raw samples, filters it with the causal filter, and classifies a trial once its
whole `action` window has passed. Research prototype, not a medical device.
"""

import json
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import torch

from src.models.networks import build
from src.preprocessing.events import SFREQ_RAW, bdf_path
from src.preprocessing.loader import DERIVED, EEG_CHANNELS, WINDOWS, WORDS, CausalFilter

CHECKPOINTS = Path(__file__).resolve().parents[1] / "checkpoints/demo"
CHUNK = 128  # raw samples: 125 ms
WARM_UP_S = 30  # filtered before the first trial, so that the 0.5 Hz high-pass has settled
KEEP_S = 6  # filtered signal kept in memory


class Classifier:
    """The network in checkpoints/demo/<condition>.pt, with the temperature found on its validation run."""

    def __init__(self, condition, folder=CHECKPOINTS):
        saved = torch.load(folder / f"{condition}.pt", weights_only=True)
        self.info = json.loads((folder / f"{condition}.json").read_text())
        self.mean, self.std = saved["mean"], saved["std"]
        self.net = build(self.info["model"], self.info["n_channels"], self.info["n_times"])
        self.net.load_state_dict(saved["state_dict"])
        self.net.eval()

    @torch.no_grad()
    def __call__(self, x):
        """Class probabilities of one trial (channels, times) in microvolts."""
        x = (torch.from_numpy(np.asarray(x, dtype=np.float32))[None] - self.mean) / self.std
        return (self.net(x)[0] / self.info["temperature"]).softmax(0).numpy()


class Recording:
    """Raw samples and trials of one condition in one session, read from disk as the replay needs them."""

    def __init__(self, subject, session, condition):
        self.raw = mne.io.read_raw_bdf(bdf_path(subject, session), verbose="error")
        self.channels = [self.raw.ch_names.index(c) for c in [*EEG_CHANNELS, "EXG1", "EXG2"]]
        self.n_samples = self.raw.n_times
        events = pd.read_csv(DERIVED / "events.csv")
        mine = (events["subject"] == subject) & (events["session"] == session) & (events["condition"] == condition)
        self.trials = events[mine].reset_index(drop=True)

    def read(self, start, stop):
        x = self.raw.get_data(self.channels, start, stop, units="uV", verbose="error")
        return x[:128] - x[128:].mean(0)


@dataclass
class Replay:
    source: object  # has n_samples, trials (trial_id, label, onset in raw samples) and read(start, stop)
    classify: object
    history: list = field(default_factory=list)
    filter_ms: list = field(default_factory=list)
    inference_ms: list = field(default_factory=list)

    def __post_init__(self):
        step = SFREQ_RAW // CausalFilter.SFREQ_OUT
        # A start on the 128 Hz grid gives the same sampling instants as the offline `causal` files.
        start = max(0, int(self.source.trials["onset"].min()) - WARM_UP_S * SFREQ_RAW)
        self.position = start - start % step
        self.step = step
        self.first = self.position // step  # index of buffer[:, 0] on the 128 Hz grid
        first_chunk = self.source.read(self.position, self.position + CHUNK)
        self.filter = CausalFilter(SFREQ_RAW, len(first_chunk))
        self.buffer = np.empty((len(first_chunk), 0))
        # Run the warm-up now, so the replay opens 3 s before the first trial.
        while self.position < self.source.trials["onset"].min() - 3 * SFREQ_RAW:
            self.advance()

    @property
    def seconds(self):
        return self.position / SFREQ_RAW

    @property
    def finished(self):
        return len(self.history) == len(self.source.trials) or self.position >= self.source.n_samples

    def advance(self):
        """Take one chunk. Returns the new history row if it completed a trial, otherwise None."""
        stop = min(self.position + CHUNK, self.source.n_samples)
        chunk = self.source.read(self.position, stop)
        began = time.perf_counter()
        filtered = self.filter.process(chunk)
        self.filter_ms.append(1000 * (time.perf_counter() - began))
        self.position = stop
        self.buffer = np.concatenate([self.buffer, filtered], axis=1)
        extra = self.buffer.shape[1] - KEEP_S * CausalFilter.SFREQ_OUT
        if extra > 0:
            self.buffer, self.first = self.buffer[:, extra:], self.first + extra

        if len(self.history) == len(self.source.trials):
            return None
        trial = self.source.trials.iloc[len(self.history)]
        begin, end = (round(s * CausalFilter.SFREQ_OUT) for s in WINDOWS["action"])
        onset = int(np.round(trial["onset"] / self.step)) - self.first
        if self.buffer.shape[1] < onset + end:
            return None
        began = time.perf_counter()
        proba = self.classify(self.buffer[:, onset + begin : onset + end])
        self.inference_ms.append(1000 * (time.perf_counter() - began))
        truth, guess = int(trial["label"]), int(np.argmax(proba))
        row = {"trial_id": trial["trial_id"], "truth": WORDS[truth], "prediction": WORDS[guess],
               "correct": truth == guess} | dict(zip(WORDS, map(float, proba)))  # fmt: skip
        self.history.append(row)
        row["running_accuracy"] = float(np.mean([r["correct"] for r in self.history]))
        return row

    def now(self):
        """(phase, true word) at the current position, from the recorded triggers."""
        started = self.source.trials[self.source.trials["onset"] <= self.position]
        if started.empty:
            return "before the first trial", None
        t = started.iloc[-1]
        phase = "concentration"
        for column, name in (("cue", "cue on screen"), ("action", "action"), ("relax", "relax"), ("rest", "rest")):
            if self.position >= t.get(column, np.nan):  # False for a missing trigger
                phase = name
        return phase, WORDS[int(t["label"])]


@cache
def spanish_voice():
    """Name of an installed Spanish `say` voice, "" for the default voice, None where `say` does not exist."""
    if not shutil.which("say"):
        return None
    lines = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout.splitlines()
    return next((line.split(" es_")[0].strip() for line in lines if " es_" in line), "")


def speak(word):
    """Say the word without waiting. Does nothing where `say` is missing."""
    voice = spanish_voice()
    if voice is not None:
        subprocess.Popen(["say", *(["-v", voice] if voice else []), word], stderr=subprocess.DEVNULL)
