"""One neurofeedback session as a list of timed events. SIMULATION ONLY: the signal is synthetic.

A simulated learner proves that the software works. It says nothing about people.
"""

import json
import time
from dataclasses import asdict, dataclass

import numpy as np

from src.neurofeedback.decoder import FeedbackDecoder, UpdateRule, features
from src.neurofeedback.schedule import CUE_S, REST_S, SYMBOLS, check_balance, make_schedule
from src.decoding.models import ShrinkageLDA
from src.preprocessing.loader import DERIVED

LOGS = DERIVED / "neurofeedback"
LABEL = "simulation"
CONDITIONS = {
    "feedback": "Feedback from the decoder",
    "practice": "Ordinary practice, no feedback",
    "sham": "Yoked sham: feedback of another simulated person",
}
SHAM_NOTE = "Sham feedback deceives the participant. It needs approval from an ethics committee and a debriefing."


@dataclass(frozen=True)
class Config:
    seed: int = 1
    words: tuple = ("avanzar", "retroceder")
    condition: str = "feedback"
    mode: str = "static"
    every: int = 4
    memory: int | None = None
    imagery_s: float = 3.0
    trials_per_word: int = 4
    cue_only_per_word: int = 1
    cycles: int = 1
    effect: float = 0.02  # synthetic change of alpha and beta amplitude; the same in all conditions
    gain: float = 0.0  # added to the effect across the session; the same in all conditions
    cue_response: float = 6.0  # microvolts, synthetic response to the symbol
    sham_note_read: bool = False
    simulation: bool = True

    def __post_init__(self):
        if self.simulation is not True:
            raise ValueError("this software runs simulations only; a session with a person needs ethics approval first")
        if self.condition not in CONDITIONS:
            raise ValueError(f"unknown condition: {self.condition!r}")
        if self.condition == "sham" and not self.sham_note_read:
            raise PermissionError(SHAM_NOTE)


class Synthetic:
    """8 EEG, 2 EOG and 2 EMG channels at 128 Hz. Words change alpha and beta power; symbols evoke a short response."""

    ch_names = ["F7", "FC5", "T7", "CP5", "Fz", "Cz", "FC6", "CP6", "HEOG", "VEOG", "EMG1", "EMG2"]
    ch_types = ["eeg"] * 8 + ["eog"] * 2 + ["emg"] * 2
    sfreq = 128

    def __init__(self, config, n_trials):
        self.config, self.n = config, n_trials
        fixed = np.random.default_rng([config.seed, 1])
        self.word_map = fixed.normal(size=(len(config.words), 2, 8))
        self.symbol_map = dict(zip(SYMBOLS, fixed.normal(size=(len(SYMBOLS), 12))))
        self.rng = np.random.default_rng([config.seed, 2])

    def trial(self, row):
        """Signal from the cue to the end of the imagery period, or of the same period after a cue-only trial."""
        before = CUE_S + row["delay_s"]
        n = round((before + row["imagery_s"]) * self.sfreq)
        t = np.arange(n) / self.sfreq
        x = np.cumsum(self.rng.normal(size=(12, n)), 1) * 0.6 + self.rng.normal(scale=3, size=(12, n))
        size = self.config.effect + self.config.gain * row["trial"] / self.n
        active = (t >= before) * (row["kind"] == "imagery")
        for b, hz in enumerate((10, 20)):
            phase = self.rng.uniform(0, 2 * np.pi, (8, 1))
            strength = 1 + size * self.word_map[self.config.words.index(row["word"]), b][:, None] * active
            x[:8] += 5 * strength * np.sin(2 * np.pi * hz * t + phase)
        response = np.exp(-(((t - 0.25) / 0.08) ** 2)) * self.config.cue_response
        return x + self.symbol_map[row["symbol"]][:, None] * response


class Session:
    """``run()`` yields events with ``t``, the session time in seconds. The caller decides how fast to show them."""

    def __init__(self, config, donor=None):
        self.config = config
        self.schedule = make_schedule(config.seed, config.words, config.trials_per_word, config.cue_only_per_word,
                                      config.imagery_s, config.cycles)  # fmt: skip
        self.balance = check_balance(self.schedule)
        self.source = Synthetic(config, len(self.schedule))
        self.decoder = FeedbackDecoder(self.source.ch_names, self.source.ch_types, self.source.sfreq, config.words,
                                       UpdateRule(config.mode, config.every, config.memory))  # fmt: skip
        if (config.condition == "sham") != (donor is not None):
            raise ValueError("a donor session belongs to the sham condition, and only to it")
        self.donor = donor  # list of feedback curves
        self.rows, self.feedback, self.features, self.peripheral = [], [], [], []

    def run(self):
        t, block = 0.0, None
        n_blocks = int(self.schedule["block"].max())
        for row in self.schedule.to_dict("records"):
            if row["block"] != block:
                block = row["block"]
                yield dict(type="block", t=t, block=block, of=n_blocks, phase=row["phase"], mapping=row["mapping"],
                           trials=int((self.schedule["block"] == block).sum()), label=LABEL)  # fmt: skip
                t += 3.0
            x = self.source.trial(row)
            start = round((CUE_S + row["delay_s"]) * self.source.sfreq)
            imagery = x[:, start:]
            yield dict(type="cue", t=t, symbol=row["symbol"], trial=row["trial"])
            yield dict(type="wait", t=t + CUE_S)
            go = t + CUE_S + row["delay_s"]
            p = self.decoder.windows(row["trial"], imagery)
            if row["kind"] == "imagery":
                yield dict(type="go", t=go, imagery_s=row["imagery_s"])
                shown = self._shown(row, p)
                for i, value in enumerate(shown):  # window i ends 1 s + i * 0.25 s after the go signal
                    yield dict(type="feedback", t=go + 1 + 0.25 * i, value=value)
            t = go + row["imagery_s"]
            yield self._finish(row, imagery, p, t)
            t += REST_S
        yield dict(type="end", t=t, summary=self.summary(), label=LABEL)

    def _shown(self, row, p):
        """The curve on the screen. Practice, calibration and test trials show none."""
        if row["phase"] != "training" or self.config.condition == "practice" or p is None:
            return []
        value, curve = 1 / len(self.config.words), []
        for q in p[:, self.config.words.index(row["word"])]:
            value = 0.5 * value + 0.5 * float(q)
            curve.append(value)
        if self.config.condition == "sham":
            curve = self.donor[len(self.feedback) % len(self.donor)][: len(curve)]
        self.feedback.append(curve)
        return curve

    def _finish(self, row, imagery, p, t):
        mean = None if p is None else p.mean(0)
        guess = None if p is None else self.config.words[int(mean.argmax())]
        done = row | dict(label=LABEL, condition=self.config.condition, mode=self.config.mode, prediction=guess,
                          correct=None if p is None else guess == row["word"],
                          p_word=None if p is None else float(mean[self.config.words.index(row["word"])]),
                          classifier_version=len(self.decoder.updates), updated=False)  # fmt: skip
        self.features.append(features(imagery[self.decoder.picks], self.source.sfreq).mean(0).round(4).tolist())
        others = [i for i, k in enumerate(self.source.ch_types) if k != "eeg"]
        self.peripheral.append(features(imagery[others], self.source.sfreq))
        if row["kind"] == "imagery" and row["phase"] != "test":
            done["updated"] = self.decoder.learn(row["trial"], imagery, row["word"], row["phase"])
        self.rows.append(done)
        return dict(type="trial", t=t, row=done)

    def summary(self):
        """Accuracy of predictions that were made before the decoder learned from the trial."""

        def share(keep):
            hits = [r["correct"] for r in self.rows if keep(r) and r["correct"] is not None]
            return dict(accuracy=float(np.mean(hits)) if hits else None, n=len(hits))

        imagery = lambda r: r["kind"] == "imagery"  # noqa: E731
        out = dict(training=share(lambda r: imagery(r) and r["phase"] == "training"),
                   held_out_mapping=share(lambda r: imagery(r) and r["phase"] == "test"),
                   cue_only=share(lambda r: r["kind"] == "cue_only"),
                   eye_and_muscle_only=self._peripheral_control(), chance=1 / len(self.config.words),
                   updates=len(self.decoder.updates), balance=self.balance)  # fmt: skip
        return out

    def _peripheral_control(self):
        """A separate classifier on EOG and EMG. It is trained before the test phase and never gives feedback."""
        code = {w: i for i, w in enumerate(self.config.words)}
        groups = {True: [], False: []}
        for r, f in zip(self.rows, self.peripheral):
            if r["kind"] == "imagery":
                groups[r["phase"] == "test"].append((f, code[r["word"]]))
        X = np.concatenate([f for f, _ in groups[False]])
        model = ShrinkageLDA().fit(X, np.concatenate([np.full(len(f), y) for f, y in groups[False]]))
        hits = [model.predict_proba(f).mean(0).argmax() == y for f, y in groups[True]]
        return dict(accuracy=float(np.mean(hits)), n=len(hits))

    def save(self, folder=LOGS):
        """JSON lines: the settings, then one line for each trial with its features, then the summary."""
        folder.mkdir(parents=True, exist_ok=True)
        name = f"{LABEL}_nf_{self.config.condition}_{self.config.mode}_seed{self.config.seed}_{time.strftime('%Y%m%dT%H%M%S')}"
        lines = [dict(type="settings", label=LABEL, **asdict(self.config), channels=self.source.ch_names,
                      decoder_channels=[self.source.ch_names[i] for i in self.decoder.picks])]  # fmt: skip
        lines += [r | dict(type="trial", features=f) for r, f in zip(self.rows, self.features)]
        lines += [dict(type="summary", label=LABEL, **self.summary())]
        path = folder / f"{name}.jsonl"
        path.write_text("".join(json.dumps(line) + "\n" for line in lines))
        return path


def make_session(config):
    """A session, with a simulated donor for the sham condition."""
    donor = None
    if config.condition == "sham":
        other = Session(Config(**asdict(config) | dict(condition="feedback", seed=config.seed + 1000)))
        for _ in other.run():
            pass
        donor = other.feedback
    return Session(config, donor)
