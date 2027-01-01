"""The experimental protocol of the proposal: settings, trial order and group assignment. Times are in seconds."""

from dataclasses import asdict, dataclass

import numpy as np

SFREQ = 250
CHANNELS = ["F7", "FC5", "T7", "CP5", "Fz", "Cz", "FC6", "CP6"]  # the only inputs of a speech classifier
AUX = ["HEOG", "VEOG", "EMG1", "EMG2"]  # monitored, never decoded as speech
WINDOW = 250  # samples: one second
MODES = {"simulated": "Simulated EEG", "prerecorded": "Prerecorded real EEG", "live": "Live EEG acquisition"}
PHASES = ("calibration", "training", "evaluation")
GROUPS = ("neurofeedback", "control")
STRATEGIES = ("Natural", "Slower", "Stressed first syllable", "Steady rhythm")


@dataclass(frozen=True)
class Protocol:
    words: tuple = ("yes", "no", "help", "water")  # four candidates, set before the first session
    participants: int = 8
    calibration_sessions: int = 2
    training_sessions: int = 5
    evaluation_sessions: int = 1
    trials_per_word: int = 40  # in each session
    cue_only_per_word: int = 10  # in each calibration and evaluation session
    blocks: int = 4
    cue_s: float = 1.5
    blank_s: tuple = (2.0, 4.0)
    imagery_s: float = 5.0
    rest_s: float = 4.0
    instruction_s: float = 6.0

    def __post_init__(self):
        if self.participants < 2 or self.participants % 2:
            raise ValueError("use an even number of participants, so that the two groups are equal")
        if self.calibration_sessions < 2 or self.training_sessions < 0 or self.evaluation_sessions < 1:
            raise ValueError("the study needs two calibration sessions and one evaluation session or more")
        if len(self.words) != 4 or len({w.strip().lower() for w in self.words}) != 4 or not all(w.strip() for w in self.words):
            raise ValueError("give four different candidate words")
        if self.trials_per_word % self.blocks or self.trials_per_word < self.blocks or self.blocks < 2:
            raise ValueError("the trials of each word must divide equally into the blocks")
        if self.cue_only_per_word % 2 or self.cue_only_per_word < 2:
            raise ValueError("use an even number of cue-only trials for each word")
        if not 2 <= self.imagery_s <= 10 or not 1.5 <= self.rest_s <= 30 or not 0.5 <= self.cue_s <= 5:
            raise ValueError("a trial duration is outside its range")
        if not 0 < self.blank_s[0] < self.blank_s[1]:
            raise ValueError("the neutral interval needs a minimum and a larger maximum")

    def sessions(self, phase):
        return getattr(self, f"{phase}_sessions")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def window_start(k):
    """First sample of window k after the onset. 250 ms is 62.5 samples, so the steps are 62 and 63 in turn."""
    return 125 * k // 2


def window_count(n_samples):
    """Number of full one-second windows in ``n_samples``: 17 in five seconds."""
    k = 0
    while window_start(k) + WINDOW <= n_samples:
        k += 1
    return k


def _order(rng, items, limit=3):
    """A random order in which no word comes more than ``limit`` times in a row."""
    while True:
        order = [items[i] for i in rng.permutation(len(items))]
        if all(len(set(order[i : i + limit + 1])) > 1 for i in range(len(order) - limit)):
            return order


def make_schedule(protocol, phase, words, seed):
    """One dict for each trial. Imagined trials and cue-only trials are in separate blocks.

    The last imagined block of a calibration or training session is the validation block. An evaluation session has only
    test trials. A participant must know before the cue if they must not imagine, so cue-only trials have their own blocks.
    """
    if phase not in PHASES:
        raise ValueError(f"unknown phase: {phase!r}")
    rng = np.random.default_rng(seed)
    last = protocol.blocks - 1
    plan = [("imagery", protocol.trials_per_word // protocol.blocks, "validation" if b == last else "train") for b in range(protocol.blocks)]
    if phase != "training":
        half = protocol.cue_only_per_word // 2
        plan.insert(int(rng.integers(0, last + 1)), ("cue_only", half, "train"))
        plan.insert(len(plan) - int(rng.integers(0, 2)), ("cue_only", half, "validation"))
    rows = []
    for b, (kind, each, split) in enumerate(plan, 1):
        for word in _order(rng, [w for w in words for _ in range(each)]):
            rows.append(dict(trial=len(rows), block=b, kind=kind, word=word, split="test" if phase == "evaluation" else split,
                             blank_s=float(rng.uniform(*protocol.blank_s))))  # fmt: skip
    return rows


def assign_groups(ids, seed):
    """Equal groups in random order."""
    if len(ids) % 2:
        raise ValueError("equal groups need an even number of participants")
    groups = np.repeat(GROUPS, len(ids) // 2)
    return dict(zip(ids, np.random.default_rng(seed).permutation(groups).tolist()))
