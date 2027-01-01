"""Adaptive stopping: when is the evidence good enough to speak? The rule is the same for live use and for evaluation."""

from collections import deque

import numpy as np
from scipy.stats import binomtest

from src.vocoder.protocol import WINDOW, window_count, window_start, SFREQ

MIN_WINDOWS = 3  # a decision needs this many accepted windows, and the last ones must agree
PRECISION, FALSE_ALARMS, ALPHA = 0.80, 0.10, 0.01  # what a threshold must show on validation trials
GRID = np.round(np.arange(0.55, 0.995, 0.01), 2)
STATES = ("resting", "collecting evidence", "speaking", "withholding a prediction")


class Attempt:
    """Evidence of one imagined word. ``step`` takes each window once, in time order."""

    def __init__(self, n_words, threshold, intent_threshold, maximum, rule="adaptive"):
        if rule not in ("adaptive", "fixed"):
            raise ValueError("the rule is adaptive or fixed")
        self.threshold, self.intent_threshold, self.maximum, self.rule = threshold, intent_threshold, maximum, rule
        self.seen, self.p, self.intent, self.decision, self.reason = 0, [], [], None, None
        self.n_words = n_words

    @property
    def mean(self):
        return np.mean(self.p, 0) if self.p else np.full(self.n_words, 1 / self.n_words)

    @property
    def elapsed_s(self):
        return (window_start(self.seen - 1) + WINDOW) / SFREQ if self.seen else 0.0

    def _missing(self):
        """Why the evidence does not permit speech now, or None."""
        if self.threshold is None or self.intent_threshold is None:
            return "no threshold passed validation"
        if len(self.p) < MIN_WINDOWS:
            return "too few windows without artifacts"
        if np.mean(self.intent) < self.intent_threshold:
            return "no clear speech intention"
        if self.mean.max() < self.threshold:
            return "confidence below the threshold"
        # A decision at the end has one chance only, so the agreement of the last windows is a condition of adaptive stopping alone.
        if self.rule == "adaptive" and any(q.argmax() != self.mean.argmax() for q in self.p[-MIN_WINDOWS:]):
            return "the last windows do not agree"
        return None

    def step(self, p, intent, rejected=False):
        """Returns True when the attempt has ended. ``decision`` is then a word index, or None for no speech."""
        if self.reason:
            raise RuntimeError("this attempt has ended")
        self.seen += 1
        if not rejected:
            self.p.append(np.asarray(p, float))
            self.intent.append(float(intent))
        last = self.seen >= self.maximum
        if self.rule == "adaptive" or last:
            missing = self._missing()
            if missing is None:
                self.decision, self.reason = int(self.mean.argmax()), "threshold reached"
            elif last:
                self.reason = missing
        return self.reason is not None


def run_trial(P, intent, rejected, threshold, intent_threshold, rule="adaptive"):
    """One stored trial: P (windows, words)."""
    a = Attempt(P.shape[1], threshold, intent_threshold, len(P), rule)
    for p, i, r in zip(P, intent, rejected):
        if a.step(p, i, r):
            break
    return a


def fit_intent_threshold(speech, quiet):
    """Lowest threshold on the trial mean that keeps false alarms at 10 % or less in each group of ``quiet``.

    ``quiet`` has the rest trials and the cue-only trials as separate groups. None if the threshold does not also find at
    least half of the imagined trials.
    """
    quiet = [q for q in quiet if len(q)]
    if not len(speech) or not quiet:
        return None
    for t in GRID:
        if all(np.mean(np.asarray(q) >= t) <= FALSE_ALARMS for q in quiet):
            return float(t) if np.mean(np.asarray(speech) >= t) >= 0.5 else None
    return None


def fit_threshold(words, quiet, intent_threshold, rule="adaptive"):
    """Lowest confidence threshold whose spoken words pass on validation trials. None if no threshold passes.

    ``words``: list of (P, intent, rejected, true index). ``quiet``: one list for the rest trials and one for the cue-only
    trials, without a word. It must have 80 % correct spoken words, a binomial test against guessing with p < 0.01, and
    speech in at most 10 % of the trials of each quiet list. The same trials chose the network and the threshold, so the
    true error rate of this rule is higher than 1 %.
    """
    if intent_threshold is None:
        return None
    for t in GRID:
        out = [(run_trial(P, i, r, t, intent_threshold, rule).decision, y) for P, i, r, y in words]
        spoken = [(d, y) for d, y in out if d is not None]
        right = sum(d == y for d, y in spoken)
        if not spoken or right / len(spoken) < PRECISION:
            continue
        if binomtest(right, len(spoken), 1 / words[0][0].shape[1], "greater").pvalue >= ALPHA:
            continue
        if all(np.mean([run_trial(*o, t, intent_threshold, rule).decision is not None for o in part]) <= FALSE_ALARMS for part in quiet if part):
            return float(t)
    return None


class Listener:
    """Continuous use without cues. The speech-intention classifier opens an attempt; the attempt decides."""

    def __init__(self, words, threshold, intent_threshold, imagery_s=5.0):
        self.words, self.threshold, self.intent_threshold = list(words), threshold, intent_threshold
        self.maximum = window_count(round(imagery_s * SFREQ))
        self.recent, self.attempt, self.state, self.hold, self.rearm = deque(maxlen=MIN_WINDOWS + 2), None, "resting", 0, True

    def step(self, p, intent, rejected=False):
        """One window. Returns the state for the dashboard; ``ended`` is True once for each attempt."""
        # A rejected window also takes a place, or old values would stay and open an attempt after a long artifact.
        self.recent.append(None if rejected else float(intent))
        known = [v for v in self.recent if v is not None][-MIN_WINDOWS:]
        level = float(np.mean(known)) if known else 0.0
        active = self.intent_threshold is not None and len(known) == MIN_WINDOWS and level >= self.intent_threshold
        ended = False
        if self.state != "collecting evidence":
            self.hold -= 1
            # One imagined word must not be spoken twice: the intention must stop first, or five seconds must pass.
            self.rearm = self.rearm or (len(known) == MIN_WINDOWS and not active) or self.hold <= 4 - self.maximum
            if self.hold <= 0:
                self.state = "resting"
                if active and self.rearm:
                    self.attempt = Attempt(len(self.words), self.threshold, self.intent_threshold, self.maximum)
                    self.state, self.rearm = "collecting evidence", False
        if self.state == "collecting evidence":
            ended = self.attempt.step(p, intent, rejected)
            if ended:
                self.state = "withholding a prediction" if self.attempt.decision is None else "speaking"
                self.hold = 5  # 1.25 s on the screen
        a = self.attempt
        show = a is not None and self.state != "resting"
        return dict(state=self.state, ended=ended, intention=level, count=a.seen if show else 0, accepted=len(a.p) if show else 0,
                    elapsed_s=a.elapsed_s if show else 0.0, evidence=a.mean.tolist() if show else None,
                    word=self.words[a.decision] if ended and a.decision is not None else None, reason=a.reason if ended else None)  # fmt: skip
