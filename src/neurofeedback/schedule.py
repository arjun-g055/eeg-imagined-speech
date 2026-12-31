"""Trial schedules in which no cue symbol predicts a word. One seed gives one schedule.

A block shows one set of symbols with one mapping to the words. Each phase uses each of its symbol sets with every
rotation of the mapping, so across the phase each symbol stands for each word equally often. The test phase uses a
symbol set that no earlier phase showed.
"""

import numpy as np
import pandas as pd

SYMBOLS = ["circle", "square", "triangle", "diamond", "star", "cross", "pentagon", "hexagon", "ring"]
DELAYS = (0.5, 1.0, 1.5, 2.0)  # seconds from the end of the cue to the go signal
GO = "white ring"  # one signal for all words
CUE_S, REST_S = 1.0, 1.5


def _shuffle(rng, items, limit=3, key=lambda t: t):
    """A random order without a run longer than ``limit``."""
    for _ in range(1000):
        order = [items[i] for i in rng.permutation(len(items))]
        keys = [key(t) for t in order]
        if all(len(set(keys[i : i + limit + 1])) > 1 for i in range(len(keys) - limit)):
            return order
    raise ValueError("no order without long runs; use more trials in a block")


def make_schedule(seed, words, trials_per_word=8, cue_only_per_word=2, imagery_s=3.0, cycles=1):
    """One row for each trial: phase, block, trial, word, symbol, kind, delay_s, imagery_s, mapping, symbol_set."""
    k = len(words)
    if not 2 <= k <= len(SYMBOLS) // 3 or len(set(words)) != k:
        raise ValueError(f"use 2 to {len(SYMBOLS) // 3} different words")
    if not 1.5 <= imagery_s <= 10:
        raise ValueError("the imagery period must be 1.5 to 10 s")
    if trials_per_word % len(DELAYS) or trials_per_word < 1 or cue_only_per_word < 0 or cycles < 1:
        raise ValueError(f"trials_per_word must be a multiple of {len(DELAYS)}")
    rng = np.random.default_rng(seed)
    names = rng.permutation(SYMBOLS)[: 3 * k].tolist()
    sets = {"A": names[:k], "B": names[k : 2 * k], "held-out": names[2 * k :]}
    phases = [("calibration", "AB")] + [("training", "AB")] * cycles + [("test", ["held-out"])]
    rows, block, previous = [], 0, None
    for phase, use in phases:
        plan = [(s, r) for s in use for r in range(k)]
        order = [plan[i] for i in rng.permutation(len(plan))]
        while order[0] == previous:  # two consecutive blocks never have the same mapping
            order = [plan[i] for i in rng.permutation(len(plan))]
        for symbol_set, rotation in order:
            block, previous = block + 1, (symbol_set, rotation)
            symbol = {w: sets[symbol_set][(i + rotation) % k] for i, w in enumerate(words)}
            trials = [("imagery", w, d) for w in words for d in DELAYS * (trials_per_word // len(DELAYS))]
            extra = rng.choice(DELAYS, cue_only_per_word)  # the same delays for each word
            trials += [("cue_only", w, float(d)) for w in words for d in extra]
            for kind, word, delay in _shuffle(rng, trials, key=lambda t: t[1]):
                rows.append(dict(phase=phase, block=block, trial=len(rows), word=word, symbol=symbol[word], kind=kind,
                                 delay_s=delay, imagery_s=imagery_s, go=GO, symbol_set=symbol_set,
                                 mapping=" ".join(f"{symbol[w]}={w}" for w in words)))  # fmt: skip
    return pd.DataFrame(rows)


def check_balance(schedule):
    """Largest difference from an equal share, for P(word | symbol) and P(word | delay), in each phase. Must be 0."""
    worst = {}
    for column in ("symbol", "delay_s"):
        imagery = schedule[schedule["kind"] == "imagery"]
        share = imagery.groupby(["phase", column])["word"].value_counts(normalize=True)
        worst[column] = float((share - 1 / schedule["word"].nunique()).abs().max())
    return worst
