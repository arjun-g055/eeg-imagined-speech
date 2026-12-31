"""Evidence accumulation over repeated decoder outputs. Research prototype. Not a medical device.

    params = fit(P_oof, y, fold)                          # out-of-fold predictions of the inner folds only
    acc = Accumulator(params)                             # or Accumulator(json.load(f))
    state = acc.update([0.4, 0.6]); acc.reset()           # one update for each observation, no future data

P has the shape (sequences, observations, classes). The evidence is a sum of calibrated log-likelihood ratios against
the class prior. For two classes and a discount of 1 this is Wald's sequential probability ratio test.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import log_softmax, softmax

RULES = ("single", "fixed", "majority", "adaptive")


def calibrated_log(P, params):
    """log of the calibrated class probabilities. Temperature scaling is the case bias = 0."""
    return log_softmax(params["slope"] * np.log(np.clip(P, 1e-9, 1)) + params["bias"], -1)


def posterior_paths(P, params):
    """(..., observations, classes) posterior after each observation. Row t uses observations 0..t only."""
    prior = np.log(params["prior"])
    # Repetitions of one cue share noise (drift, fatigue, overlapping samples). The plain sum counts that shared part
    # again at each observation and becomes too sure of itself, so one factor <= 1 scales the sum down.
    return softmax(prior + params["discount"] * np.cumsum(calibrated_log(P, params) - prior, -2), -1)


def _log_loss(logq, y):
    return -np.take_along_axis(logq, y[:, None], -1).mean()


def _fit_calibration(P, y, prior, platt):
    k = P.shape[-1]
    # The slope stays positive: a decoder below chance on the inner folds is not turned over.
    unpack = lambda v: {"slope": v[0], "bias": np.r_[0, v[1:]] if platt else np.zeros(k)}  # noqa: E731
    fit = minimize(lambda v: _log_loss(calibrated_log(P, unpack(v)), y), np.r_[1.0, np.zeros((k - 1) * platt)],
                   method="L-BFGS-B", bounds=[(0.01, 10)] + [(-3, 3)] * ((k - 1) * platt))  # fmt: skip
    p = unpack(fit.x)
    return {"slope": float(p["slope"]), "bias": p["bias"].tolist(), "prior": prior}


def fit(P, y, fold):
    """Calibration, discount and stop threshold from out-of-fold training predictions. Returns plain JSON values.

    ``fold`` is the inner fold of each sequence: it chooses temperature or Platt by leave-one-fold-out log loss.
    The threshold is the one whose mean count on training data is nearest to the middle, (1 + maximum) / 2. At both ends
    adaptive and fixed stopping are the same method, so the middle gives the comparison the most room. No accuracy
    enters this choice.
    """
    P, y, fold = np.asarray(P, float), np.asarray(y), np.asarray(fold)
    n, T, k = P.shape
    prior = (np.bincount(y, minlength=k) / n).tolist()
    if min(prior) == 0:
        raise ValueError("a class has no training sequence")
    flat, each, part = P.reshape(-1, k), np.repeat(y, T), np.repeat(fold, T)
    loss = {}
    for platt in (False, True):
        loss[platt] = np.mean([_log_loss(calibrated_log(flat[part == f], _fit_calibration(
            flat[part != f], each[part != f], prior, platt)), each[part == f]) for f in np.unique(part)])  # fmt: skip
    platt = bool(loss[True] < loss[False])
    params = _fit_calibration(flat, each, prior, platt) | {"calibration": "platt" if platt else "temperature"}

    def cost(d):  # all prefixes of 2 or more observations
        q = np.log(posterior_paths(P, params | {"discount": d}))[:, 1:]
        return _log_loss(q.reshape(-1, k), np.repeat(y, T - 1))

    # 1 / T is the exact value when all T observations are copies of one.
    params["discount"] = float(minimize_scalar(cost, bounds=(1 / T, 1), method="bounded").x) if T > 1 else 1.0
    best = posterior_paths(P, params).max(-1)
    params["threshold"] = threshold_for_count(best, (1 + T) / 2)
    params["maximum"] = T
    return params


def stop_counts(best, threshold):
    """Observations used by the adaptive rule, for (sequences, observations) highest posteriors."""
    hit = best >= threshold
    return np.where(hit.any(1), hit.argmax(1) + 1, best.shape[1])


def threshold_for_count(best, target):
    """Threshold whose mean count on these (training) sequences is nearest to ``target``."""
    grid = np.quantile(best, np.linspace(0, 1, 101))
    return float(grid[np.abs(np.array([stop_counts(best, t).mean() for t in grid]) - target).argmin()])


@dataclass
class State:
    posterior: list
    decision: int | None
    reason: str  # "waiting" | "count" | "threshold" | "forced at maximum" | "abstained at maximum"
    count: int


class Accumulator:
    """One sequence at a time. ``rule``: "single", "fixed" or "majority" (after ``maximum`` observations), "adaptive".

    Adaptive stops when the highest posterior reaches ``threshold``. At ``maximum`` it abstains (decision None) or, with
    abstain=False, gives the best class. A majority tie goes to the tied class with the highest posterior.
    """

    def __init__(self, params, rule="adaptive", abstain=True):
        if rule not in RULES:
            raise ValueError(f"rule must be one of {RULES}")
        self.params, self.rule, self.abstain = params, rule, abstain
        self.maximum = 1 if rule == "single" else params["maximum"]
        self.reset()

    def reset(self):
        self.total = np.zeros(len(self.params["prior"]))
        self.votes = np.zeros(len(self.params["prior"]))
        self.count, self.done = 0, False

    def update(self, probabilities):
        p = np.asarray(probabilities, float)
        if p.shape != self.total.shape or not np.isfinite(p).all() or (p < 0).any() or abs(p.sum() - 1) > 1e-3:
            raise ValueError(f"expected {len(self.total)} probabilities with the sum 1, got {probabilities}")
        if self.done:
            raise RuntimeError("this sequence has ended; call reset() first")
        prior, logq = np.log(self.params["prior"]), calibrated_log(p, self.params)
        self.total += logq - prior
        self.votes[logq.argmax()] += 1
        self.count += 1
        posterior = softmax(prior + self.params["discount"] * self.total)
        decision, reason = None, "waiting"
        if self.rule == "adaptive" and posterior.max() >= self.params["threshold"]:
            decision, reason = posterior.argmax(), "threshold"
        elif self.count == self.maximum:
            if self.rule == "adaptive" and self.abstain:
                reason = "abstained at maximum"
            else:
                tied = self.votes == self.votes.max() if self.rule == "majority" else True
                decision = np.where(tied, posterior, -1).argmax()
                reason = "forced at maximum" if self.rule == "adaptive" else "count"
        self.done = reason != "waiting"
        return State(posterior.tolist(), None if decision is None else int(decision), reason, self.count)
