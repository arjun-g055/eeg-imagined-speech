"""Sample size by simulation for the protocol. Every number here is an assumption, not a measurement.

    uv run python -m src.neurofeedback.power
"""

import numpy as np
from scipy import stats


def power(n, gain, trials=96, baseline=0.55, sd_person=0.06, sd_gain=0.06, alpha=0.05, runs=4000, seed=0):
    """Share of simulated studies with p < alpha: two groups of ``n``, one-sided t test of the group term (ANCOVA)."""
    rng = np.random.default_rng(seed)
    group = np.repeat([0, 1], n)
    ability = np.clip(rng.normal(baseline, sd_person, (runs, 2 * n)), 0.35, 0.98)
    after = np.clip(ability + rng.normal(gain * group, sd_gain, (runs, 2 * n)), 0.35, 0.98)
    y0, y1 = rng.binomial(trials, ability) / trials, rng.binomial(trials, after) / trials
    hits = 0
    for a, b in zip(y0, y1):
        X = np.c_[np.ones(2 * n), a, group]
        beta, residual, *_ = np.linalg.lstsq(X, b, rcond=None)
        se = np.sqrt(residual[0] / (2 * n - 3) * np.linalg.inv(X.T @ X)[2, 2])
        hits += stats.t.sf(beta[2] / se, 2 * n - 3) < alpha
    return hits / runs


if __name__ == "__main__":
    print("true gain | " + " | ".join(f"n={n}" for n in (12, 20, 30, 40, 60)))
    for gain in (0.0, 0.03, 0.05, 0.08):
        print(f"{gain:.2f} | " + " | ".join(f"{power(n, gain):.2f}" for n in (12, 20, 30, 40, 60)))
