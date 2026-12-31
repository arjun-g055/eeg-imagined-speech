"""SIMULATION with known truth: does the accumulator work when a signal exists? It says nothing about EEG.

    uv run python -m src.evidence.simulate          # results/phase2/evidence/simulated_{subjects,summary,calibration}.csv

Two classes, one Gaussian score for each observation, distance d' between the class means, correlation rho between the
observations of one sequence. The decoder reports probabilities that are too sure (its log-odds are doubled).
"""

import numpy as np
import pandas as pd
from scipy.special import expit

from src.evaluation.metrics import signed_rank_p
from src.evidence.run import OUT, decide, ece_brier, observation_table, subject_table, with_ci

CASES = {  # name: (d', rho, observations); 3 and 4 are the numbers of real repetitions
    "independent, 3": (0.8, 0.0, 3),
    "independent, 4": (0.8, 0.0, 4),
    "independent, 20": (0.8, 0.0, 20),
    "correlated, 4": (0.8, 0.3, 4),
    "correlated, 20": (0.8, 0.3, 20),
    "no signal, 4": (0.0, 0.0, 4),
    "no signal, 20": (0.0, 0.0, 20),
}
SUBJECTS, TRAIN, TEST, FOLDS = 30, 200, 200, 4


def draw(rng, n, T, d, rho):
    y = np.arange(n) % 2
    noise = np.sqrt(rho) * rng.normal(size=(n, 1)) + np.sqrt(1 - rho) * rng.normal(size=(n, T))
    p = expit(2 * d * ((y[:, None] - 0.5) * d + noise)) if d else expit(noise)  # d = 0: confident noise
    return np.stack([1 - p, p], -1), y


def main():
    subjects, cal = [], []
    for case, (d, rho, T) in CASES.items():
        decisions, obs = [], []
        for s in range(SUBJECTS):
            rng = np.random.default_rng([s, T, int(10 * d), int(10 * rho)])
            (Po, yo), (P, y) = draw(rng, TRAIN, T, d, rho), draw(rng, TEST, T, d, rho)
            params, arms = decide(Po, yo, np.arange(TRAIN) // 2 % FOLDS, P)
            decisions += [pd.DataFrame({"subject": s, "fold": 0, "y": y, "arm": a, "count": n, "decision": k})
                          for a, (n, k) in arms.items()]  # fmt: skip
            obs.append(observation_table(P, y, np.arange(TEST), params).assign(subject=s, discount=params["discount"]))
        # Clock of the simulation: 5 s for the cue and rest, 1 s for each observation.
        subjects.append(subject_table(pd.concat(decisions), lambda n: (1.0 * n, 5 + 1.0 * n)).assign(case=case))
        o = pd.concat(obs)
        last = o[o["count"] == T]
        for stage, x, c in (("one observation, raw", o, "p_raw"), ("one observation, calibrated", o, "p_calibrated"),
                            ("all observations, plain sum", last, "posterior_undiscounted"),
                            ("all observations, discounted", last, "posterior")):  # fmt: skip
            cal.append({"case": case, "stage": stage, "mean_discount": o.discount.mean()}
                       | ece_brier(x[c].to_numpy(), x.y.to_numpy(), x.subject.to_numpy()))  # fmt: skip
    t = pd.concat(subjects)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "simulated_subjects.csv", index=False)
    s = with_ci(t, ["case", "arm"])
    wide = t.pivot(index=["case", "subject"], columns="arm", values="score")
    gain = (wide.adaptive_matched - wide.fixed_matched).groupby("case")
    s["matched_gain"] = s.case.map(gain.mean())
    s["matched_gain_p_one_sided"] = s.case.map(gain.apply(lambda v: signed_rank_p(v.to_numpy(), "greater")))
    s.to_csv(OUT / "simulated_summary.csv", index=False)
    pd.DataFrame(cal).to_csv(OUT / "simulated_calibration.csv", index=False)
    return s, pd.DataFrame(cal)


if __name__ == "__main__":
    s, cal = main()
    keep = s.arm.isin(["single", "fixed_count", "majority", "adaptive", "adaptive_abstain", "adaptive_matched", "fixed_matched"])
    print(s[keep][["case", "arm", "score", "mean_count", "coverage", "wrong_per_min_protocol", "matched_gain",
                   "matched_gain_p_one_sided"]].round(4).to_string())  # fmt: skip
    print(cal[["case", "stage", "mean_discount", "ece", "brier"]].round(4).to_string())
