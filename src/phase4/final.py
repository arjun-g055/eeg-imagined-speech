"""Finalists on held-back people, then one final test on sealed people. Each step runs once.

    uv run python -m src.phase4.final luck | held_back | sealed | controls
Research prototype. Not a medical device.
"""

import json
import os
import sys

import numpy as np
import pandas as pd

from src.evaluation.metrics import bootstrap_ci, holm, signed_rank_p
from src.phase4.harness import LOG, OUT, experiment, fold_mean, leaderboard

STAGES = ["held_back", "sealed", "controls"]


def luck(draws=2000, seed=0):
    """How high is the best of N configurations when none has information? Uses the real labels, folds and people."""
    rng = np.random.default_rng(seed)
    log = pd.read_csv(LOG, keep_default_na=False, na_values=[""])
    ident = log[(log.name == "riemann") & (log.people == "dev") & log.error.isna()].groupby("experiment").condition.agg(list)
    people = {}
    for e, conditions in ident.items():
        with np.load(OUT / f"predictions/{e}.npz") as z:
            for k in z.files:
                if k.endswith("|y"):
                    c, s, seed_, _ = k.split("|")
                    people[c, s] = z[k], z[f"{c}|{s}|{seed_}|fold"], z[f"{c}|{s}|{seed_}|P"].shape[1]
    means = np.zeros(draws)
    conditions = sorted({c for c, _ in people})
    for d in range(draws):
        by = {c: [] for c in conditions}
        for (c, _), (y, fold, k) in people.items():
            by[c].append((fold_mean(y, np.eye(k)[rng.integers(k, size=len(y))], fold) - 1 / k) / (1 - 1 / k))
        means[d] = 100 * np.mean([np.mean(v) for v in by.values()])
    board = leaderboard()
    board = board[(board.sets == len(conditions)) & (board.family != "control") & ~board.name.str.contains("@")]
    n = len(board)
    best = np.array([rng.choice(means, n).max() for _ in range(5000)])
    out = {"sets": conditions, "sd_of_one": means.std(), "configurations": n, "best_seen": float(board["mean"].max()),
           "best_by_luck_median": float(np.median(best)), "best_by_luck_95": float(np.quantile(best, 0.95)),
           "p_best_by_luck": float((1 + (best >= board["mean"].max()).sum()) / (1 + len(best))),
           "note": "independent random configurations; real configurations are correlated, so luck is a little smaller"}  # fmt: skip
    (OUT / "luck.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def summary(table, name):
    """Per set: mean score, 95 % interval over people, corrected one-sided p against chance."""
    person = table.groupby(["condition", "subject"])[["score", "chance", "kappa"]].mean().reset_index()
    rows = []
    for c, g in person.groupby("condition"):
        low, high = bootstrap_ci(g.score)
        gain = g.score - g.chance
        rows.append(dict(name=name, condition=c, people=len(g), score=g.score.mean(), low=low, high=high, chance=g.chance.iloc[0], kappa=100 * g.kappa.mean(),
                         effect_dz=gain.mean() / gain.std(ddof=1), above_chance=int((gain > 0).sum()), p=signed_rank_p(gain, "greater")))  # fmt: skip
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p)
    return out


def once(stage):
    marker = OUT / f"{stage}.started"
    if marker.exists():
        sys.exit(f"{stage} has run already ({marker.read_text().strip()}). A second run is a new analysis: add an amendment to the plan first.")
    marker.write_text(pd.Timestamp.now().isoformat())


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "luck":
        luck()
        sys.exit()
    from src.phase4.finalists import FINAL, FINALISTS, controls  # frozen and committed before each stage

    assert stage in STAGES
    once(stage)
    os.environ["PHASE4_UNLOCK"] = "held_back" if stage == "held_back" else "sealed"
    if stage == "controls":
        controls()
        sys.exit()
    names = list(FINALISTS) if stage == "held_back" else [FINAL, "reference"]
    result = pd.concat([summary(experiment(n, "final", people=stage, **FINALISTS[n]), n) for n in names])
    result.to_csv(OUT / f"{stage}.csv", index=False)
    print(result.round(4).to_string(index=False))
