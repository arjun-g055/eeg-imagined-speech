"""The 14 confirmatory tests of documentation/phase2/plan.md section 6. Written before any phase 2 score existed.

    uv run python -m src.evaluation.confirm_phase2
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RESULTS = Path(__file__).resolve().parents[2] / "results/phase2"


def tests():
    for condition in ("ds_inner", "bcic", "agu_trad", "agu_game"):
        yield condition, "decoding", "stability", 0.5
        yield condition, "decoding", "stability", "fixed"
        yield condition, "decoding", "stability", "peak"
    for condition in ("bcic", "agu_trad"):
        yield condition, "evidence", "adaptive_matched", "fixed_matched"


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    out = np.empty_like(p)
    out[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return out


def compare(scores, condition, arm, other, rng):
    s = scores[scores.condition == condition].pivot(index="subject", columns="arm", values="score")
    d = (s[arm] - (s[other] if isinstance(other, str) else other)).dropna().to_numpy()
    boot = rng.choice(d, (10000, len(d))).mean(1)
    p = 1.0 if not np.any(d) else wilcoxon(d, alternative="greater").pvalue
    return {"n": len(d), "mean_score": s[arm].mean(), "mean_difference": d.mean(), "ci_low": np.quantile(boot, 0.025),
            "ci_high": np.quantile(boot, 0.975), "people_better": int((d > 0).sum()), "p": p}  # fmt: skip


def main():
    rng = np.random.default_rng(0)
    scores = {k: pd.read_csv(RESULTS / k / "per_subject.csv") for k in ("decoding", "evidence")}
    rows = [{"condition": c, "arm": a, "against": o, **compare(scores[k], c, a, o, rng)} for c, k, a, o in tests()]
    table = pd.DataFrame(rows)
    assert len(table) == 14
    table["p_holm"] = holm(table.p)
    table.to_csv(RESULTS / "confirmatory.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
