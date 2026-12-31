"""Recompute p, Holm, intervals and means from the per-person CSV files with own code. Research prototype.

    uv run python -m verification.phase3.numbers
"""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

R = Path(__file__).resolve().parents[2] / "results/phase3"


def exact(d):
    """Exact one-sided signed-rank p (greater) by all sign patterns, zeros removed."""
    d = np.round(np.asarray(d, float), 9)
    d = d[d != 0]
    r = rankdata(np.abs(d))
    signs = np.array(list(product((0, 1), repeat=len(d))), dtype=np.int8)
    return float((signs @ r >= r[d > 0].sum() - 1e-9).mean())


def holm2(p):
    lo, hi = sorted(p)
    a = min(1, 2 * lo)
    b = max(a, hi)
    return [a if x == lo else b for x in p]


def line(name, x):
    x = np.asarray(x)
    b = np.random.default_rng(12345).choice(x, (50_000, len(x))).mean(1)
    print(f"{name}: mean {100 * x.mean():.2f}, 95 % interval {100 * np.percentile(b, 2.5):.1f} to {100 * np.percentile(b, 97.5):.1f}, "
          f"above zero/chance reference: {(x > 0).sum()}/{len(x)}")  # fmt: skip


c, m = pd.read_csv(R / "coretto_people.csv"), pd.read_csv(R / "movement_people.csv")
jc, jm = (json.loads((R / f"{n}_test.json").read_text()) for n in ("coretto", "movement"))
for name, a, b, j, keys in (("speech", c.approach - 0.5, c.approach - c.standard, jc, ("H1", "H2")),
                            ("movement", m.approach - m.standard, m.adaptive_matched - m.fixed_matched, jm, ("M1", "M2"))):  # fmt: skip
    p = [exact(a), exact(b)]
    print(name, "own p", p, "own Holm", holm2(p), "| file", [j["tests"][k] for k in keys])
for k in ("approach", "standard", "first_second", "fixed_same_time"):
    line("speech " + k, c[k])
line("speech approach - standard", c.approach - c.standard)
line("speech standard - 50", c.standard - 0.5)
print("speech standard > 50: two-sided-free exact p", exact(c.standard - 0.5), "(not planned)")
for k in ("approach", "standard", "standard_same_pair", "adaptive_matched", "fixed_matched"):
    line("movement " + k, m[k])
line("movement M1", m.approach - m.standard)
line("movement M2", m.adaptive_matched - m.fixed_matched)
line("movement approach - same pair", m.approach - m.standard_same_pair)
line("movement same pair - standard", m.standard_same_pair - m.standard)
line("movement fixed - same pair", m.fixed_matched - m.standard_same_pair)
print("approach > same pair, exact p (not planned)", exact(m.approach - m.standard_same_pair), "| per person",
      (100 * (m.approach - m.standard_same_pair)).round(1).tolist())  # fmt: skip
print("fixed > same pair, exact p (not planned)", exact(m.fixed_matched - m.standard_same_pair))
v = np.array(jc["shuffled"]["values"])
print("speech shuffled: mean", v.mean().round(4), "at or above real", int((v >= c.approach.mean() - 1e-9).sum()))
old = pd.read_csv(R / "movement_people_invalid_window.csv")
print("first run, wrong window: approach, standard", (100 * old[["approach", "standard"]].mean()).round(1).tolist(), "Holm",
      holm2([exact(old.approach - old.standard), exact(old.adaptive_matched - old.fixed_matched)]))  # fmt: skip
t = pd.read_csv(R / "pretrained_people.csv")
print((100 * t.groupby(["model", "condition", "split"]).score.mean()).round(2).unstack().to_string())
g = t[t.split == "clean"].pivot_table(index=["condition", "subject"], columns="model", values="score")
d = g.sub(g.band_power, axis=0).groupby("condition").mean()
print("gain over band power, clean:\n", (100 * d).round(2).to_string(), "\nmean", (100 * d.mean()).round(2).to_dict(), "sets better", (d > 0).sum().to_dict())
for k, x in t[(t.model != "band_power") & (t.split == "clean")].groupby(["model", "condition"]):
    print(*k, "score - chance: exact p (not planned)", round(exact(x.score - x.chance), 4) if len(x) else "")
