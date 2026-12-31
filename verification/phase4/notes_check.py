"""Check 5: numbers of documentation/phase4/notes_*.md against experiments.csv. Research prototype. Not a medical device."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
log = pd.read_csv(ROOT / "results/phase4/experiments.csv", keep_default_na=False, na_values=[""])
log = log[log.error.isna() & (log.people == "dev")]
SETS = ["ds_inner", "bcic", "agu_trad", "agu_game", "coretto", "araya_covert"]
mean = lambda ids: log[log.experiment.isin(ids)].groupby(["condition", "subject"]).kappa.mean().groupby("condition").mean() * 100
num = lambda x: float(x.replace("−", "-").replace("*", "")) if re.fullmatch(r"\*{0,2}[+\-−]?\d+\.\d+\*{0,2}", x) else np.nan
for f in ("neuro", "nets", "ssl"):
    checked = bad = 0
    for line in (ROOT / f"documentation/phase4/notes_{f}.md").read_text().splitlines():
        ids = [i for i in re.findall(r"\b[0-9a-f]{10}\b", line) if (log.experiment == i).any()]
        cells = [c.strip() for c in line.strip("|").split("|")]
        if not (line.startswith("|") and ids and len(cells) >= 9):
            continue
        k = next((i for i in range(len(cells) - 5) if sum(np.isfinite(num(c)) for c in cells[i : i + 6]) + sum(c in ("", "–", "blocked") for c in cells[i : i + 6]) == 6 and i > 0), None)
        if k is None:
            continue
        m = mean(ids)
        for c, v in zip(SETS, map(num, cells[k : k + 6])):
            if np.isfinite(v):
                checked += 1
                if abs(v - m.get(c, np.nan)) > 0.06 or c not in m:
                    bad += 1
                    print(f, ids, c, "notes", v, "log", round(m.get(c, np.nan), 2))
    print(f, "cells checked", checked, "different", bad)
person = lambda **q: log[np.logical_and.reduce([log[k].isin(v) for k, v in q.items()])].groupby(["condition", "subject"]).kappa.mean() * 100
r16, ref = person(experiment=["e0fb965c97"]), person(name=["riemann"], experiment=["a09883210f", "91b3c0e1a1"])
rng = np.random.default_rng(0)


def setmean(d, drop=()):
    g = [v.to_numpy() for c, v in d.groupby("condition") if c not in drop]
    b = np.mean([rng.choice(v, (20000, len(v))).mean(1) for v in g], 0)
    return round(np.mean([v.mean() for v in g]), 2), np.percentile(b, [2.5, 97.5]).round(2).tolist()


print("riemann16", setmean(r16), "minus reference", setmean(r16 - ref), "p", wilcoxon(r16 - ref).pvalue, "| without agu_trad", setmean(r16 - ref, ("agu_trad",)))
for i in ("6fcd38e168",):
    print("drift step by set", (person(experiment=[i]) - r16).groupby("condition").mean().round(1).to_dict())
shuf = person(experiment=["0cadaa5845", "3d9228ca6b"])
for n, ids in {"multiscale": ["530a42c0b9", "85f57b3e9a"], "logvar": ["e2c2db639f", "b9d95c7305"], "adv_time": ["2bc545a07e"]}.items():
    d = person(experiment=ids) - shuf
    e = d.drop("agu_trad")
    print(n, "minus shuffled", round(d.groupby("condition").mean().mean(), 2), wilcoxon(d).pvalue.round(3), "without trad", round(e.groupby("condition").mean().mean(), 2), wilcoxon(e).pvalue.round(3))
