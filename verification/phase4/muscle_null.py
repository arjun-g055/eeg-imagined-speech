"""Finding 4d: shuffled-label null for the eye-only and muscle-only scores, and more subgroups. Research prototype. Not a medical device.
PHASE4_UNLOCK=sealed OMP_NUM_THREADS=1 uv run python verification/phase4/muscle_null.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from reference_null import OUT, job
from scipy.stats import wilcoxon

people = {"ds_inner": range(2, 11, 2), "araya_covert": range(4, 10)}
read = lambda c, s, p, n: json.loads((OUT / f"{c}_{s:02d}_{p}_{n}.json").read_text())
for part in ("emg", "eog"):
    for c, who in people.items():
        for s in who:
            job((c, s, part, 200))
        r = [read(c, s, part, 200) for s in who]
        N, real = 100 * np.mean([q["shuffled"] for q in r], 0), 100 * np.mean([q["kappa"] for q in r])
        print(f"{part} {c}: {real:+.2f}, shuffled {N.mean():+.2f} SD {N.std():.2f}, p {(1 + (N >= real).sum()) / (1 + len(N)):.3f}")
# does the EEG decoder make the same guesses as the muscle or eye decoder?
for part in ("emg", "eog", "pre"):
    out = []
    for c, who in people.items():
        for s in who:
            a, b = read(c, s, "eeg", 60), read(c, s, part, 0)
            if len(a["guess"]) != len(b["guess"]):
                print("different trials", c, s, part, len(a["guess"]), len(b["guess"]))
                continue
            g, h, y = (np.array(v) for v in (a["guess"], b["guess"], a["y"]))
            k, wrong = y.max() + 1, h != y
            out.append((100 * ((g == h).mean() - (np.bincount(g, minlength=k) @ np.bincount(h, minlength=k)) / len(g) ** 2),
                        100 * ((g[wrong] == y[wrong]).mean() - (g[~wrong] == y[~wrong]).mean())))
    out = np.array(out)
    print(part, "equal guesses above expected, points", out[:, 0].mean().round(2), "SE", (out[:, 0].std(ddof=1) / len(out) ** 0.5).round(2), "| EEG accuracy where the control is wrong minus where it is right", out[:, 1].mean().round(1))
E = {(c, s): 100 * read(c, s, "eeg", 60)["kappa"] for c, w in (people | {"coretto": range(2, 15, 2), "bcic": range(2, 15, 2), "areeg": range(12)}).items() for s in w}


def show(name, v):
    v, rng = np.array(v), np.random.default_rng(2)
    b = rng.choice(v, (50000, len(v))).mean(1)
    print(f"{name}: n {len(v)} {v.mean():+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}] above 0 {(v > 0).sum()} p {wilcoxon(v, alternative='greater').pvalue:.4f}")


show("coretto + araya (first Riemann score, no written word known in the window)", [v for (c, s), v in E.items() if c in ("coretto", "araya_covert")])
show("without ds_inner person 4 (word order shared with 6)", [v for k, v in E.items() if k != ("ds_inner", 4)])
show("without the best 3 people", sorted(E.values())[:-3])
show("coretto alone", [v for (c, s), v in E.items() if c == "coretto"])
