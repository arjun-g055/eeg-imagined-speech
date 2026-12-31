"""Null distributions of the personalised adaptive arm. Exploratory. Research prototype. Not a medical device.

    uv run python -m src.evidence.controls time          # projected time only, prints no score
    uv run python -m src.evidence.controls run           # shuffled words (4 conditions) and shifted words (agu_*)
    uv run python -m src.evidence.controls summary       # personalised_controls.csv, personalised_people.csv and the figure

Each draw repeats all steps on the moved words: stability selection, decoder, calibration, discount and threshold.
Shuffled: words move between the cue groups of the training rows, the same draws as src.decoding.personalize (first 20).
Shifted: the whole word sequence moves by k cues, the same 20 k for all people (plan, amendment 1).
In 2 of the 600 shuffled ds_inner folds one inner fold has no trial of one word, so the selection there is arbitrary.
Fixed before the first draw: the statistic is the group mean, one-sided (null at or above the real value).
"""

import hashlib
import json
import subprocess
import sys
import time
from importlib.metadata import version
from multiprocessing import Pool

import numpy as np
import pandas as pd

from src.decoding.core import BANDS, CONDITIONS, inner_folds, log_power, outer_folds
from src.decoding.personalize import (
    SEED, data, fit_grid, inner_scores, pairs_of, positions, select, shift_values, shift_words, shuffle_words, take,
)  # fmt: skip
from src.evidence.run import OUT, ROOT, TIMING, decide, fold_predictions, make_sequences, subject_table

DRAWS, PROCESSES = 20, 4
SHIFTED = ("agu_trad", "agu_game")
ARMS = ("single", "adaptive", "adaptive_matched", "fixed_matched")
STATISTICS = {"personalised_single": "single", "personalised_adaptive": "adaptive",
              "personalised_adaptive_matched - personalised_fixed_matched": "gain"}  # fmt: skip


def one_draw(L, C, row, seqs, meta, info, condition, folds, shuffle):
    """All steps for one participant. ``folds``: outer folds of ``meta``. ``shuffle``: seed list or None."""
    from src.decoding.models import make_decoder

    fixed = positions(info, info["fixed8"]) if info["fixed8"] else None  # scored only, never part of the selection
    names, tables, configs = list(info["ch_names"]), [], []
    for f, (train, test) in enumerate(folds):
        m = meta if shuffle is None else shuffle_words(meta, np.random.default_rng([*shuffle, f]), train)
        label = m.label.to_numpy()
        p, b, k = select(inner_scores(L, m, train, condition, fixed), L.shape[2], [SEED, f])["stability"]
        words = pairs_of(meta.label)[p]
        _, X, y = take(L, label, train, words)
        channels = [names[i] for i in fit_grid(X, y, fixed)[k][0][b]]
        c = {"words": list(words), "band": list(BANDS)[b], "channels": channels, "decoder": "lda", "ch_names": names}
        (Po, yo, fo), (P, y, _) = fold_predictions(m, label, c, train, test, inner_folds(m, train, condition), C, row, seqs, make_decoder)
        _, arms = decide(Po, yo, fo, P)
        tables += [pd.DataFrame({"subject": 0, "fold": f + 1, "y": y, "arm": a, "count": n, "decision": d})
                   for a, (n, d) in arms.items() if a in ("single", "adaptive") or a.startswith("count_")]  # fmt: skip
        configs.append(c)
    t = subject_table(pd.concat(tables), TIMING[condition]).set_index("arm")
    return t.loc[list(ARMS), "score"], configs


def subject_draws(job):
    """kind "real" repeats the reported run through this code path, as a check."""
    condition, subject, kind, limit = job
    from src.preprocessing.unified import load

    C_full, meta, info = data(condition, subject)
    C, row, seqs, _ = make_sequences(condition, load(condition, subject)[0], meta)
    L, rows = log_power(C_full).astype(float), []
    draws = {"real": [None], "shuffled": range(DRAWS), "shifted": shift_values(meta) if kind == "shifted" else ()}[kind]
    for i in list(draws)[:limit]:
        m = shift_words(meta, i) if kind == "shifted" else meta
        s, _ = one_draw(L, C, row, seqs, m, info, condition, outer_folds(m, condition), [SEED, subject, i] if kind == "shuffled" else None)
        rows.append({"condition": condition, "kind": kind, "draw": -1 if i is None else i, "subject": subject} | s.to_dict())
    return rows


def jobs(limit=None, people=None):
    from src.preprocessing.unified import SUBJECTS

    return [(c, s, kind, limit) for c in CONDITIONS for kind in ("real", "shuffled", "shifted") if kind != "shifted" or c in SHIFTED
            for s in list(SUBJECTS[c])[:people]]  # fmt: skip


def projected():
    from src.preprocessing.unified import SUBJECTS

    total = 0
    for c in CONDITIONS:
        subject_draws((c, 1, "shuffled", 1))  # warm caches
        start = time.time()
        subject_draws((c, 2, "shuffled", 1))
        t = time.time() - start
        n = len(SUBJECTS[c]) * DRAWS * (1 + (c in SHIFTED))
        total += t * n
        print(f"{c}: {t:.1f} s for each draw, {n} draws")
    print(f"projected: {total / PROCESSES / 60:.0f} min with {PROCESSES} processes")


def write_config(name="personalised_controls"):
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    (OUT / f"config__{name}.json").write_text(json.dumps({
        "git_commit": commit, "seed": f"shuffle_words: default_rng([{SEED}, subject, draw, fold]); select: [{SEED}, fold]",
        "draws": DRAWS, "shifted": SHIFTED, "device": "cpu", "statistic": "group mean, one-sided, fixed before the first draw",
        "files_sha256": {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in (
            "src/decoding/personalize.py", "src/decoding/models.py", "src/decoding/core.py", "src/evidence/run.py",
            "src/evidence/accumulate.py", "src/preprocessing/unified.py")},
        "packages": {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "pandas")}}, indent=1))  # fmt: skip


def run():
    rows, start = [], time.time()
    with Pool(PROCESSES) as pool:
        for r in pool.imap_unordered(subject_draws, jobs(), chunksize=1):
            rows += r
    t = pd.DataFrame(rows).sort_values(["condition", "kind", "draw", "subject"])
    t.to_csv(OUT / "personalised_control_draws.csv", index=False, float_format="%.6f")
    write_config()
    print(f"{len(t)} rows in {(time.time() - start) / 60:.1f} min")


def summary():
    t = pd.read_csv(OUT / "personalised_control_draws.csv")
    t["gain"] = t.adaptive_matched - t.fixed_matched
    reported = pd.read_csv(OUT / "per_subject.csv").pivot(index=["condition", "subject"], columns="arm", values="score")
    real = t[t.kind == "real"].set_index(["condition", "subject"])
    for arm in ARMS:  # the control code must give the reported scores when no word moves
        np.testing.assert_allclose(real[arm], reported.loc[real.index, f"personalised_{arm}"], atol=2e-6)
    rows, people = [], []
    for (c, kind), g in t[t.kind != "real"].groupby(["condition", "kind"]):
        for name, column in STATISTICS.items():
            null, value = g.groupby("draw")[column].mean(), real.loc[c, column].mean()
            above = int((null >= value - 1e-9).sum())
            rows.append({"condition": c, "control": kind, "statistic": name, "real_mean": value, "null_mean": null.mean(),
                         "null_95": null.quantile(0.95), "null_max": null.max(), "null_at_or_above_real": above,
                         "n_draws": len(null), "p_one_sided": (1 + above) / (1 + len(null))})  # fmt: skip
    for c in CONDITIONS:
        for name, column in STATISTICS.items():
            v = real.loc[c, column].sort_values(ascending=False)
            chance = 0 if column == "gain" else 0.5
            people.append({"condition": c, "statistic": name, "mean": v.mean(), "median": v.median(), "people_above_chance": (v > chance + 1e-9).sum(),
                           "n": len(v), "mean_without_best_1": v[1:].mean(), "mean_without_best_2": v[2:].mean(),
                           "mean_without_best_3": v[3:].mean(), "values": " ".join(f"{s}:{100 * x:.1f}" for s, x in v.sort_index().items())})  # fmt: skip
    r, q = pd.DataFrame(rows), pd.DataFrame(people)
    r.to_csv(OUT / "personalised_controls.csv", index=False, float_format="%.5f")
    q.to_csv(OUT / "personalised_people.csv", index=False, float_format="%.5f")
    figure(t, r)
    print(r.round(4).to_string(index=False))
    print(q.round(4).to_string(index=False))


def figure(t, r):
    from src.evaluation.signal_figures import INK, MUTED, plt
    from src.evidence.figures import BLUE, CAVEAT, FIG, ORANGE

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.6), sharey=True)
    lines = [(c, k) for c in ("bcic", "ds_inner", "agu_trad", "agu_game") for k in ("shuffled", "shifted") if k == "shuffled" or c in SHIFTED]
    titles = ("One observation, balanced accuracy (%)", "Adaptive, balanced accuracy (%)", "Adaptive minus fixed count (points)")
    for ax, (name, column), title in zip(axes, STATISTICS.items(), titles):
        for y, (c, k) in enumerate(lines):
            null = t[(t.condition == c) & (t.kind == k)].groupby("draw")[column].mean() * 100
            row = r[(r.condition == c) & (r.control == k) & (r.statistic == name)].iloc[0]
            jitter = np.linspace(-0.2, 0.2, len(null))
            ax.plot(null, y + jitter, "o", color="#a8a8a8", ms=3.5, mec="white", mew=0.4, label="null draw, group mean" if not y else None)
            ax.plot([row.null_95 * 100] * 2, [y - 0.32, y + 0.32], color=ORANGE, lw=2, label="95 % point of the null" if not y else None)
            ax.plot(row.real_mean * 100, y, "D", color=BLUE, ms=6.5, mec="white", mew=0.8, label="real words" if not y else None)
            ax.annotate(f"{row.null_at_or_above_real}/{row.n_draws}", (1.0, y), xycoords=("axes fraction", "data"), ha="right", va="center",
                        fontsize=6.5, color=MUTED)  # fmt: skip
        ax.axvline(0 if column == "gain" else 50, color=INK, lw=0.8, ls=(0, (4, 3)), zorder=0)
        low, high = ax.get_xlim()
        ax.set_xlim(low, high + 0.14 * (high - low))
        ax.set_title(title, fontsize=8)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(lines)), [f"{c}{'*' * c.startswith('agu')}, {k}" for c, k in lines])
    axes[0].set_ylim(len(lines) - 0.5, -0.6)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper left", ncols=3, fontsize=7)
    fig.supxlabel("Personalised arm, exploratory. Each draw repeats selection, calibration and thresholds. Right: null draws at or above the "
                  "real value. Dashed: chance.\nResearch prototype. Not a medical device. " + CAVEAT, fontsize=6.5, color=MUTED, x=0.01, ha="left")  # fmt: skip
    fig.savefig(FIG / "personalised_controls.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    {"time": projected, "run": run, "summary": summary}[sys.argv[1]]()
