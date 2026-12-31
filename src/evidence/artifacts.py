"""Artefact controls of the personalised adaptive arm. Exploratory. Research prototype. Not a medical device.

    uv run python -m src.evidence.artifacts run          # results/phase2/evidence/personalised_artifacts*.csv and the figure
    uv run python -m src.evidence.artifacts overlap      # bcic: which epochs share raw samples, and does a split divide them

The full pipeline (stability selection, decoder, calibration, discount, threshold) runs again inside each input set.
Fixed before the first score: "same data" gives the main arm the length and count of the control window. For agu_trad it
uses one repetition for each cue; the score is the mean over the runs with the first, second and third repetition.
"""

import json
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from src.decoding.core import band_covariances, inner_folds, log_power, outer_folds
from src.decoding.personalize import position_features, positions
from src.evaluation.metrics import bootstrap_ci
from src.evidence.controls import PROCESSES, one_draw, write_config
from src.evidence.run import OUT, make_sequences

BEFORE, SAME = "before the word", "main, same data as before the word"
INPUTS = {
    "bcic": ("frontal", "temporal"),  # the release has no signal before the speech
    "ds_inner": ("frontal", "temporal", "eog", "emg", BEFORE, SAME),
    "agu_trad": ("frontal", "temporal", "position", BEFORE, SAME),
    "agu_game": ("frontal", "temporal", "position", BEFORE, SAME),
}
SAME_WINDOW = {"ds_inner": (1.0, 2.5), "agu_trad": "main", "agu_game": (0, 1.0)}


def score(condition, X, meta, info, one=False):
    """``one``: each row is a sequence of one observation."""
    full = band_covariances(X, 128)
    C, row, seqs = make_sequences(condition, X, meta)[:3]
    if one:
        C, row, seqs = full, np.arange(len(X)), np.arange(len(X))[:, None]
    return one_draw(log_power(full).astype(float), C, row, seqs, meta, info, condition, outer_folds(meta, condition), None)[0].adaptive


def person(job):
    from src.preprocessing.unified import load

    condition, name, subject = job
    window = {"eog": "eog", "emg": "emg", BEFORE: "control", SAME: SAME_WINDOW.get(condition)}.get(name, "main")
    X, meta, info = load(condition, subject, window=window)
    meta = meta.reset_index(drop=True)
    if name in ("frontal", "temporal"):
        X, info = X[:, positions(info, info[name])], info | {"ch_names": info[name], "fixed8": []}
    if name == "position":
        L = position_features(meta)
        C = np.exp(L)[..., None] * np.eye(L.shape[-1])  # log power of these covariances gives the features back
        _, row, seqs, _ = make_sequences(condition, X, meta)  # all windows of a trial have its position
        info = info | {"ch_names": [str(i) for i in range(L.shape[-1])], "fixed8": []}
        value = one_draw(L, C[row], row, seqs, meta, info, condition, outer_folds(meta, condition), None)[0].adaptive
    elif condition == "agu_trad" and name in (BEFORE, SAME):  # the repetitions of a cue share one rest period
        value = np.mean([score(condition, X[k], meta.iloc[k].reset_index(drop=True), info, one=True)
                         for k in (np.flatnonzero(meta.rep == r) for r in range(1 if name == BEFORE else 3))])  # fmt: skip
    else:
        value = score(condition, X, meta, info)
    return {"condition": condition, "input": name, "subject": subject, "score": value, "n_channels": len(info["ch_names"])}


def run():
    from src.preprocessing.unified import SUBJECTS

    jobs = [(c, n, s) for c in INPUTS for n in INPUTS[c] for s in SUBJECTS[c]]
    with Pool(PROCESSES) as pool:
        t = pd.DataFrame(pool.map(person, jobs, chunksize=1))
    main = pd.read_csv(OUT / "per_subject.csv").query("arm == 'personalised_adaptive'")[["condition", "subject", "score"]].assign(input="main")
    t = pd.concat([main, t], ignore_index=True)
    t.to_csv(OUT / "personalised_artifacts_people.csv", index=False, float_format="%.6f")
    write_config("personalised_artifacts")
    summary()


def summary():
    t = pd.read_csv(OUT / "personalised_artifacts_people.csv")
    wide = t.pivot(index=["condition", "subject"], columns="input", values="score")
    rows = []
    for c in INPUTS:
        for name in ("main", *INPUTS[c]):
            v = wide.loc[c, name]
            low, high = bootstrap_ci(v)
            row = {"condition": c, "input": name, "n": len(v), "mean": v.mean(), "ci_low": low, "ci_high": high, "people_above_50": int((v > 0.5 + 1e-9).sum())}
            if name == "position":  # one word order for all people: one observation, not 15
                assert np.ptp(v) < 1e-6
                row |= {"n": 1, "ci_low": np.nan, "ci_high": np.nan, "people_above_50": np.nan}
            for label, ref in (("main", "main"), ("same_data", SAME)):
                if name not in ("main", ref) and (ref == "main" or name == BEFORE):
                    d = wide.loc[c, ref] - v
                    row |= dict(zip((f"{label}_minus_this", f"{label}_diff_low", f"{label}_diff_high"), (d.mean(), *bootstrap_ci(d))))
            rows.append(row)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "personalised_artifacts.csv", index=False, float_format="%.5f")
    figure(r)
    print((r.set_index(["condition", "input", "n", "people_above_50"]) * 100).round(1).to_string())


def figure(r):
    from src.evaluation.signal_figures import INK, MUTED, plt
    from src.evidence.figures import AQUA, BLUE, CAVEAT, FIG, ORANGE, TITLE

    fig, axes = plt.subplots(1, 4, figsize=(10.4, 3.2), sharex=True, sharey=True)
    order = ["main", SAME, BEFORE, "position", "frontal", "temporal", "eog", "emg"]
    names = ["main", "main, same data as\nbefore the word", BEFORE, "trial position only", "frontal electrodes", "temporal electrodes", "eye channels", "mouth channels"]
    for ax, c in zip(axes, INPUTS):
        d = r[r.condition == c].set_index("input")
        for y, name in enumerate(order):
            if name not in d.index:
                ax.text(50.5, y, "not available", fontsize=6, color=MUTED, va="center")
                continue
            q, color, marker = d.loc[name], BLUE if name == "main" else AQUA if name == SAME else ORANGE, "o" if name in ("main", SAME) else "s"
            ax.plot([q.ci_low * 100, q.ci_high * 100], [y, y], color=color, lw=2)
            ax.plot(q["mean"] * 100, y, marker, color=color, ms=6, mec="white", mew=0.8)
        ax.axvline(50, color=INK, lw=0.8, ls=(0, (4, 3)), zorder=0)
        ax.set_title(TITLE[c].split(":")[0], fontsize=8)
        ax.set_xlabel("Balanced accuracy (%)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(order)), names)
    axes[0].set_ylim(len(order) - 0.5, -0.5)
    fig.supxlabel("Personalised adaptive arm, exploratory. The full selection runs again for each input. Mean and 95 % interval over people. Dashed: chance 50 %. "
                  "The trial position has one value,\nbecause all people got one word order. Research prototype. Not a medical device. " + CAVEAT,
                  fontsize=6.5, color=MUTED, x=0.01, ha="left")  # fmt: skip
    fig.savefig(FIG / "personalised_artifacts.png", dpi=200)
    plt.close(fig)


def overlap_person(subject):
    """Independent of src.preprocessing.cue_groups.exact_matches: a full search, then the groups and folds are compared.

    Two epochs overlap in time only if the first sample of the later one is a sample of the earlier one.
    """
    from src.preprocessing.cue_groups import read_epochs
    from src.preprocessing.unified import _filter_bcic, load

    X, t, _ = read_epochs(subject)
    n, step = len(X), t.step.to_numpy()
    A = X.transpose(0, 2, 1).reshape(-1, X.shape[1]).astype(np.float32)
    D = np.stack([np.abs(A - X[j, :, 0].astype(np.float32)).max(1).reshape(n, -1).min(1) for j in range(n)], 1)  # uV, (i, j)
    np.fill_diagonal(D, np.inf)
    shares = D <= 1.01 * (step[:, None] + step[None])
    _, meta, _ = load("bcic", subject)
    g = meta.cue_group.to_numpy()
    other = g[:, None] != g[None]
    outer = inner = 0
    for train, test in outer_folds(meta, "bcic"):
        outer += shares[np.ix_(train, test)].sum() + shares[np.ix_(test, train)].sum()
        for a, b in inner_folds(meta, train, "bcic"):
            inner += shares[np.ix_(a, b)].sum() + shares[np.ix_(b, a)].sum()
    F = _filter_bcic(X[:40])
    broken = X[:40].copy()
    broken[7] += np.random.default_rng(0).normal(0, 100, broken[7].shape)
    changed = np.flatnonzero((_filter_bcic(broken) != F).any((1, 2))).tolist()
    return {"subject": subject, "pairs_that_share_samples": int(shares.sum()), "of_these_in_different_cue_groups": int((shares & other).sum()),
            "shared_pairs_across_outer_folds": int(outer), "shared_pairs_across_inner_folds": int(inner),
            "nearest_sample_in_another_cue_group_uv": float(D[other].min()), "largest_edf_step_uv": float(step.max()),
            "epochs_changed_when_epoch_7_changes": json.dumps(changed)}  # fmt: skip


def overlap():
    with Pool(PROCESSES) as pool:
        t = pd.DataFrame(pool.map(overlap_person, range(1, 16), chunksize=1))
    t.to_csv(OUT / "bcic_shared_samples_check.csv", index=False, float_format="%.4f")
    print(t.to_string(index=False))


if __name__ == "__main__":
    {"run": run, "overlap": overlap, "summary": summary}[sys.argv[1]]()
