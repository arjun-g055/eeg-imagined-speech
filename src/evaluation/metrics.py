"""Every reported number, recomputed from results/predictions/*.csv (and permutations, and training histories).

uv run python -m src.evaluation.metrics

Writes to results/: per_subject, per_class, summary, confusion, reliability, controls and twins (.csv) and stats.json.
The unit of analysis is the participant: a participant's score is the mean over folds and seeds.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[2]
WORDS = ("arriba", "abajo", "derecha", "izquierda")
P = ["p0", "p1", "p2", "p3"]
MODELS, SPLITS = ("bandpower_lr", "eegnet", "eegtcnet"), ("within", "loso")
CHANCE, SCORE = 0.25, "balanced_accuracy"
# Methodology Part 2, amendment 10.
LIMIT = ("Each word was always cued by the same arrow direction, so no score here can separate inner speech from remembering, "
         "imagining or attending to a direction. The strongest possible statement is that the cued word/direction was "
         "classified above chance while the participant was asked to say the word silently.")  # fmt: skip


def describe(run_id):
    model, split, condition, window, picks, *rest = run_id.split("__")
    return {"model": model, "split": split, "condition": condition, "window": window, "picks": picks,
            "shuffled": bool(rest)}  # fmt: skip


def bootstrap_ci(values, n=10_000):
    """95 % percentile interval of the mean, resampling participants."""
    values = np.asarray(values)
    means = np.random.default_rng(0).choice(values, (n, len(values))).mean(1)
    return np.percentile(means, [2.5, 97.5]).tolist()


def signed_rank_p(difference, alternative):
    difference = np.round(difference, 12)  # 0.25 averaged over folds must count as exactly zero difference
    return float(wilcoxon(difference, alternative=alternative).pvalue) if difference.any() else 1.0


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    stepped = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty(len(p))
    out[order] = np.minimum(stepped, 1)
    return out


def score_folds(pred):
    """One row per subject, fold and seed, and one per class."""
    rows, classes = [], []
    for (subject, fold, seed), g in pred.groupby(["subject", "fold", "seed"]):
        key = {"subject": subject, "fold": fold, "seed": seed}
        prf = precision_recall_fscore_support(g["y_true"], g["y_pred"], labels=range(4), average=None, zero_division=0)[:3]
        rows.append(key | {
            "accuracy": accuracy_score(g["y_true"], g["y_pred"]), SCORE: balanced_accuracy_score(g["y_true"], g["y_pred"]),
            "macro_precision": prf[0].mean(), "macro_recall": prf[1].mean(), "macro_f1": prf[2].mean(),
        })  # fmt: skip
        classes += [key | {"word": w, "precision": a, "recall": b, "f1": c} for w, a, b, c in zip(WORDS, *prf)]
    return pd.DataFrame(rows), pd.DataFrame(classes)


def calibration(pred):
    """Pooled over trials and seeds. ECE uses ten equal-width bins of the highest class probability."""
    proba, y = pred[P].to_numpy(), pred["y_true"].to_numpy()
    confidence, correct = proba.max(1), pred["y_true"].eq(pred["y_pred"]).to_numpy()
    bins = np.minimum((confidence * 10).astype(int), 9)
    table = pd.DataFrame({"bin": bins, "confidence": confidence, "accuracy": correct}).groupby("bin").agg(
        confidence=("confidence", "mean"), accuracy=("accuracy", "mean"), n=("accuracy", "size")).reset_index()  # fmt: skip
    ece = ((table["confidence"] - table["accuracy"]).abs() * table["n"]).sum() / len(pred)
    proba = np.clip(proba, 1e-12, 1)
    loss = log_loss(y, proba / proba.sum(1, keepdims=True), labels=range(4))
    return {"ece": ece, "brier": ((proba - np.eye(4)[y]) ** 2).sum(1).mean(), "log_loss": loss}, table


def training_summary(path):
    h = pd.read_csv(path)
    best = h.loc[h.groupby(["fold", "seed"])["val_loss"].idxmin()]
    last = h.groupby(["fold", "seed"]).tail(1)
    out = {"fits": len(best), "best_epoch_median": best["epoch"].median(), "last_epoch_median": last["epoch"].median()}
    for name, rows in (("best", best), ("last", last)):
        out |= {f"{c}_at_{name}": rows[c].mean() for c in ("train_loss", "val_loss", "val_bacc")}
    return out


def compare(scores, run_id, reference):
    """Paired difference run - reference over the participants that both have."""
    d = (scores[run_id] - scores[reference]).dropna()
    return {"run": run_id, "minus": reference, "n": len(d), "difference": d.mean(), "ci95": bootstrap_ci(d),
            "p_two_sided_uncorrected": signed_rank_p(d.to_numpy(), "two-sided")}  # fmt: skip


def main(root=ROOT):
    results = root / "results"
    subject_rows, class_rows, summary, confusion, reliability, training = [], [], [], [], [], {}
    for path in sorted((results / "predictions").glob("*.csv")):
        run_id, pred = path.stem, pd.read_csv(path)
        if pred.duplicated(["trial_id", "seed"]).any() or pred.groupby("seed")["trial_id"].nunique().nunique() != 1:
            raise ValueError(f"{run_id}: every trial must be predicted exactly once per seed")
        folds, classes = score_folds(pred)
        means = folds.drop(columns=["fold", "seed"]).groupby("subject").mean()
        means.insert(0, "n_trials", pred.groupby("subject")["trial_id"].nunique())
        null_path = results / "permutations" / path.name
        if null_path.exists():
            null = pd.read_csv(null_path).pivot(index="permutation", columns="subject", values="bacc")
            means["n_permutations"] = len(null)
            # The tolerance counts ties that differ only by rounding as "at least as high".
            means["permutation_p"] = (1 + (null >= means[SCORE] - 1e-9).sum()) / (1 + len(null))
        subject_rows.append(means.reset_index().assign(run_id=run_id))
        class_rows.append(classes.drop(columns=["fold", "seed"]).groupby(["subject", "word"], sort=False).mean()
                          .reset_index().assign(run_id=run_id))  # fmt: skip
        s, low_high = means[SCORE], bootstrap_ci(means[SCORE])
        fit, bins = calibration(pred)
        by_seed = folds.groupby(["seed", "subject"])[SCORE].mean().groupby("seed").mean()
        summary.append({"run_id": run_id} | describe(run_id) | {
            "n_subjects": len(s), "n_trials": pred["trial_id"].nunique(), "n_seeds": pred["seed"].nunique(),
            "mean": s.mean(), "ci_low": low_high[0], "ci_high": low_high[1], "sd": s.std(), "min": s.min(), "max": s.max(),
            "n_above_chance": int((s > CHANCE + 1e-9).sum()), "p_above_chance": signed_rank_p(s.to_numpy() - CHANCE, "greater") if len(s) > 5 else None,
            "seed_min": by_seed.min(), "seed_max": by_seed.max(),
        } | means[["accuracy", "macro_precision", "macro_recall", "macro_f1"]].mean().to_dict() | fit)  # fmt: skip
        confusion.append(pd.crosstab(pred["y_true"], pred["y_pred"]).reindex(index=range(4), columns=range(4), fill_value=0)
                         .stack().rename("count").reset_index().assign(run_id=run_id))  # fmt: skip
        reliability.append(bins.assign(run_id=run_id))
        history = root / "experiments" / run_id / "history.csv"
        if history.exists():
            training[run_id] = training_summary(history)

    per_subject = pd.concat(subject_rows)
    tables = {"per_subject": per_subject, "per_class": pd.concat(class_rows), "summary": pd.DataFrame(summary),
              "confusion": pd.concat(confusion), "reliability": pd.concat(reliability)}  # fmt: skip
    for name, table in tables.items():
        table.insert(0, "run_id", table.pop("run_id"))
        table.to_csv(results / f"{name}.csv", index=False, float_format="%.6g")

    scores = per_subject.pivot(index="subject", columns="run_id", values=SCORE)
    rows = {r["run_id"]: r for r in summary}
    name = lambda model, split, window="action", picks="eeg", tail="": f"{model}__{split}__inner__{window}__{picks}{tail}"
    primary = {}
    for model in MODELS:
        for split in SPLITS:
            if (r := name(model, split)) in rows:
                s = scores[r].dropna()
                without_one = [(s.sum() - v) / (len(s) - 1) for v in s]
                primary[r] = {k: rows[r][k] for k in ("mean", "ci_low", "ci_high", "n_subjects", "n_above_chance")} | {
                    "p": rows[r]["p_above_chance"], "mean_without_any_one_participant": [min(without_one), max(without_one)]}  # fmt: skip
    complete = len(primary) == 6
    if complete:
        for r, p in zip(primary, holm([v["p"] for v in primary.values()])):
            primary[r]["p_holm"] = p
    # Every score next to every control, without a verdict (methodology Part 2, amendment 9). Controls that exist only for
    # logistic regression are repeated for the networks; run_id shows which model made them.
    beside, differences = [], []
    for model in MODELS:
        for split in SPLITS:
            ref, lr = name(model, split), "bandpower_lr"
            controls = {
                "primary": ref, "before cue": name(lr, split, "precue"), "cue on screen": name(lr, split, "cue"),
                "late_action 1.5-3.5 s": name(model, split, "late_action"), "end_action 2.5-3.5 s": name(model, split, "end_action"),
                "EOG band power": name(lr, split, picks="eog"), "signed EOG, cue": name("signed_eog_lr", split, "cue", "eog"),
                "signed EOG, action": name("signed_eog_lr", split, picks="eog"),
                "signed EOG, late_action": name("signed_eog_lr", split, "late_action", "eog"),
                "mouth EMG": name(lr, split, picks="emg"), "shuffled labels": name(model, split, tail="__shuffled"),
                "without EMG-flagged trials": name(lr, split, picks="eeg-noflag"),
                "applied to visualized trials": f"{model}__{split}__visualized__action__eeg-from-inner",
            }  # fmt: skip
            for control, run_id in controls.items():
                if run_id in rows:
                    r = rows[run_id]
                    beside.append({"model": model, "split": split, "control": control, "run_id": run_id, "mean": r["mean"],
                                   "ci_low": r["ci_low"], "ci_high": r["ci_high"], "n_above_chance": r["n_above_chance"],
                                   "p_uncorrected": r["p_above_chance"]})  # fmt: skip
                    if ref in rows and run_id != ref:
                        differences.append({"model": model, "split": split} | compare(scores, run_id, ref))
    pd.DataFrame(beside).to_csv(results / "controls.csv", index=False, float_format="%.6g")
    # Amendments 5 and 11: four participants only, so the scores are shown side by side and not tested.
    twins = []
    for model in MODELS:
        runs = {"all": name(model, "loso"), "without_twin": name(model, "loso", picks="eeg-notwin"),
                "without_other": name(model, "loso", picks="eeg-noother")}  # fmt: skip
        if all(r in rows for r in runs.values()):
            side = pd.DataFrame({k: scores[r] for k, r in runs.items()}).dropna()
            side.loc["mean"] = side.mean()
            twins.append(side.rename_axis("subject").reset_index().assign(model=model))
    if twins:
        pd.concat(twins).to_csv(results / "twins.csv", index=False, float_format="%.6g")
    stats = {
        "primary_tests": primary,
        "primary_test_note": "one-sided Wilcoxon signed-rank against 0.25 over participants, Holm over the six tests"
        if complete else "INCOMPLETE: Holm correction needs all six primary runs",
        "wording_limit": LIMIT, "controls_minus_primary": differences, "training": training,
    }  # fmt: skip
    (results / "stats.json").write_text(json.dumps(stats, indent=1))
    return tables, stats


if __name__ == "__main__":
    tables, stats = main()
    print(f"{len(tables['summary'])} runs summarised; {stats['primary_test_note']}")
