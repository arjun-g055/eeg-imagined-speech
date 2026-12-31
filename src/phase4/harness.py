"""Every phase 4 experiment runs through ``experiment``. It makes the folds, checks for leaks, scores, and logs all attempts.

    from src.phase4.harness import experiment
    def fit_predict(task):            # returns probabilities (test trials, classes)
        ...task.X, task.y, task.meta, task.X_test, task.info, task.classes, task.seed, task.inner()
    experiment("riemann_tangent", "classical", fit_predict, {"C": 1.0})

``fit_predict`` never receives test labels. Settings that change with the data must be chosen with ``task.inner()`` only.
Research prototype. Not a medical device.
"""

import csv
import fcntl
import hashlib
import json
import os
import subprocess
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from src.decoding.core import assert_no_leak, grouped_folds, outer_folds
from src.phase4.data import DEV, HELD_BACK, ROOT, SEALED, load

OUT = ROOT / "results/phase4"
LOG = OUT / "experiments.csv"
FIELDS = ["time", "experiment", "family", "name", "params", "people", "condition", "subject", "seed", "n_test", "chance",
          "score", "kappa", "log_loss", "seconds", "commit", "error"]  # fmt: skip
SAME_ORDER = ("agu_trad", "agu_game")  # all people had one word order: labels of other people give the answer by position
TWINS = {("ds_inner", 5): 9, ("ds_inner", 9): 5, ("ds_inner", 4): 6, ("ds_inner", 6): 4}  # these pairs shared a word order too


def folds_of(meta, condition):
    """Whole sessions for ds_inner; five blocks of three or more whole sessions for areeg; five parts in time for the others."""
    if condition == "areeg":
        rows, sessions = np.arange(len(meta)), np.unique(meta.session)
        parts = np.array_split(sessions, 5)
        return [(rows[~meta.session.isin(p)], rows[meta.session.isin(p)]) for p in parts]
    return outer_folds(meta, condition)


@dataclass
class Task:
    condition: str
    subject: int
    fold: int
    seed: int
    X: np.ndarray
    y: np.ndarray
    meta: pd.DataFrame
    X_test: np.ndarray
    info: dict
    classes: int
    params: dict

    def inner(self, k=4):
        """[(fit rows, validation rows)] of the training data. Whole cue groups, whole sessions where there are sessions."""
        n = np.arange(len(self.meta))
        if self.condition in ("ds_inner", "areeg"):
            parts = np.array_split(np.unique(self.meta.session * 100 + self.meta.block), k)
            key = self.meta.session * 100 + self.meta.block
            out = [(n[~key.isin(p)], n[key.isin(p)]) for p in parts if len(p)]
        else:
            out = grouped_folds(self.meta.reset_index(drop=True), n, k)
        for a, b in out:
            assert_no_leak(self.meta, a, b)
        return out

    def others(self, labelled=True):
        """(subject, X, y, meta, info) of other development people. Their labels are blocked where the word order is shared."""
        if labelled and self.condition in SAME_ORDER:
            raise PermissionError(f"{self.condition}: all people had the same word order, so labels of other people leak")
        for s in DEV[self.condition]:
            if s != self.subject and not (labelled and s == TWINS.get((self.condition, self.subject))):
                X, meta, info = load(self.condition, s)
                yield s, X, meta.label.to_numpy() if labelled else None, meta, info


def _person(job):
    fit_predict, params, condition, subject, seed, part = job
    start = time.time()
    try:
        X, meta, info = load(condition, subject, part)
        y, classes = meta.label.to_numpy(), int(meta.label.max()) + 1
        P, fold_of = np.full((len(y), classes), np.nan), np.full(len(y), -1)
        for f, (train, test) in enumerate(folds_of(meta, condition)):
            assert_no_leak(meta, train, test)
            task = Task(condition, subject, f, seed, X[train], y[train], meta.iloc[train].reset_index(drop=True), X[test], info, classes, dict(params))
            p = np.asarray(fit_predict(task), float)
            if p.shape != (len(test), classes) or not np.isfinite(p).all():
                raise ValueError(f"expected probabilities {(len(test), classes)}, got {p.shape}")
            P[test], fold_of[test] = p, f
        return condition, subject, seed, y, P, fold_of, meta.trial_id.to_numpy(), time.time() - start, ""
    except Exception as e:  # a failed run is a result too
        return condition, subject, seed, None, None, None, None, time.time() - start, f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"


def fold_mean(y, P, fold):
    return np.mean([balanced_accuracy_score(y[fold == f], P[fold == f].argmax(1)) for f in np.unique(fold)])


def experiment(name, family, fit_predict, params=None, conditions=None, people="dev", seeds=(0,), workers=1, part="eeg"):
    """Score one fixed configuration. Appends one row for each person and seed to experiments.csv. Returns the table."""
    group = {"dev": DEV, "held_back": HELD_BACK, "sealed": SEALED}[people]
    params, conditions = params or {}, [c for c in (conditions or group) if c in group]
    ident = hashlib.sha256(json.dumps([name, family, params, people, part, time.time()], default=str).encode()).hexdigest()[:10]
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    jobs = [(fit_predict, params, c, s, seed, part) for c in conditions for s in group[c] for seed in seeds]
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            results = list(pool.map(_person, jobs))
    else:
        results = [_person(j) for j in jobs]
    rows, keep = [], {}
    for condition, subject, seed, y, P, fold, ids, seconds, error in results:
        row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "experiment": ident, "family": family, "name": name if part == "eeg" else f"{name}@{part}",
               "params": json.dumps(params, sort_keys=True, default=str), "people": people, "condition": condition, "subject": subject,
               "seed": seed, "seconds": round(seconds, 1), "commit": commit, "error": error}  # fmt: skip
        if not error:
            chance, score = 1 / P.shape[1], fold_mean(y, P, fold)
            q = np.clip(P / P.sum(1, keepdims=True), 1e-6, 1)
            row |= {"n_test": len(y), "chance": round(chance, 4), "score": round(score, 5), "kappa": round((score - chance) / (1 - chance), 5),
                    "log_loss": round(float(-np.log(q[np.arange(len(y)), y]).mean() / np.log(P.shape[1])), 4)}  # fmt: skip
            keep |= {f"{condition}|{subject}|{seed}|{k}": v for k, v in (("y", y), ("P", P.astype(np.float32)), ("fold", fold), ("id", ids.astype(str)))}
        rows.append(row)
    (OUT / "predictions").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"predictions/{ident}.npz", **keep)
    with open(LOG, "a", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        w = csv.DictWriter(f, FIELDS)
        if f.tell() == 0:
            w.writeheader()
        w.writerows(rows)
    t = pd.DataFrame(rows)
    if "score" not in t:
        raise RuntimeError(t.error.iloc[0])
    means = t.groupby("condition").kappa.mean()
    print(f"{ident} {name} {params} {people}: " + "  ".join(f"{c} {100 * v:+.1f}" for c, v in means.items())
          + f"  | mean kappa {100 * means.mean():+.2f}  errors {int((t.error != '').sum())}  {t.seconds.sum():.0f} s", flush=True)  # fmt: skip
    return t


def leaderboard(people="dev"):
    """Mean kappa (0 = chance, 100 = perfect) for each logged configuration, best first."""
    t = pd.read_csv(LOG, keep_default_na=False, na_values=[""])
    t = t[(t.people == people) & t.error.isna()]
    w = t.groupby(["family", "name", "params", "condition"]).kappa.mean().unstack() * 100
    w["sets"] = w.notna().sum(axis=1)
    w["mean"] = w.drop(columns="sets").mean(axis=1)
    return w.sort_values(["sets", "mean"], ascending=False).round(2).reset_index()


if __name__ == "__main__":
    pd.set_option("display.width", 220, "display.max_columns", 20, "display.max_rows", 200, "display.max_colwidth", 60)
    print(leaderboard(os.environ.get("PEOPLE", "dev")).to_string())
