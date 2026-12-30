"""Null distribution of bandpower_lr per participant: labels permuted within session, whole procedure repeated.

uv run python -m src.training.permute --split within --condition inner

Writes results/permutations/<run_id>.csv (permutation, subject, bacc). Every fold is refitted, including the choice of
C. The observed score comes from results/predictions/<run_id>.csv, so p = (1 + #(null >= observed)) / (1 + n).
Words were balanced within each run, so shuffling within a session gives a close, not an exact, p-value.
"""

import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score

from src.models.classical import log_bandpower, tuned_logreg
from src.training import run
from src.training.splits import check_folds, inner_groups, make_folds, shuffle_labels


def one_permutation(features, meta, folds, split, number):
    y = shuffle_labels(meta["label"].to_numpy(), meta, np.arange(len(meta)), np.random.default_rng(number))
    rows = []
    for f in folds:
        seen = np.concatenate([f["train"], f["val"]])
        groups = inner_groups(meta, seen, split)
        clf = tuned_logreg(len(set(groups))).fit(features[seen], y[seen], groups=groups)
        bacc = balanced_accuracy_score(y[f["test"]], clf.predict(features[f["test"]]))
        rows.append((number, meta["subject"].iloc[f["test"][0]], bacc))
    return pd.DataFrame(rows, columns=["permutation", "subject", "bacc"]).groupby(
        ["permutation", "subject"], as_index=False
    ).mean()  # fmt: skip


def main(argv=None, out=run.ROOT):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=("within", "loso"), required=True)
    p.add_argument("--condition", choices=("inner", "pronounced"), required=True)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args(argv)
    a = run.parse(["--model", "bandpower_lr", "--split", args.split, "--condition", args.condition])
    X, meta, info = run.load_data(a)
    folds = make_folds(meta, a.split)
    check_folds(folds, meta, a.split, X)
    features = log_bandpower(X, info["sfreq"])
    path = out / "results/permutations" / f"{run.run_id(a)}.csv"
    done = [pd.read_csv(path)] if path.exists() else []
    have = set(done[0]["permutation"]) if done else set()
    jobs = (delayed(one_permutation)(features, meta, folds, a.split, i) for i in range(args.n) if i not in have)
    for i, null in enumerate(Parallel(args.jobs, return_as="generator_unordered")(jobs), 1):
        done.append(null)
        if i % 50 == 0:
            run.write(path, pd.concat(done).to_csv(index=False))
    run.write(path, pd.concat(done).to_csv(index=False))
    print(f"{run.run_id(a)}: {args.n} permutations, null mean {pd.concat(done)['bacc'].mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
