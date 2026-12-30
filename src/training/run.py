"""Run one experiment: every fold and seed of one model on one data selection.

uv run python -m src.training.run --model eegnet --split loso --condition pronounced

Finished (fold, seed) pairs are kept when a stopped run is started again. A finished run is never repeated: move its
files to results/superseded/ first. File formats are defined in documentation/interfaces.md.
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score

from src.models.classical import C_GRID, bandpower_lr, dummy
from src.models.networks import NETWORKS
from src.training import deep
from src.training.splits import check_folds, inner_groups, make_folds, shuffle_labels

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("dummy_most_frequent", "dummy_stratified", "bandpower_lr", *NETWORKS)
CHECKSUMS = ROOT / "src/preprocessing/ds003626_sha256.txt"
PACKAGES = ("numpy", "scipy", "scikit-learn", "torch", "braindecode", "pandas", "mne")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--split", choices=("within", "loso"), required=True)
    p.add_argument("--condition", choices=("inner", "pronounced"), required=True)
    p.add_argument("--window", choices=("precue", "cue", "action", "late_action"), default="action")
    p.add_argument("--picks", choices=("eeg", "eog", "emg"), default="eeg")
    p.add_argument("--montage", type=int, choices=(128, 64, 32, 16, 8), default=128)
    p.add_argument("--exclude-flagged", action="store_true", help="drop trials flagged for mouth EMG by the authors")
    p.add_argument("--shuffled", action="store_true", help="permute training labels within session")
    p.add_argument("--seeds", type=int, nargs="+", help="default 0 1 2; seeds can be added to a finished run later")
    p.add_argument("--device", choices=("cpu", "mps"), default="cpu", help="cpu was faster: device_timing.csv")
    p.add_argument("--jobs", type=int, help="fits run at the same time (default 4; 1 for networks with loso)")
    a = p.parse_args(argv)
    # Measured on this Mac: batch 64 is fastest as one fit with 4 threads, batch 16 as 4 fits with 1 thread each.
    big = a.model in NETWORKS and a.split == "loso"
    a.jobs, a.threads = a.jobs or (1 if big else 4), 4 if big else 1
    return a


def run_id(a):
    picks = a.picks + (str(a.montage) if a.montage != 128 else "") + ("-noflag" if a.exclude_flagged else "")
    return "__".join([a.model, a.split, a.condition, a.window, picks] + ["shuffled"] * a.shuffled)


def filter_config(window):
    """Zero-phase filters smear the cue backwards, so the pre-cue control uses the causal filter."""
    return "causal" if window == "precue" else "model"


def load_data(a):
    from src.preprocessing.loader import MONTAGES, load_trials

    picks = MONTAGES[a.montage] if a.montage != 128 else a.picks
    X, meta, info = load_trials(filter_config(a.window), a.condition, window=a.window, picks=picks)
    if a.exclude_flagged:
        keep = ~meta["emg_flag_authors"].to_numpy(bool)
        X, meta = X[keep], meta[keep].reset_index(drop=True)
    return X, meta, info


def fit_one(a, X, meta, sfreq, fold, fold_number, seed, checkpoint):
    """Train on one fold and seed; return (predictions, history, fit record)."""
    start = time.perf_counter()
    torch.set_num_threads(a.threads)
    y = meta["label"].to_numpy()
    seen = np.concatenate([fold["train"], fold["val"]])
    if a.shuffled:
        y = shuffle_labels(y, meta, seen, np.random.default_rng([seed, fold_number]))
    record, history = {"fold": fold["fold"], "seed": seed}, None
    if a.model in NETWORKS:
        net, stats, history = deep.fit(
            a.model, X, y, fold["train"], fold["val"], seed, a.device, **deep.SETTINGS[a.split]
        )
        proba = deep.predict_proba(net, stats, X[fold["test"]], a.device)
        history.insert(0, "seed", seed)
        history.insert(0, "fold", fold["fold"])
        record |= {"epochs": len(history), "best_epoch": int(history["epoch"][history["val_loss"].idxmin()])}
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": net.state_dict(), "mean": stats[0], "std": stats[1]}, checkpoint)
    else:
        # No early stopping, so these models train on the validation rows too.
        if a.model == "bandpower_lr":
            groups = inner_groups(meta, seen, a.split)
            clf = bandpower_lr(sfreq, len(set(groups))).fit(X[seen], y[seen], clf__groups=groups)
            record["C"] = 1 / clf["clf"].best_params_["lr__alpha"]
        else:
            clf = dummy(a.model, seed).fit(X[seen], y[seen])
        if list(clf.classes_) != [0, 1, 2, 3]:
            raise RuntimeError(f"{fold['fold']}: training data lack a class")
        proba = clf.predict_proba(X[fold["test"]])
    test = meta.iloc[fold["test"]]
    pred = test[["trial_id", "subject", "session"]].assign(
        fold=fold["fold"], seed=seed, y_true=test["label"], y_pred=proba.argmax(1)
    )
    pred[["p0", "p1", "p2", "p3"]] = proba
    record["seconds"] = round(time.perf_counter() - start, 3)
    return pred, history, record


def write(path, text):
    """Replace the file in one step, so a stopped run cannot leave half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def provenance():
    git = lambda *x: subprocess.run(["git", *x], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    source = b"".join(p.read_bytes() for p in sorted((ROOT / "src").rglob("*.py")))
    return {
        "started": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git("rev-parse", "HEAD"),
        "src_uncommitted_changes": bool(git("status", "--porcelain", "--", "src")),
        "src_sha256": hashlib.sha256(source).hexdigest(),
    }


def main(argv=None, out=ROOT):
    a = parse(argv)
    if a.montage != 128 and a.picks != "eeg":
        raise SystemExit("--montage applies to --picks eeg only")
    name = run_id(a)
    exp, pred_path = out / "experiments" / name, out / "results/predictions" / f"{name}.csv"
    X, meta, info = load_data(a)
    folds = make_folds(meta, a.split)
    check_folds(folds, meta, a.split)
    repeatable = a.model == "dummy_most_frequent" or (a.model == "bandpower_lr" and not a.shuffled)
    seeds = [0] if repeatable else a.seeds or [0, 1, 2]

    ids = meta["trial_id"].to_numpy()
    splits = [{"fold": f["fold"]} | {p: ids[f[p]].tolist() for p in ("train", "val", "test")} for f in folds]
    identity = {
        "run_id": name, "model": a.model, "split": a.split, "condition": a.condition, "window": a.window,
        "picks": a.picks, "montage": a.montage if a.picks == "eeg" else None, "exclude_flagged": a.exclude_flagged,
        "shuffled": a.shuffled, "filter_config": filter_config(a.window),
        "n_trials": len(meta), "n_channels": X.shape[1], "n_times": X.shape[2], "sfreq": float(info["sfreq"]),
        "settings": deep.SETTINGS[a.split] | {"optimiser": "Adam", "learning_rate": deep.LEARNING_RATE}
        if a.model in NETWORKS else {"C_grid": list(C_GRID)} if a.model == "bandpower_lr" else {},
        "device": a.device if a.model in NETWORKS else "cpu",
        "threads_per_fit": a.threads,
        "packages": {p: version(p) for p in PACKAGES} | {"python": platform.python_version()},
        "dataset_checksum_file_sha256": hashlib.sha256(CHECKSUMS.read_bytes()).hexdigest()
        if CHECKSUMS.exists() else None,
    }  # fmt: skip

    config, preds, histories = identity | {"seeds": seeds, "sessions": [], "fits": []}, [], []
    if (exp / "config.json").exists():
        old = json.loads((exp / "config.json").read_text())
        changed = [k for k in identity if old.get(k) != identity[k]]
        if changed or json.loads((exp / "splits.json").read_text()) != splits:
            raise SystemExit(f"{name}: existing run used different {changed or 'splits'}; move it away first")
        config = old | {"seeds": sorted(set(old["seeds"]) | set(seeds))}
        if pred_path.exists():
            preds = [pd.read_csv(pred_path)]
    done = {(f, s) for p in preds for f, s in zip(p["fold"], p["seed"])}
    # A run stopped between two writes may hold records of a fit whose predictions were never saved.
    config["fits"] = [r for r in config["fits"] if (r["fold"], r["seed"]) in done]
    if done and (exp / "history.csv").exists():
        h = pd.read_csv(exp / "history.csv")
        histories = [h[[k in done for k in zip(h["fold"], h["seed"])]]]
    todo = [(i, f, s) for s in seeds for i, f in enumerate(folds) if (f["fold"], s) not in done]
    if not todo:
        print(f"{name}: already complete", flush=True)
        return
    print(f"{name}: {len(todo)} fits to do, {len(done)} kept", flush=True)

    session = provenance() | {"jobs": a.jobs, "wall_seconds": 0}
    config["sessions"].append(session)
    write(exp / "splits.json", json.dumps(splits))
    start = time.perf_counter()
    results = Parallel(n_jobs=a.jobs, return_as="generator_unordered")(
        delayed(fit_one)(a, X, meta, info["sfreq"], f, i, s, out / "checkpoints" / name / f"{f['fold']}_seed-{s}.pt")
        for i, f, s in todo
    )
    for pred, history, record in results:
        preds.append(pred)
        config["fits"].append(record)
        session["wall_seconds"] = round(time.perf_counter() - start, 1)
        # Predictions decide what counts as done, so they are written last.
        if history is not None:
            histories.append(history)
            write(exp / "history.csv", pd.concat(histories).to_csv(index=False))
        write(exp / "config.json", json.dumps(config, indent=1))
        write(pred_path, pd.concat(preds).to_csv(index=False))

    final = pd.read_csv(pred_path)
    expected = {(t, s) for t in ids for s in config["seeds"]}
    if len(final) != len(expected) or set(zip(final["trial_id"], final["seed"])) != expected:
        raise RuntimeError(f"{name}: every trial must be predicted exactly once per seed")
    scores = [balanced_accuracy_score(g["y_true"], g["y_pred"]) for _, g in final.groupby(["fold", "seed"])]
    print(f"{name}: mean fold balanced accuracy {np.mean(scores):.3f}, {session['wall_seconds']} s", flush=True)


if __name__ == "__main__":
    main()
