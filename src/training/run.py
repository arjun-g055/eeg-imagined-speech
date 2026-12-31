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
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score

from src.models.classical import C_GRID, bandpower_lr, dummy, signed_eog, signed_eog_lr
from src.models.networks import NETWORKS
from src.training import deep
from src.training.splits import check_folds, inner_groups, make_folds, other_participant, remove_participants, shuffle_labels

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("dummy_most_frequent", "dummy_stratified", "bandpower_lr", "signed_eog_lr", *NETWORKS)
CHECKSUMS = ROOT / "src/preprocessing/ds003626_sha256.txt"
PACKAGES = ("numpy", "scipy", "scikit-learn", "torch", "braindecode", "pandas", "mne")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--split", choices=("within", "loso"), required=True)
    p.add_argument("--condition", choices=("inner", "pronounced", "visualized"), required=True)
    p.add_argument("--window", choices=("precue", "cue", "action", "late_action", "end_action"), default="action")
    p.add_argument("--picks", choices=("eeg", "eog", "emg"), default="eeg")
    p.add_argument("--montage", type=int, choices=(128, 64, 32, 16, 8), default=128)
    p.add_argument("--exclude-flagged", action="store_true", help="drop trials flagged for mouth EMG by the authors")
    p.add_argument("--without", choices=("twin", "other"), help="only the loso folds of participants with a twin (same "
                   "word order), trained without the twin, or without one other participant for comparison")
    p.add_argument("--transfer", action="store_true", help="within: also predict the visualized trials of the held-out "
                   "session with the same models")  # fmt: skip
    p.add_argument("--shuffled", action="store_true", help="permute training labels within session")
    p.add_argument("--device", choices=("cpu", "mps"), default="mps", help="for networks; experiments/device_timing.csv")
    p.add_argument("--jobs", type=int, help="fits run at the same time (default 4; 1 for networks on mps or with loso)")
    a = p.parse_args(argv)
    if (a.without and a.split != "loso") or (a.transfer and a.split != "within"):
        p.error("--without applies to --split loso, --transfer to --split within")
    if a.model == "signed_eog_lr":
        a.picks = "eog"
        if a.window == "precue":
            p.error("signed_eog_lr uses the time before the cue as its baseline")
    # On the CPU, batch 64 is fastest as one fit with 4 threads, batch 16 as 4 fits with 1 thread each.
    network, gpu = a.model in NETWORKS, a.model in NETWORKS and a.device == "mps"
    a.jobs = a.jobs or (1 if gpu or (network and a.split == "loso") else 4)
    a.threads = 4 if network and a.split == "loso" and not gpu else 1
    return a


def run_id(a):
    picks = a.picks + (str(a.montage) if a.montage != 128 else "") + ("-noflag" if a.exclude_flagged else "") + (f"-no{a.without}" if a.without else "")
    return "__".join([a.model, a.split, a.condition, a.window, picks] + ["shuffled"] * a.shuffled)


def filter_config(window):
    """Zero-phase filters smear the cue backwards, so the pre-cue control uses the causal filter."""
    return "causal" if window == "precue" else "model"


def with_condition(a, condition):
    return argparse.Namespace(**vars(a) | {"condition": condition})


def transfer_id(a):
    """Name of the predictions for visualized trials by the models of run ``a``."""
    return run_id(with_condition(a, "visualized")) + f"-from-{a.condition}"


def load_data(a):
    from src.preprocessing.loader import HEOG_SIGN, MONTAGES, VEOG_SIGN, WINDOWS, load_trials

    if a.model == "signed_eog_lr":
        window = WINDOWS[a.window]
        X, meta, info = load_trials("model", a.condition, window=(0.0, window[1]), picks="eog")
        X = signed_eog(X, info["sfreq"], np.stack([meta["subject"].map(s) for s in (HEOG_SIGN, VEOG_SIGN)], axis=1), window)
        return X, meta, info | {"sfreq": 4.0}
    picks = MONTAGES[a.montage] if a.montage != 128 else a.picks
    X, meta, info = load_trials(filter_config(a.window), a.condition, window=a.window, picks=picks)
    if a.exclude_flagged:
        keep = ~meta["emg_flag_authors"].to_numpy(bool)
        X, meta = X[keep], meta[keep].reset_index(drop=True)
    return X, meta, info


def twin_list():
    from src.preprocessing.loader import TWINS

    return TWINS


def fit_one(a, X, meta, sfreq, fold, fold_number, seed, checkpoint, other=None):
    """Train on one fold and seed; return (predictions, history, fit record, predictions for ``other`` = (X, meta))."""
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
        predict = partial(deep.predict_proba, net, stats, device=a.device)
        history.insert(0, "seed", seed)
        history.insert(0, "fold", fold["fold"])
        record |= {"epochs": len(history), "best_epoch": int(history["epoch"][history["val_loss"].idxmin()])}
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": net.state_dict(), "mean": stats[0], "std": stats[1]}, checkpoint)
    else:
        # No early stopping, so these models train on the validation rows too.
        if a.model in ("bandpower_lr", "signed_eog_lr"):
            groups = inner_groups(meta, seen, a.split)
            n = len(set(groups))
            clf = bandpower_lr(sfreq, n) if a.model == "bandpower_lr" else signed_eog_lr(n)
            clf.fit(X[seen], y[seen], clf__groups=groups)
            record["C"] = 1 / clf["clf"].best_params_["lr__alpha"]
        else:
            clf = dummy(a.model, seed).fit(X[seen], y[seen])
        if list(clf.classes_) != [0, 1, 2, 3]:
            raise RuntimeError(f"{fold['fold']}: training data lack a class")
        predict = clf.predict_proba

    def table(x, rows):
        proba = predict(x)
        out = rows[["trial_id", "subject", "session"]].assign(
            fold=fold["fold"], seed=seed, y_true=rows["label"], y_pred=proba.argmax(1)
        )
        out[["p0", "p1", "p2", "p3"]] = proba
        return out

    test, moved = meta.iloc[fold["test"]], None
    pred = table(X[fold["test"]], test)
    if other is not None:
        X2, meta2 = other
        same = (meta2["subject"] == test["subject"].iloc[0]) & (meta2["session"] == test["session"].iloc[0])
        moved = table(X2[same.to_numpy()], meta2[same])
    record["seconds"] = round(time.perf_counter() - start, 3)
    return pred, history, record, moved


def write(path, text):
    """Replace the file in one step, so a stopped run cannot leave half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def training_code_hash():
    files = [f for folder in ("models", "training") for f in sorted((ROOT / "src" / folder).glob("*.py"))]
    files.append(ROOT / "src/preprocessing/loader.py")
    return hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()


def provenance():
    git = lambda *x: subprocess.run(["git", *x], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    return {
        "started": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git("rev-parse", "HEAD"),
        "src_uncommitted_changes": bool(git("status", "--porcelain", "--", "src")),
        "training_code_sha256": training_code_hash(),
    }


def main(argv=None, out=ROOT):
    a = parse(argv)
    if a.montage != 128 and a.picks != "eeg":
        raise SystemExit("--montage applies to --picks eeg only")
    name = run_id(a)
    exp, pred_path = out / "experiments" / name, out / "results/predictions" / f"{name}.csv"
    X, meta, info = load_data(a)
    folds, removed = make_folds(meta, a.split), None
    if a.without:
        removed = twin_list() if a.without == "twin" else other_participant(folds, meta, twin_list())
        folds = remove_participants(folds, meta, removed)
    check_folds(folds, meta, a.split, X, removed)
    other, moved_path = None, out / "results/predictions" / f"{transfer_id(a)}.csv"
    if a.transfer:
        other = load_data(with_condition(a, "visualized"))[:2]
        if set(other[1]["trial_id"]) & set(meta["trial_id"]):
            raise RuntimeError("visualized trials overlap with the training condition")
    seeds = [0] if a.model == "dummy_most_frequent" or (a.model.endswith("_lr") and not a.shuffled) else [0, 1, 2]

    ids = meta["trial_id"].to_numpy()
    splits = [{"fold": f["fold"]} | {p: ids[f[p]].tolist() for p in ("train", "val", "test")} for f in folds]
    identity = {
        "run_id": name, "model": a.model, "split": a.split, "condition": a.condition, "window": a.window,
        "picks": a.picks, "montage": a.montage if a.picks == "eeg" else None, "exclude_flagged": a.exclude_flagged, 
        "without": a.without, "transfer_run_id": transfer_id(a) if a.transfer else None,
        "shuffled": a.shuffled, "filter_config": filter_config(a.window), "seeds": seeds,
        "n_trials": len(meta), "n_channels": X.shape[1], "n_times": X.shape[2], "sfreq": float(info["sfreq"]),
        "settings": deep.SETTINGS[a.split] | {"optimiser": "Adam", "learning_rate": deep.LEARNING_RATE}
        if a.model in NETWORKS else {"C_grid": list(C_GRID)} if a.model.endswith("_lr") else {},
        "device": a.device if a.model in NETWORKS else "cpu",
        "threads_per_fit": a.threads,
        "packages": {p: version(p) for p in PACKAGES} | {"python": platform.python_version()},
        "dataset_checksum_file_sha256": hashlib.sha256(CHECKSUMS.read_bytes()).hexdigest()
        if CHECKSUMS.exists() else None,
        "data_sha256": hashlib.sha256(X.tobytes() + meta.to_csv().encode()).hexdigest(),
    }  # fmt: skip

    config, preds, histories, moved = identity | {"sessions": [], "fits": []}, [], [], []
    if (exp / "config.json").exists():
        old = json.loads((exp / "config.json").read_text())
        changed = [k for k in identity if k in old and old[k] != identity[k]]  # a run may predate a key
        if changed or json.loads((exp / "splits.json").read_text()) != splits:
            raise SystemExit(f"{name}: existing run used different {changed or 'splits'}; move it away first")
        config = old
        if pred_path.exists():
            preds = [pd.read_csv(pred_path)]
            if a.transfer:
                if not moved_path.exists():
                    raise SystemExit(f"{name}: existing run has no transfer predictions; move it away first")
                moved = [pd.read_csv(moved_path)]
    done = {(f, s) for p in preds for f, s in zip(p["fold"], p["seed"])}
    # A run stopped between two writes may hold records of a fit whose predictions were never saved.
    config["fits"] = [r for r in config["fits"] if (r["fold"], r["seed"]) in done]
    if done and (exp / "history.csv").exists():
        h = pd.read_csv(exp / "history.csv")
        histories = [h[[k in done for k in zip(h["fold"], h["seed"])]]]
    moved = [m[[k in done for k in zip(m["fold"], m["seed"])]] for m in moved]
    todo = [(i, f, s) for s in seeds for i, f in enumerate(folds) if (f["fold"], s) not in done]
    if not todo:
        print(f"{name}: already complete", flush=True)
        return
    if done and config["sessions"][-1].get("training_code_sha256") != training_code_hash():
        raise SystemExit(f"{name}: the training code changed since this run was stopped; move it away first")
    print(f"{name}: {len(todo)} fits to do, {len(done)} kept", flush=True)

    session = provenance() | {"jobs": a.jobs, "wall_seconds": 0}
    config["sessions"].append(session)
    write(exp / "splits.json", json.dumps(splits))
    start = time.perf_counter()
    results = Parallel(n_jobs=a.jobs, return_as="generator_unordered")(
        delayed(fit_one)(
            a, X, meta, info["sfreq"], f, i, s, out / "checkpoints" / name / f"{f['fold']}_seed-{s}.pt", other
        )
        for i, f, s in todo
    )
    for pred, history, record, extra in results:
        preds.append(pred)
        config["fits"].append(record)
        session["wall_seconds"] = round(time.perf_counter() - start, 1)
        # Predictions decide what counts as done, so they are written last.
        if history is not None:
            histories.append(history)
            write(exp / "history.csv", pd.concat(histories).to_csv(index=False))
        if extra is not None:
            moved.append(extra)
            write(moved_path, pd.concat(moved).to_csv(index=False))
        write(exp / "config.json", json.dumps(config, indent=1))
        write(pred_path, pd.concat(preds).to_csv(index=False))

    final = pd.read_csv(pred_path)
    expected = {(t, s) for f in splits for t in f["test"] for s in seeds}
    if len(final) != len(expected) or set(zip(final["trial_id"], final["seed"])) != expected:
        raise RuntimeError(f"{name}: every trial must be predicted exactly once per seed")
    if a.transfer:
        final_moved = pd.concat(moved)
        if len(final_moved) != len(other[1]) * len(seeds) or final_moved.duplicated(["trial_id", "seed"]).any():
            raise RuntimeError(f"{name}: every visualized trial must be predicted exactly once per seed")
    scores = [balanced_accuracy_score(g["y_true"], g["y_pred"]) for _, g in final.groupby(["fold", "seed"])]
    print(f"{name}: mean fold balanced accuracy {np.mean(scores):.3f}, {session['wall_seconds']} s", flush=True)


if __name__ == "__main__":
    main()
