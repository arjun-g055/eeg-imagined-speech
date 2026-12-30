"""Train the demo classifier: participant 1, `causal` filter, the replayed session held out.

uv run python -m demo.train --condition pronounced

Writes checkpoints/demo/<condition>.pt and .json. The held-out session is scored once, only to be reported.
"""

import argparse
import json
from datetime import date

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest
from sklearn.metrics import log_loss

from demo.stream import CHECKPOINTS
from src.models.networks import NETWORKS
from src.preprocessing.loader import load_trials
from src.training import deep
from src.training.run import ROOT
from src.training.splits import check_folds, make_folds

MODEL, SUBJECT, SESSION, SEED = "eegtcnet", 1, 1, 0


def primary_runs_complete(root=ROOT):
    """True once every primary run on inner speech has all its fits and predictions."""
    for model in ("bandpower_lr", *NETWORKS):
        for split in ("within", "loso"):
            name = f"{model}__{split}__inner__action__eeg"
            config, folds = (root / "experiments" / name / f for f in ("config.json", "splits.json"))
            if not (config.exists() and folds.exists() and (root / f"results/predictions/{name}.csv").exists()):
                return False
            config = json.loads(config.read_text())
            if len(config["fits"]) != len(json.loads(folds.read_text())) * len(config["seeds"]):
                return False
    return True


def main(condition):
    if condition == "inner" and not primary_runs_complete():
        raise SystemExit("refused: this scores inner-speech test data, so the primary runs must be complete first")
    X, meta, _ = load_trials("causal", condition, [SUBJECT])
    y = meta["label"].to_numpy()
    folds = make_folds(meta, "within")
    check_folds(folds, meta, "within", X)
    fold = next(f for f in folds if f["fold"] == f"sub-{SUBJECT:02d}_ses-{SESSION:02d}")
    net, (mean, std), history = deep.fit(
        MODEL, X, y, fold["train"], fold["val"], SEED, "cpu", **deep.SETTINGS["within"]
    )

    logits = {p: deep.logits(net, torch.from_numpy((X[fold[p]] - mean) / std)).numpy() for p in ("val", "test")}

    def loss(part, temperature):
        z = logits[part] / temperature
        proba = np.exp(z - z.max(1, keepdims=True))
        return log_loss(y[fold[part]], proba / proba.sum(1, keepdims=True), labels=range(4))

    temperature = float(minimize_scalar(lambda t: loss("val", t), bounds=(0.05, 20), method="bounded").x)
    correct = int((logits["test"].argmax(1) == y[fold["test"]]).sum())
    n = len(fold["test"])
    info = {
        "model": MODEL, "condition": condition, "subject": SUBJECT, "held_out_session": SESSION, "seed": SEED,
        "n_channels": X.shape[1], "n_times": X.shape[2], "epochs": len(history),
        "n_train": len(fold["train"]), "n_val": len(fold["val"]), "temperature": temperature,
        "log_loss_val": [loss("val", 1), loss("val", temperature)],
        "log_loss_held_out": [loss("test", 1), loss("test", temperature)],
        "log_loss_note": "[before, after] temperature scaling; guessing gives 1.386",
        "held_out_correct": correct, "held_out_trials": n,
        "p_above_chance": binomtest(correct, n, 0.25, alternative="greater").pvalue, "date": date.today().isoformat(),
    }  # fmt: skip
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    state = {"state_dict": net.state_dict(), "mean": torch.from_numpy(mean), "std": torch.from_numpy(std)}
    torch.save(state, CHECKPOINTS / f"{condition}.pt")
    (CHECKPOINTS / f"{condition}.json").write_text(json.dumps(info, indent=1))
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--condition", choices=("inner", "pronounced"), required=True)
    print(json.dumps(main(p.parse_args().condition), indent=1))
