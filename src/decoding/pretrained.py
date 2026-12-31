"""Frozen pretrained EEG models with the phase 2 folds and LDA (documentation/phase3/plan.md, section 6). Old data only.

    uv run python -m src.decoding.pretrained        # Research prototype. Not a medical device.
"""

import json
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

from src.decoding.core import assert_no_leak, band_covariances, log_power, outer_folds
from src.decoding.decoders import NARROW
from src.decoding.models import ShrinkageLDA
from src.evaluation.metrics import bootstrap_ci
from src.preprocessing.unified import SUBJECTS, load

ROOT = Path(__file__).resolve().parents[2]
OUT, CACHE = ROOT / "results/phase3", ROOT / "data/derived/phase3"
REVISIONS = {"cbramod": ("braindecode/cbramod-pretrained", "f97752d786"), "labram": ("braindecode/labram-pretrained", "c644177b77"),
             "reve": ("brain-bzh/reve-base", "33841986f6")}  # fmt: skip
TEN_TWENTY = ("Fp1 Fpz Fp2 AF7 AF3 AFz AF4 AF8 F7 F5 F3 F1 Fz F2 F4 F6 F8 FT7 FC5 FC3 FC1 FCz FC2 FC4 FC6 FT8 T7 C5 C3 C1 Cz C2 C4 C6 "
              "T8 TP7 CP5 CP3 CP1 CPz CP2 CP4 CP6 TP8 P7 P5 P3 P1 Pz P2 P4 P6 P8 PO7 PO3 POz PO4 PO8 O1 Oz O2").split()  # fmt: skip


def standard_names(names):
    """(columns, 10-20 names). The BioSemi names of ds_inner become the nearest 10-20 position (angle on the head)."""
    if "A1" not in names:
        return np.arange(len(names)), list(names)
    unit = lambda kind, use: np.array([(lambda v: v / np.linalg.norm(v))(kind[n]) for n in use])
    pos = lambda m: mne.channels.make_standard_montage(m).get_positions()["ch_pos"]
    near = unit(pos("standard_1005"), TEN_TWENTY) @ unit(pos("biosemi128"), names).T
    return near.argmax(1), TEN_TWENTY


def build(name, channels, n_times):
    from braindecode.models import REVE, CBraMod, Labram

    repo, revision = REVISIONS[name]
    if name == "cbramod":
        model = CBraMod.from_pretrained(repo, revision=revision)
    elif name == "labram":
        model = Labram.from_pretrained(repo, revision=revision, n_chans=128)
    else:
        model = REVE.from_pretrained(repo, revision=revision, n_outputs=2, n_chans=len(channels), n_times=n_times, sfreq=200,
                                     chs_info=[{"ch_name": c} for c in channels])  # fmt: skip
    return model.eval()


def embed(name, condition, subject, device):
    """(trials, channels x width): output tokens, mean over time. Each trial alone, so nothing is learned from test data."""
    path = CACHE / f"{name}_{condition}_{subject:02d}.npy"
    if path.exists():
        return np.load(path)
    X, _, info = load(condition, subject)
    columns, channels = standard_names(info["ch_names"])
    X = X[:, columns] - X[:, columns].mean(-1, keepdims=True)
    # published input scales: 100 uV for CBraMod and LaBraM; REVE has SD 1 and a limit of 15 SD
    X = np.clip(X / X.std((1, 2), keepdims=True), -15, 15) if name == "reve" else X / 100
    X = resample_poly(X, 25, 16, axis=-1)
    X = np.pad(X, ((0, 0), (0, 0), (0, -X.shape[-1] % 200)))
    X = torch.tensor(X, dtype=torch.float32)
    model = build(name, channels, X.shape[-1]).to(device)
    extra = {"ch_names": channels} if name == "labram" else {}
    with torch.no_grad():
        Z = torch.cat([model(x.to(device), return_features=True, **extra)["tokens"].mean(2).flatten(1).cpu() for x in X.split(32)]).numpy()
    if not np.isfinite(Z).all() or Z.std(0).max() < 1e-6:
        raise ValueError(f"unusable features: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, Z)
    return Z


def splits(condition, meta):
    label, every = meta.label.to_numpy(), np.arange(len(meta))
    out = {"clean": outer_folds(meta, condition)}
    if condition == "bcic":  # these two leak: epochs of one cue are on both sides
        official = meta.official_split.to_numpy()
        out["official"] = [(every[official != "test"], every[official == "test"])]
        out["random"] = list(StratifiedKFold(5, shuffle=True, random_state=0).split(every, label))
    return out


def main(device="mps"):
    rows = []
    for name in (*REVISIONS, "band_power"):
        for condition in SUBJECTS:
            for subject in SUBJECTS[condition]:
                X, meta, _ = load(condition, subject)
                meta = meta.reset_index(drop=True)
                label = meta.label.to_numpy()
                Z = embed(name, condition, subject, device) if name in REVISIONS else log_power(band_covariances(X, 128))[:, NARROW].reshape(len(X), -1)
                for split, folds in splits(condition, meta).items():
                    s = []
                    for train, test in folds:
                        if split == "clean":
                            assert_no_leak(meta, train, test)
                        s.append(balanced_accuracy_score(label[test], ShrinkageLDA().fit(Z[train], label[train]).predict(Z[test])))
                    rows.append({"model": name, "condition": condition, "split": split, "subject": subject,
                                 "chance": 1 / len(np.unique(label)), "score": np.mean(s)})  # fmt: skip
            print(name, condition, {k: round(100 * g.score.mean(), 1) for k, g in pd.DataFrame(rows).query("model == @name and condition == @condition").groupby("split")}, flush=True)
    t = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    t.to_csv(OUT / "pretrained_people.csv", index=False, float_format="%.5f")
    base = t[t.model == "band_power"].set_index(["condition", "split", "subject"]).score
    table, verdict = [], {}
    for (m, c, s), g in t.groupby(["model", "condition", "split"]):
        gain = g.score.to_numpy() - base.loc[c, s].loc[g.subject].to_numpy()
        low, high = bootstrap_ci(g.score)
        table.append({"model": m, "condition": c, "split": s, "n": len(g), "chance": g.chance.iloc[0], "mean": g.score.mean(),
                      "ci_low": low, "ci_high": high, "gain": gain.mean()})  # fmt: skip
    table = pd.DataFrame(table)
    table.to_csv(OUT / "pretrained.csv", index=False, float_format="%.5f")
    for m, g in table[(table.split == "clean") & (table.model != "band_power")].groupby("model"):
        verdict[m] = {"mean_gain": float(g.gain.mean()), "sets_better": int((g.gain > 0).sum()),
                      "goes_to_new_test": bool(g.gain.mean() >= 0.02 and (g.gain > 0).sum() >= 3)}  # fmt: skip
    (OUT / "pretrained_verdict.json").write_text(json.dumps({"rule": "mean gain >= 2 points and better in >= 3 of 4 sets", "device": device,
        "torch": torch.__version__, "weights": REVISIONS, "models": verdict}, indent=1))  # fmt: skip
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
