"""Audit of the frozen pretrained models: weights, single-trial embedding, split labels, LaBraM norm. Research prototype.

    HF_HUB_OFFLINE=1 uv run python -m verification.phase3.pretrained_check
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from scipy.signal import resample_poly
from sklearn.metrics import balanced_accuracy_score

from src.decoding.models import ShrinkageLDA
from src.decoding.pretrained import CACHE, REVISIONS, build, splits, standard_names
from src.preprocessing.unified import SUBJECTS, load

warnings.filterwarnings("ignore")
X, meta, info = load("bcic", 1)
columns, channels = standard_names(info["ch_names"])
print("bcic: channels", len(channels), "samples", X.shape[-1], "sd", X.std().round(2))
norm = {}
for name, (repo, revision) in REVISIONS.items():
    raw = X[:6, columns] - X[:6, columns].mean(-1, keepdims=True)
    raw = np.clip(raw / raw.std((1, 2), keepdims=True), -15, 15) if name == "reve" else raw / 100
    x = resample_poly(raw, 25, 16, axis=-1)
    x = torch.tensor(np.pad(x, ((0, 0), (0, 0), (0, -x.shape[-1] % 200))), dtype=torch.float32)
    model = build(name, channels, x.shape[-1])
    try:
        weights = load_file(hf_hub_download(repo, "model.safetensors", revision=revision))
    except Exception as e:  # not cached under this name
        print(name, "file not read:", type(e).__name__, e)
        continue
    state = model.state_dict()
    same = [k for k, v in weights.items() if k in state and state[k].shape == v.shape and torch.equal(state[k].cpu(), v)]
    different = [k for k in weights if k in state and k not in same]
    print(f"\n{name}: file {len(weights)} tensors, model {len(state)}; equal {len(same)}; different {different[:6]}; "
          f"only in file {[k for k in weights if k not in state][:8]}; only in model {[k for k in state if k not in weights][:8]}")  # fmt: skip
    norm[name] = {k: v.numpy() for k, v in weights.items() if "norm" in k and k.split(".")[0] in ("norm", "fc_norm")}
    if name == "labram":
        print("  model fc_norm: weight all 1:", bool((state["fc_norm.weight"] == 1).all()), "bias all 0:", bool((state["fc_norm.bias"] == 0).all()))
    extra = {"ch_names": channels} if name == "labram" else {}
    f = lambda v: model(v, return_features=True, **extra)["tokens"].mean(2).flatten(1).numpy()
    with torch.no_grad():
        batch, alone = f(x), np.concatenate([f(x[i : i + 1]) for i in range(len(x))])
        other = f(torch.cat([x[:1], 50 * torch.randn_like(x[1:])]))[0]
    saved = np.load(CACHE / f"{name}_bcic_01.npy")[: len(x)]
    big = np.abs(alone).max()
    print(f"  largest difference / largest value: alone-batch {np.abs(alone - batch).max() / big:.1e}, "
          f"other trials replaced {np.abs(other - batch[0]).max() / big:.1e}, saved file {np.abs(saved - alone).max() / big:.1e}; training mode {model.training}")  # fmt: skip

rows = []
for s in SUBJECTS["bcic"]:
    _, m, _ = load("bcic", s)
    m = m.reset_index(drop=True)
    y, g = m.label.to_numpy(), m.cue_group.to_numpy()
    for split, folds in splits("bcic", m).items():
        r = {"split": split, "test_with_cue_mate_in_training": np.mean([np.isin(g[b], g[a]).mean() for a, b in folds]), "test": np.mean([len(b) for _, b in folds])}
        for name in REVISIONS:
            Z = np.load(CACHE / f"{name}_bcic_{s:02d}.npy")
            r[name] = np.mean([balanced_accuracy_score(y[b], ShrinkageLDA().fit(Z[a], y[a]).predict(Z[b])) for a, b in folds])
        rows.append(r)
print("\n", (pd.DataFrame(rows).groupby("split").mean()).round(4).to_string())

# LaBraM: the pretraining norm (scale and shift for each feature) on the saved features; LDA scales each feature itself
if "norm.weight" in norm.get("labram", {}):
    w, b0 = (norm["labram"][f"norm.{k}"].astype(float) for k in ("weight", "bias"))
    changed = total = 0
    for s in SUBJECTS["bcic"][:5]:
        _, m, _ = load("bcic", s)
        y, Z = m.label.to_numpy(), np.load(CACHE / f"labram_bcic_{s:02d}.npy").astype(float)
        N = (Z.reshape(len(Z), -1, len(w)) * w + b0).reshape(len(Z), -1)
        for a, b in splits("bcic", m.reset_index(drop=True))["clean"]:
            one, two = (ShrinkageLDA().fit(v[a], y[a]).predict(v[b]) for v in (Z, N))
            changed, total = changed + (one != two).sum(), total + len(b)
    print(f"LaBraM with the pretraining norm: {changed} of {total} predictions change (5 people)")
