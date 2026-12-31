"""Evidence over repeated trials of one word: mean log probability over the real repetitions of a cue. No refit, no selection.

    uv run python -m src.phase4.accumulate <experiment id>
Research prototype. Not a medical device. Replay of recorded data.
"""

import sys

import numpy as np
import pandas as pd

from src.phase4.harness import OUT, fold_mean


def by_repetition(ident, condition="bcic"):
    """Rows: person, repetitions used, accuracy for whole cues, and for groups of trials of DIFFERENT cues of the same word."""
    rows = []
    with np.load(OUT / f"predictions/{ident}.npz") as z:
        for key in [k for k in z.files if k.startswith(condition + "|") and k.endswith("|y")]:
            base, subject = key[:-2], int(key.split("|")[1])
            y, L, fold = z[key], np.log(np.clip(z[base + "|P"], 1e-6, 1)), z[base + "|fold"]
            reps = {"bcic": 4, "agu_trad": 3}[condition]
            if condition == "bcic":
                from src.phase4.data import load

                cue = load(condition, subject)[1].cue_group.to_numpy()
            else:
                cue = np.arange(len(y)) // reps
            table = pd.DataFrame(L).assign(y=y, fold=fold, cue=cue).groupby("cue")
            for k in range(1, reps + 1):
                g = table.head(k).groupby("cue").mean()
                rows.append(dict(condition=condition, subject=subject, repetitions=k, chance=1 / L.shape[1],
                                 score=fold_mean(g.y.astype(int).to_numpy(), g[list(range(L.shape[1]))].to_numpy(), g.fold.to_numpy())))  # fmt: skip
    return pd.DataFrame(rows)


if __name__ == "__main__":
    t = pd.concat([by_repetition(sys.argv[1], c) for c in ("bcic", "agu_trad")])
    print(t.groupby(["condition", "repetitions"])[["chance", "score"]].mean().round(4))
