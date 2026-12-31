"""Finding 4d: do the EEG decoder and the muscle (eye, pre-word) decoder give the same words? Null: both decoders learn from the same shuffled labels.
PHASE4_UNLOCK=sealed uv run python verification/phase4/shared_guesses.py . Research prototype. Not a medical device."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from reference_null import folds, signals

RUNS, PARTS = 40, ("eeg", "emg", "eog", "pre")
PEOPLE = [("ds_inner", s) for s in range(2, 11, 2)] + [("araya_covert", s) for s in range(4, 10)]


def measures(g, h, y):
    k = y.max() + 1
    same = (g == h).mean() - (np.bincount(g, minlength=k) @ np.bincount(h, minlength=k)) / len(g) ** 2
    right = h == y
    return 100 * same, 100 * ((g == y)[right].mean() - (g == y)[~right].mean())


def person(a):
    from src.decoding.core import band_covariances
    from src.decoding.models import PerBand, ShrinkageLDA

    c, s = a
    guess = {}
    for part in PARTS:
        X, meta = signals(c, s, part)
        y, fold, guess[part] = meta.label.to_numpy(), folds(meta, c), np.zeros((1 + RUNS, len(X)), int)
        for f in np.unique(fold):
            tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            limit = 5 * 1.4826 * np.median(np.abs(X[tr]), axis=(0, 2), keepdims=True)
            C, T = (band_covariances(X[r].clip(-limit, limit), 128)[:, :5] for r in (tr, te))
            m = PerBand("tangent").fit(C)
            A, B = m.transform(C), m.transform(T)
            rng = np.random.default_rng([s, int(f), 17])  # the same shuffled labels for every part
            for i in range(1 + RUNS):
                guess[part][i, te] = ShrinkageLDA().fit(A, y[tr] if i == 0 else rng.permutation(y[tr])).predict(B)
    return {p: [measures(guess["eeg"][i], guess[p][i], y) for i in range(1 + RUNS)] for p in PARTS[1:]}


if __name__ == "__main__":
    with ProcessPoolExecutor(3, mp_context=get_context("spawn")) as pool:
        r = list(pool.map(person, PEOPLE))
    out = {}
    for p in PARTS[1:]:
        M = np.array([q[p] for q in r])  # people, runs, measures
        for name, rows in (("all", slice(None)), ("ds_inner", slice(0, 5)), ("araya", slice(5, 11))):
            m = M[rows].mean(0)
            for j, what in enumerate(("equal guesses above expected", "EEG accuracy where control is right minus wrong")):
                n = m[1:, j]
                out[f"{p} {name} {what}"] = dict(real=m[0, j], null=n.mean(), sd=n.std(), z=(m[0, j] - n.mean()) / n.std(), p=(1 + (n >= m[0, j]).sum()) / (1 + RUNS))
    (Path(__file__).parent / "shared_guesses.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, {a: round(float(b), 2) for a, b in v.items()})
