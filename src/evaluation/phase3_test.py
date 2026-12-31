"""The one test of the frozen method on untouched data (documentation/phase3/plan.md). Research prototype. Not a medical device.

    uv run python -m src.evaluation.phase3_test check     # same code path on agu_game (old data): must repeat phase 2
    uv run python -m src.evaluation.phase3_test run       # the test; stops if a result exists
"""

import hashlib
import json
import subprocess
import sys
from importlib.metadata import version
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import resample_poly

from src.decoding.core import band_covariances, log_power, outer_folds
from src.decoding.personalize import ALL, BROAD, SEED, decide, fit_grid, pairs_of, score, take
from src.evaluation.metrics import bootstrap_ci, holm, signed_rank_p
from src.evidence.controls import one_draw
from src.evidence.run import make_sequences

ROOT = Path(__file__).resolve().parents[2]
RAW, OUT = ROOT / "data/raw/nm000258/sourcedata", ROOT / "results/phase3"
CHANNELS = ["F3", "F4", "C3", "C4", "P3", "P4"]
WORDS = {6: "arriba", 7: "abajo", 8: "adelante", 9: "atras", 10: "derecha", 11: "izquierda"}
SHUFFLES, PEOPLE = 100, range(1, 16)


def load(subject, clean=True):
    """Silent word trials, 0.5 to 4.0 s at 128 Hz. Columns after the signal: 1 = imagined, word code, 1 = no artifact."""
    M = loadmat(RAW / f"S{subject:02d}/sub-{subject:02d}_eeg.mat")["EEG"]
    kind, code, artifact = M[:, -3:].astype(int).T
    rows = np.flatnonzero((kind == 1) & np.isin(code, list(WORDS)) & ((artifact == 1) | (not clean)))
    X = resample_poly(M[rows, :-3].reshape(len(rows), 6, 4096), 1, 8, axis=-1)[..., 64:]
    meta = pd.DataFrame({"trial_id": rows, "cue_group": rows, "order": rows, "label": code[rows],
                         "word": [WORDS[c] for c in code[rows]]})  # fmt: skip
    return X, meta, {"ch_names": CHANNELS, "fixed8": None, "sfreq": 128}


def standard(L, meta, folds):
    """Band power 4-40 Hz, all electrodes, LDA, no selection: mean of all word pairs, then of the folds."""
    label = meta.label.to_numpy()
    out = []
    for train, test in folds:
        for pair in pairs_of(label):
            _, X, y = take(L, label, train, pair)
            _, V, v = take(L, label, test, pair)
            out.append(score(decide(fit_grid(X, y, None), V)[ALL, BROAD], v))
    return np.mean(out)


def person(job):
    subject, shuffles, clean = job
    X, meta, info = load(subject, clean)
    C, row, seqs, _ = make_sequences("coretto", X, meta)
    L, folds = log_power(band_covariances(X, 128)).astype(float), outer_folds(meta, "coretto")
    args = (L, C, row, seqs, meta, info, "coretto", folds)
    real, configs = one_draw(*args, None)
    out = {"subject": subject, "trials": len(meta), "approach": real.adaptive, "standard": standard(L, meta, folds),
           "first_second": real.single, "fixed_same_time": real.fixed_matched}  # fmt: skip
    choices = [{"subject": subject, "fold": f + 1, "words": [WORDS[w] for w in c["words"]], "band": c["band"],
                "channels": c["channels"]} for f, c in enumerate(configs)]  # fmt: skip
    return out, choices, [one_draw(*args, [SEED, subject, i])[0].adaptive for i in range(shuffles)]


def check():
    from src.evidence.controls import subject_draws

    with Pool(4) as pool:
        r = [x[0] for x in pool.map(subject_draws, [("agu_game", s, "real", None) for s in PEOPLE])]
    print("agu_game, approach, phase 2 value 51.4:", round(100 * np.mean([x["adaptive"] for x in r]), 1))


def run():
    result = OUT / "coretto_test.json"
    if result.exists():
        raise SystemExit(f"{result} exists: the plan permits one run")
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    if git("status", "--porcelain", "src", "documentation/phase3"):
        raise SystemExit("commit the code and the plan first")
    with Pool(8) as pool:
        main = pool.map(person, [(s, SHUFFLES, True) for s in PEOPLE], chunksize=1)
        every = pool.map(person, [(s, 0, False) for s in PEOPLE], chunksize=1)
    t = pd.DataFrame([m[0] for m in main])
    p = [signed_rank_p(t.approach - 0.5, "greater"), signed_rank_p(t.approach - t.standard, "greater")]
    null = np.array([m[2] for m in main]).mean(0)
    summary = lambda x: {"mean": float(np.mean(x)), "ci95": [float(v) for v in bootstrap_ci(np.asarray(x))]}
    t.to_csv(OUT / "coretto_people.csv", index=False, float_format="%.5f")
    (OUT / "coretto_choices.json").write_text(json.dumps([c for m in main for c in m[1]], indent=1))
    result.write_text(json.dumps({
        "git_commit": git("rev-parse", "HEAD"), "plan_sha256": hashlib.sha256((ROOT / "documentation/phase3/plan.md").read_bytes()).hexdigest(),
        "tests": {n: {"p": float(a), "p_holm": float(b)} for n, a, b in zip(("H1", "H2"), p, holm(p))},
        "scores": {c: summary(t[c]) for c in ("approach", "standard", "first_second", "fixed_same_time")},
        "gain": summary(t.approach - t.standard), "people_above_chance": int((t.approach > 0.5).sum()),
        "people_above_standard": int((t.approach > t.standard).sum()),
        "shuffled": {"runs": SHUFFLES, "mean": float(null.mean()), "as_good": int((null >= t.approach.mean()).sum()), "values": null.tolist()},
        "all_trials": {c: summary([m[0][c] for m in every]) for c in ("approach", "standard")},
        "device": "cpu", "seed": SEED, "packages": {k: version(k) for k in ("numpy", "scipy", "scikit-learn", "pandas")}}, indent=1))  # fmt: skip
    print(result.read_text()[:1800])


if __name__ == "__main__":
    {"check": check, "run": run}[sys.argv[1]]()
