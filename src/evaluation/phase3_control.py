"""The frozen method on imagined movement, day 1 to day 2 (documentation/phase3/plan.md, amendment 1). This is not speech.

    uv run python -m src.evaluation.phase3_control       # Research prototype. Not a medical device.
"""

import hashlib
import json
import subprocess
from importlib.metadata import version
from multiprocessing import Pool

import mne
import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from src.decoding.core import band_covariances, log_power
from src.decoding.personalize import ALL, BROAD, SEED, decide, fit_grid, score, take
from src.evaluation.metrics import bootstrap_ci, holm, signed_rank_p
from src.evaluation.phase3_test import OUT, ROOT, SHUFFLES, standard
from src.evidence.controls import one_draw
from src.evidence.run import make_sequences

RAW, PEOPLE = ROOT / "data/raw/nm000139", range(1, 10)
CUE = 2.0  # s: the event is the start of the trial (beep). The arrow comes 2 s later (README, and the mean response at POz).
MOVEMENTS = ["left_hand", "right_hand", "feet", "tongue"]


def load(subject):
    X, rows = [], []
    for day, session in enumerate(("0train", "1test"), 1):
        files = sorted((RAW / f"sub-{subject}/ses-{session}/eeg").glob("*_eeg.bdf"))
        if len(files) != 6:
            raise ValueError(f"person {subject}, {session}: {len(files)} runs, expected 6")
        for run, path in enumerate(files):
            raw = mne.io.read_raw_bdf(path, verbose="error")
            kind = pd.read_csv(str(path).replace("_eeg.bdf", "_channels.tsv"), sep="\t").set_index("name").type
            names = [c for c in raw.ch_names if kind.get(c) == "EEG"]
            signal, sfreq = raw.get_data(picks=names) * 1e6, raw.info["sfreq"]
            if len(names) != 22 or sfreq != 250:
                raise ValueError(f"{path.name}: {len(names)} EEG channels at {sfreq} Hz")
            events = pd.read_csv(str(path).replace("_eeg.bdf", "_events.tsv"), sep="\t")
            for e in events[events.trial_type.isin(MOVEMENTS)].itertuples():
                a = round((e.onset + CUE + 0.5) * 250)
                X.append(signal[:, a : a + 875])
                rows.append((day, run, MOVEMENTS.index(e.trial_type), e.trial_type))
    meta = pd.DataFrame(rows, columns=["session", "block", "label", "word"])
    meta["trial_id"] = meta["cue_group"] = meta["order"] = np.arange(len(meta))
    return resample_poly(np.array(X), 64, 125, axis=-1), meta, {"ch_names": names, "fixed8": None, "sfreq": 128}


def person(subject, shuffles=SHUFFLES):
    X, meta, info = load(subject)
    if (np.bincount(meta.label) != 144).any():
        raise ValueError(f"person {subject}: trials per movement {np.bincount(meta.label)}")
    C, row, seqs, _ = make_sequences("coretto", X, meta)  # observations are sliding windows in one trial, as in coretto
    L = log_power(band_covariances(X, 128)).astype(float)
    day = meta.session.to_numpy()
    folds = [(np.flatnonzero(day == 1), np.flatnonzero(day == 2))]
    args = (L, C, row, seqs, meta, info, "coretto", folds)
    real, (c,) = one_draw(*args, None)
    label, pair = meta.label.to_numpy(), c["words"]
    _, A, y = take(L, label, folds[0][0], pair)
    _, V, v = take(L, label, folds[0][1], pair)
    out = {"subject": subject, "approach": real.adaptive, "standard": standard(L, meta, folds),
           "adaptive_matched": real.adaptive_matched, "fixed_matched": real.fixed_matched,
           "standard_same_pair": score(decide(fit_grid(A, y, None), V)[ALL, BROAD], v),
           "pair": "|".join(MOVEMENTS[w] for w in pair), "band": c["band"], "electrodes": " ".join(c["channels"])}  # fmt: skip
    return out, [one_draw(*args, [SEED, subject, i])[0].adaptive for i in range(shuffles)]


def main():
    result = OUT / "movement_test.json"
    if result.exists():
        raise SystemExit(f"{result} exists: the plan permits one run")
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    if git("status", "--porcelain", "src", "documentation/phase3"):
        raise SystemExit("commit the code and the plan first")
    with Pool(8) as pool:
        parts = pool.map(person, PEOPLE, chunksize=1)
    t = pd.DataFrame([p[0] for p in parts])
    null = np.array([p[1] for p in parts]).mean(0)
    p = [signed_rank_p(t.approach - t.standard, "greater"), signed_rank_p(t.adaptive_matched - t.fixed_matched, "greater")]
    summary = lambda x: {"mean": float(np.mean(x)), "ci95": [float(v) for v in bootstrap_ci(np.asarray(x))]}
    t.to_csv(OUT / "movement_people.csv", index=False, float_format="%.5f")
    result.write_text(json.dumps({
        "what": "imagined movement, trained on day 1 and tested on day 2. Not speech.",
        "git_commit": git("rev-parse", "HEAD"), "plan_sha256": hashlib.sha256((ROOT / "documentation/phase3/plan.md").read_bytes()).hexdigest(),
        "tests": {n: {"p": float(a), "p_holm": float(b)} for n, a, b in zip(("M1", "M2"), p, holm(p))},
        "scores": {c: summary(t[c]) for c in ("approach", "standard", "standard_same_pair", "fixed_matched")},
        "differences": {"M1": summary(t.approach - t.standard), "M2": summary(t.adaptive_matched - t.fixed_matched),
                        "approach - standard_same_pair": summary(t.approach - t.standard_same_pair)},
        "people_better": {"M1": int((t.approach > t.standard).sum()), "M2": int((t.adaptive_matched > t.fixed_matched).sum())},
        "shuffled": {"runs": SHUFFLES, "mean": float(null.mean()), "as_good": int((null >= t.approach.mean()).sum())},
        "device": "cpu", "seed": SEED, "packages": {k: version(k) for k in ("numpy", "scipy", "scikit-learn", "pandas", "mne")}}, indent=1))  # fmt: skip
    print(result.read_text())


if __name__ == "__main__":
    main()
