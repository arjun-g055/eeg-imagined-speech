"""Does the ds005262 marker show the start of the written word? Marker sequence and evoked response, against the same test at other times.
Research prototype. Not a medical device."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).resolve().parents[2])]
import mne
import numpy as np
import pandas as pd
from leaks import RAW, raw_labels
from src.phase4.data import causal

follow, evoked = [], {k: [] for k in ("word", "Wait", "Rest")}
for s in range(12):
    t, every = raw_labels("areeg", s)
    every = every[every.word != ""].reset_index(drop=True)
    every["next"] = every.word.shift(-1).where(every.session == every.session.shift(-1))
    every["wait"] = (every["sample"].shift(-1) - every["sample"]) / 250
    w = every[every.word.isin(t.word)]
    follow.append(w.assign(subject=s))
    by = {k: [] for k in evoked}
    for ses in t.session.unique():
        raw = mne.io.read_raw_brainvision(next((RAW / f"ds005262/sub-{s}/ses-{ses}/eeg").glob("*.vhdr")), preload=True, verbose="error")
        d = causal(raw.get_data(), 250, 50)[5:8].mean(0)  # PO7, Oz, PO8
        e = every[every.session == ses]
        for k in by:
            for o in e[e.word.isin(t.word) if k == "word" else e.word == k]["sample"]:
                x = d[o - 1 - 125 : o - 1 + 250]
                if len(x) == 375 and np.ptp(x) < 150:
                    by[k].append(x - x[:125].mean())
    for k in by:
        if len(by[k]) > 30:
            evoked[k].append(np.mean(by[k], 0) / (np.std(by[k], 0).mean() / np.sqrt(len(by[k]))))
f = pd.concat(follow)
print(f.groupby("next").wait.describe().round(2).to_string())
for k, v in evoked.items():
    v = np.mean(v, 0)
    print(k, "people", len(evoked[k]), "z of the posterior evoked response, 50 ms steps from -0.5 s:", np.round(v[: 375 // 12 * 12].reshape(-1, 12).mean(1), 1).tolist())
t, _ = raw_labels("areeg", 10)
t["gap"] = t.groupby("session")["sample"].diff() / 250
print("person 10, trials less than 5 s after another word:", t[t.gap < 5].to_string())
