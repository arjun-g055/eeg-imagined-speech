"""Integrity and word-order checks of the four conditions. Writes results/phase2/{data_integrity,word_order}.csv.

    uv run python -m src.preprocessing.unified_checks
"""

import json
from concurrent.futures import ProcessPoolExecutor

import mne
import numpy as np
import pandas as pd
from scipy import signal

from src.preprocessing import cue_groups as links
from src.preprocessing.unified import RAW, SUBJECTS, load, read_agu

OUT = links.ROOT / "results/phase2"
SHUFFLES = 2000


def mains(P, f):
    """60 Hz peak over the level at 50 to 56 Hz, median of channels."""
    return np.median(P[:, (f > 59) & (f < 61)].max(1) / np.median(P[:, (f > 50) & (f < 56)], 1))


def integrity(job):
    condition, subject = job
    X, meta, info = load(condition, subject)
    names = np.array(info["ch_names"])
    sd = np.median(X.std(-1), 0)
    row = dict(
        condition=condition, subject=subject, trials=len(X), channels=len(names),
        trials_per_word="/".join(map(str, np.bincount(meta.label))), median_sd_uv=np.median(X.std(-1)),
        q99_range_uv=np.quantile(np.ptp(X, -1), 0.99), flat=" ".join(names[sd < 0.1 * np.median(sd)]),
        noisy=" ".join(names[sd > 5 * np.median(sd)]),
        trials_median_range_over_150uv=int((np.median(np.ptp(X, -1), 1) > 150).sum()),
        duplicate_epochs=len(X) - len(np.unique(X[:, :, ::7].reshape(len(X), -1), axis=0)),
    )  # fmt: skip
    if condition == "bcic":
        raw = links.read_epochs(subject)[0]
        P = (np.abs(np.fft.rfft(signal.detrend(raw) * np.hanning(links.T))) ** 2).mean(0)
        row |= dict(mains_ratio=mains(P, np.fft.rfftfreq(links.T, 1 / 256)), raw_dc_uv=np.median(abs(raw.mean(-1))),
                    saturated_epoch_channels=int(((np.diff(raw, axis=-1) == 0).mean(-1) > 0.3).sum()))  # fmt: skip
    elif condition != "ds_inner":
        raw, _, sfreq, _ = read_agu(condition, subject)
        f, P = signal.welch(raw, sfreq, nperseg=1000)
        row |= dict(mains_ratio=mains(P, f), raw_dc_uv=np.median(abs(raw.mean(1))),
                    saturated_epoch_channels=int(((np.diff(raw, axis=-1) == 0).mean(-1) > 0.3).sum()))  # fmt: skip
    return row


def order_row(labels, rng):
    """Repeat rate and drift of word positions in one sequence of cues, against shuffles of the same labels."""
    place = np.arange(len(labels))

    def measure(x):
        return np.mean(x[1:] == x[:-1]), np.var([place[x == k].mean() for k in np.unique(x)])

    real, null = measure(labels), np.array([measure(rng.permutation(labels)) for _ in range(SHUFFLES)])
    edges = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1], True])
    return dict(cues=len(labels), repeat_rate=real[0], shuffled_repeat_rate=null[:, 0].mean(),
                p_fewer_repeats=(1 + (null[:, 0] <= real[0]).sum()) / (SHUFFLES + 1),
                p_more_repeats=(1 + (null[:, 0] >= real[0]).sum()) / (SHUFFLES + 1), longest_run=np.diff(edges).max(),
                p_words_at_different_places=(1 + (null[:, 1] >= real[1]).sum()) / (SHUFFLES + 1))  # fmt: skip


def word_order():
    rng, rows, sequences = np.random.default_rng(0), [], {}
    for c in ("ds_inner", "agu_trad", "agu_game"):  # bcic has no recorded order
        for s in SUBJECTS[c]:
            for session, g in load(c, s)[1].groupby("session"):
                labels = g.drop_duplicates("cue_group").label.to_numpy()
                sequences.setdefault(c, set()).add(tuple(labels))
                rows.append(dict(condition=c, subject=s, session=session, **order_row(labels, rng)))
    d = pd.DataFrame(rows)
    d["distinct_sequences_in_condition"] = d.condition.map({c: len(q) for c, q in sequences.items()})
    return d


def edf_labels_agree():
    """Participants whose nm000174 events equal the annotations of the authors' EDF file (time and label)."""
    files = json.loads((RAW / "nm000174/sourcedata/sourcedata_provenance.json").read_text())["files"]
    good = 0
    for f in files:
        if f["file"].endswith("edf") and f.get("subject"):
            a = mne.io.read_raw_edf(RAW / "nm000174/sourcedata" / f["file"], verbose="error").annotations
            base = f"sub-{f['subject']}/ses-1/eeg/sub-{f['subject']}_ses-1_task-imagery_run-0_events.tsv"
            ev = pd.read_csv(RAW / "nm000174" / base, sep="\t", encoding="utf-8-sig")
            pairs = set(zip(a.description, ev.trial_type)) if len(a) == len(ev) else set()
            good += len(pairs) == 5 and np.allclose(a.onset, ev.onset, atol=0.01)
    return good


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        table = pd.DataFrame(pool.map(integrity, [(c, s) for c in SUBJECTS for s in SUBJECTS[c]]))
    table.round(2).to_csv(OUT / "data_integrity.csv", index=False)
    order = word_order()
    order.round(4).to_csv(OUT / "word_order.csv", index=False)
    print(table.groupby("condition")[["median_sd_uv", "mains_ratio", "duplicate_epochs", "saturated_epoch_channels"]]
          .agg(["min", "median", "max", "sum"]).round(1).T.to_string())  # fmt: skip
    print(order.drop(columns=["subject", "session"]).groupby("condition").median().T.round(4).to_string())
    labels = load("agu_game", 1)[1].label.to_numpy()
    print("agu_game transitions, previous word in rows:\n", pd.crosstab(labels[:-1], labels[1:]))
    print("agu_trad: EDF annotations agree for", edf_labels_agree(), "participants")
