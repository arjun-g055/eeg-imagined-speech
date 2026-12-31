"""One loader for the four phase 2 conditions. See documentation/phase2/interfaces.md and documentation/phase2/datasets.md.

    X, meta, info = load("bcic", 3)
    uv run python -m src.preprocessing.unified      # build all caches

Filters: ds_inner uses the phase 1 files (zero-phase; the control window uses the causal files). bcic filters each
released epoch alone, zero-phase. agu_* filters the full recording forward only, so nothing after a window (for
example the spoken word at 1.4 s in the game) can enter it.
"""

from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy import signal

from src.preprocessing import cue_groups as links
from src.preprocessing.loader import DERIVED, MONTAGES, SITES, SITES_8, load_trials

RAW = Path(__file__).resolve().parents[2] / "data/raw"
CACHE = DERIVED / "unified"
SUBJECTS = {"ds_inner": range(1, 11), "bcic": range(1, 16), "agu_trad": range(1, 16), "agu_game": range(1, 16)}
WORDS = {
    "ds_inner": ("arriba", "abajo", "derecha", "izquierda"),
    "bcic": ("Hello", "Help me", "Stop", "Thank you", "Yes"),
    "agu_trad": ("avanzar", "retroceder", "derecha", "izquierda"),
    "agu_game": ("avanzar", "retroceder", "derecha", "izquierda"),
}
COLUMNS = ["trial_id", "dataset", "subject", "session", "paradigm", "block", "cue_group", "rep", "order", "label",
           "word", "official_split"]  # fmt: skip
SFREQ = 128
# Seconds from the event of each trial that are kept in the cache.
SPAN = {"agu_trad": (-9.9, 2.8), "agu_game": (-2.4, 2.8)}
MAIN = {"ds_inner": "action", "bcic": (0, np.inf), "agu_trad": (0, 1.4), "agu_game": (0, 1.4)}
WORD_ON = -5.6  # agu_trad: the word appears 4 repetitions of 1.4 s before the first recorded repetition

FRONTAL = ["Fp1", "Fpz", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8", "F7", "F8"]
TEMPORAL = ["FT9", "FT7", "FT8", "FT10", "T7", "T8", "TP9", "TP7", "TP8", "TP10", "P7", "P8"]
# The 22-electrode cap has no FC5, CP5, FC6 or CP6: use F3, P3, F4 and P4 (tests/test_unified.py checks they exist).
FIXED8 = {"bcic": SITES_8, "agu": ["F7", "F3", "T7", "P3", "Fz", "Cz", "F4", "P4"]}


def _positions(names, montage):
    where = mne.channels.make_standard_montage(montage).get_positions()["ch_pos"]
    return np.array([where.get(n, [np.nan] * 3) for n in names])


def _ds_inner(subject, window):
    config, picks = "model", "eeg"
    if window == "control":
        config, window = "causal", "precue"
    elif window in ("eog", "emg"):
        picks, window = window, "action"
    X, t, info = load_trials(config, "inner", [subject], MAIN["ds_inner"] if window == "main" else window, picks)
    meta = pd.DataFrame(
        dict(trial_id=t.trial_id, dataset="ds003626", subject=subject, session=t.session, paradigm="inner",
             block=t.run, cue_group=t.trial_id, rep=0, order=np.arange(len(t)), label=t.label, word=t.word,
             official_split="")
    )  # fmt: skip
    names = info["ch_names"]
    sites = {} if picks != "eeg" else SITES
    info = dict(sfreq=info["sfreq"], ch_names=names, times=info["times"], positions=_positions(names, "biosemi128"),
                fixed8=list(MONTAGES[8]) if sites else [], frontal=[sites[s] for s in FRONTAL if s in sites],
                temporal=[sites[s] for s in TEMPORAL if s in sites])  # fmt: skip
    return X, meta, info


def _filter_bcic(X):
    """0.5-40 Hz, zero-phase, each epoch alone: remove its line, extend it by odd reflection, filter, 256 -> 128 Hz."""
    sos = np.concatenate(
        [
            signal.butter(2, 0.5, "highpass", fs=256, output="sos"),
            signal.butter(8, 40, "lowpass", fs=256, output="sos"),
        ]
    )
    return signal.sosfiltfilt(sos, signal.detrend(X), padtype="odd", padlen=X.shape[-1] - 1)[..., ::2]


def _build_bcic(subject):
    X, t, names = links.read_epochs(subject)
    X = np.concatenate([_filter_bcic(x) for x in np.array_split(X, 8)])
    g = links.cue_groups(subject)
    assert (g.epoch == np.arange(len(t))).all() and (g.word == t.word).all()
    meta = pd.DataFrame(
        dict(trial_id=[f"bcic-{subject:02d}-{i:03d}" for i in range(len(t))], dataset="nm000113", subject=subject,
             session=1, paradigm="imagined", block=t.run, cue_group=g.cue_group, rep=g.rep, order=np.arange(len(t)),
             label=t.word.map(WORDS["bcic"].index), word=t.word, official_split=t.official_split)
    )  # fmt: skip
    return X, meta, np.arange(X.shape[-1]) / SFREQ, names


def read_agu(condition, subject):
    """Continuous microvolts referenced to the mean of M1 and M2 (dropped), names, sfreq, and the events used."""
    ses = 1 if condition == "agu_trad" else 2
    base = RAW / f"nm000174/sub-{subject}/ses-{ses}/eeg/sub-{subject}_ses-{ses}_task-imagery_run-0"
    raw = mne.io.read_raw_brainvision(f"{base}_eeg.vhdr", preload=True, verbose="error")
    names = [n for n in raw.ch_names if n not in ("M1", "M2")]
    d = raw.get_data(names) * 1e6 - raw.get_data(["M1", "M2"]).mean(0) * 1e6
    ev = pd.read_csv(f"{base}_events.tsv", sep="\t", encoding="utf-8-sig")
    ev = ev[ev.trial_type.isin(WORDS[condition])].reset_index(drop=True)
    # Participant 1 has 121 game events. The last one comes 14 s after event 120 and has no spoken part in the XDF file,
    # and the other 14 participants received only the first 120.
    return d, names, raw.info["sfreq"], ev.iloc[:120]


def filter_agu(d, sfreq):
    """0.5-40 Hz plus a 60 Hz notch, forward only: no output sample depends on a later input sample."""
    sos = np.concatenate(
        [
            signal.butter(2, 0.5, "highpass", fs=sfreq, output="sos"),
            signal.tf2sos(*signal.iirnotch(60, 30, fs=sfreq)),
            signal.butter(8, 40, "lowpass", fs=sfreq, output="sos"),
        ]
    )
    zi = signal.sosfilt_zi(sos)[:, None, :] * d[None, :, :1]
    return signal.sosfilt(sos, d, axis=1, zi=zi)[0]


def _build_agu(condition, subject):
    d, names, sfreq, ev = read_agu(condition, subject)
    n_rep = 3 if condition == "agu_trad" else 1
    words = ev.trial_type.to_numpy().reshape(-1, n_rep)
    assert len(ev) == 120 and (words == words[:, :1]).all()
    d = filter_agu(d, sfreq)
    low, high = SPAN[condition]
    times = np.arange(int(np.ceil(low * SFREQ)), int(high * SFREQ)) / SFREQ
    at = ev.onset.to_numpy()[:, None] + times
    # Linear interpolation reads only the two neighbours of each point, so a window never reaches past its end.
    # shortcut: this loses 3 % of amplitude at 40 Hz and 0.8 % at 20 Hz, use a resampler if gamma amplitude matters
    X = np.stack([np.interp(at, np.arange(d.shape[1]) / sfreq, c) for c in d], 1)
    cue = np.arange(120) // n_rep
    short = condition.removeprefix("agu_")
    meta = pd.DataFrame(
        dict(trial_id=[f"{short}-{subject:02d}-{i:03d}" for i in range(120)], dataset="nm000174", subject=subject,
             session=1 if n_rep == 3 else 2, paradigm="traditional" if n_rep == 3 else "game", block=1,
             cue_group=[f"{short}-{subject:02d}-c{c:03d}" for c in cue], rep=np.arange(120) % n_rep,
             order=np.arange(120), label=ev.trial_type.map(WORDS[condition].index), word=ev.trial_type,
             official_split="")
    )  # fmt: skip
    return X, meta, times, names


def _cached(condition, subject):
    base = CACHE / f"{condition}_{subject:02d}"
    if not base.with_suffix(".npz").exists():
        X, meta, times, names = _build_bcic(subject) if condition == "bcic" else _build_agu(condition, subject)
        CACHE.mkdir(parents=True, exist_ok=True)
        meta[COLUMNS].to_csv(base.with_suffix(".csv"), index=False)
        part = base.with_suffix(".part.npz")
        np.savez(part, X=X.astype(np.float32), times=times, ch_names=names)
        part.replace(base.with_suffix(".npz"))  # another process never sees half a file
    with np.load(base.with_suffix(".npz")) as z:
        meta = pd.read_csv(base.with_suffix(".csv"), keep_default_na=False)
        return z["X"], meta, z["times"], z["ch_names"].tolist()


def load(condition, subject, window="main", sfreq=SFREQ):
    """X float32 (n, ch, t) in microvolts, meta DataFrame, info dict, for one participant (interfaces.md)."""
    if condition not in SUBJECTS or subject not in SUBJECTS[condition]:
        raise ValueError(f"unknown condition or subject: {condition!r}, {subject!r}")
    if sfreq != SFREQ:
        raise ValueError(f"only {SFREQ} Hz is available")
    if condition == "ds_inner":
        return _ds_inner(subject, window)
    X, meta, times, names = _cached(condition, subject)
    keep_rep = None
    if window == "main":
        window = MAIN[condition]
    elif window == "control":
        if condition == "bcic":
            raise ValueError("bcic has no control window: the release starts at the imagined speech")
        # agu_trad: last 1.4 s of the rest before the word. The three repetitions of a cue share this one window.
        window = (WORD_ON - 1.4, WORD_ON) if condition == "agu_trad" else (-2.4, -1.4)
        keep_rep = condition == "agu_trad"
    elif isinstance(window, str):
        raise ValueError(f"{condition} has no window {window!r}")
    start, stop = window
    if start < times[0] - 1 / SFREQ or (np.isfinite(stop) and stop > times[-1] + 1 / SFREQ + 1e-9):
        raise ValueError(f"window {window} is outside the data: {times[0]:.3f} to {times[-1]:.3f} s")
    if keep_rep:  # move the window back by 1.4 s for each repetition, so that it is the rest before the cue
        first = meta.rep.to_numpy() * 1.4
        n = int(round((stop - start) * SFREQ))
        i0 = np.ceil((start - first - times[0]) * SFREQ - 1e-6).astype(int)
        X = np.stack([x[:, i : i + n] for x, i in zip(X, i0)])
        times = np.arange(n) / SFREQ + start
    else:
        keep = (times >= start - 1e-9) & (times < stop - 1e-9)
        X, times = X[..., keep], times[keep]
    info = dict(sfreq=float(SFREQ), ch_names=names, times=times, positions=_positions(names, "colin27_1005"),
                fixed8=list(FIXED8["bcic" if condition == "bcic" else "agu"]),
                frontal=[n for n in FRONTAL if n in names], temporal=[n for n in TEMPORAL if n in names])  # fmt: skip
    return X, meta, info


def _cache_one(job):
    return job, load(*job)[0].shape


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    jobs = [(c, s) for c in ("bcic", "agu_trad", "agu_game") for s in SUBJECTS[c]]
    with ProcessPoolExecutor(4) as pool:
        for job, shape in pool.map(_cache_one, jobs):
            print(*job, shape)
