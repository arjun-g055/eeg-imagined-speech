"""Trials of one session, derived from the BDF trigger channel and compared with the authors' corrected events."""

import _codecs
import pickle

import mne
import numpy as np
import numpy._core.multiarray as multiarray
import numpy._core.numeric as numeric
import pandas as pd

from src.preprocessing.download import RAW

SFREQ_RAW = 1024
CONDITIONS = ("pronounced", "inner", "visualized")
CONCENTRATION, ACTION, RELAX, REST, RUN_START = 42, 44, 45, 46, 15
CUES = (31, 32, 33, 34)
CONDITION_CODES = (21, 22, 23)

# Everything a pickled NumPy array or scalar needs, under the module names used when these files were written.
ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"): multiarray._reconstruct,
    ("numpy.core.multiarray", "scalar"): multiarray.scalar,
    ("numpy.core.numeric", "_frombuffer"): numeric._frombuffer,
    ("numpy", "ndarray"): np.ndarray,
    ("numpy", "dtype"): np.dtype,
    ("_codecs", "encode"): _codecs.encode,
}


class NumpyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"refused: {module}.{name}")
        return ALLOWED[module, name]


def restricted_load(path):
    with open(path, "rb") as f:
        return NumpyUnpickler(f).load()


def bdf_path(subject, session):
    name = f"sub-{subject:02d}/ses-{session:02d}/eeg/sub-{subject:02d}_ses-{session:02d}_task-innerspeech_eeg.bdf"
    return RAW / name


def authors_events(subject, session):
    """(events, report): events rows are cue sample, label 0-3, condition 0-2, session."""
    stem = f"derivatives/sub-{subject:02d}/ses-{session:02d}/sub-{subject:02d}_ses-{session:02d}"
    return restricted_load(RAW / f"{stem}_events.dat"), restricted_load(RAW / f"{stem}_report.pkl")


def trials_from_triggers(events):
    """One row per cue trigger, from `mne.find_events` output. Missing triggers are NaN."""
    rows, run, trial, condition = [], 0, 0, None
    sample, code = events[:, 0], events[:, 2]
    for i, c in enumerate(code):
        if c == RUN_START:
            run, trial, condition = run + 1, 0, None
        elif c in CONDITION_CODES:
            condition = CONDITION_CODES.index(c)
        elif c in CUES:
            trial += 1
            row = dict(cue=sample[i], label=CUES.index(c), run=run, trial_in_run=trial, condition=condition)
            # the trial's own markers lie less than 1 s before and 5 s after the cue
            for name, wanted, step in (
                ("onset", CONCENTRATION, -1),
                ("action", ACTION, 1),
                ("relax", RELAX, 1),
                ("rest", REST, 1),
            ):
                near = (
                    (code == wanted)
                    & (0 < step * (sample - sample[i]))
                    & (step * (sample - sample[i]) < (1 if step < 0 else 5) * SFREQ_RAW)
                )
                row[name] = sample[near][0] if near.any() else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def session_trials(subject, session, raw=None):
    """Trials with the authors' corrected labels. `difference` says where the BDF triggers disagree with them.

    `onset` is the sample of trigger 42. If that trigger is missing it is the cue minus the session's median delay.
    """
    raw = raw or mne.io.read_raw_bdf(bdf_path(subject, session), verbose="error")
    events = mne.find_events(raw, "Status", shortest_event=1, initial_event=True, verbose="error")
    found = trials_from_triggers(events)
    fixed, report = authors_events(subject, session)
    trials = pd.DataFrame(fixed[:, :3], columns=["cue", "label", "condition"])

    nearest = np.abs(fixed[:, :1] - found["cue"].to_numpy()[None]).argmin(1)
    match = found.iloc[nearest].reset_index(drop=True)
    unused = set(found.index) - set(nearest)
    assert not unused, f"cue triggers that the corrected events do not contain: {found.loc[sorted(unused)]}"
    trials["difference"] = ""
    for i in range(len(trials)):
        shift = trials["cue"][i] - match["cue"][i]
        if abs(shift) > SFREQ_RAW // 2:  # the nearest cue belongs to another trial
            match.loc[i, ["run", "onset", "action", "relax", "rest"]] = np.nan
            trials.loc[i, "difference"] = "cue trigger missing"
            continue
        notes = [f"cue sample differs by {shift}"] if shift else []
        notes += [
            f"{c}: trigger {match[c][i]}, corrected {trials[c][i]}"
            for c in ("label", "condition")
            if trials[c][i] != match[c][i]
        ]
        notes += [f"{c} trigger missing" for c in ("onset", "action", "relax", "rest") if pd.isna(match[c][i])]
        trials.loc[i, "difference"] = "; ".join(notes)

    trials = trials.join(match[["run", "onset", "action", "relax", "rest"]])
    trials["run"] = trials["run"].ffill().bfill().astype(int)
    trials["trial_in_run"] = trials.groupby("run").cumcount() + 1
    trials["onset_repaired"] = trials["onset"].isna()
    delay = (trials["cue"] - trials["onset"]).median()
    trials["onset"] = trials["onset"].fillna(trials["cue"] - round(delay)).astype(int)
    trials["emg_flag_authors"] = trials.index.isin(np.asarray(report["EMG_trials"], dtype=int))
    trials["condition"] = [CONDITIONS[c] for c in trials["condition"]]
    trials.insert(0, "trial_id", [f"sub-{subject:02d}_ses-{session:02d}_t{i:03d}" for i in trials.index])
    trials.insert(1, "subject", subject)
    trials.insert(2, "session", session)
    return trials
