"""Rebuild every derived file from the raw recordings.

    uv run python -m src.preprocessing.build                  # download what is missing, then all 30 sessions
    uv run python -m src.preprocessing.build --subjects 1 2   # only these, nothing is downloaded

Writes data/derived/<config>/sub-XX_ses-YY.npz and trials.csv (documentation/interfaces.md), and data/derived/events.csv:
the same trials with every trigger sample and, in `difference`, where the triggers disagree with the corrected labels.
"""

import argparse
import time

import mne
import numpy as np
import pandas as pd

from src.preprocessing import download
from src.preprocessing.events import SFREQ_RAW, bdf_path, session_trials
from src.preprocessing.loader import DERIVED, EEG_CHANNELS, EXG_CHANNELS, CausalFilter

SFREQ = {"model": 128, "causal": 128, "broad": 256}
FIR = {"model": dict(band=(0.5, 40), notch=50), "broad": dict(band=(0.5, 100), notch=[50, 100])}
START, STOP = -1.0, 4.5
COLUMNS = ["trial_id", "subject", "session", "run", "trial_in_run", "condition", "label", "word", "onset_s",
           "emg_flag_authors", "bad_flag"]  # fmt: skip
WORD = {0: "arriba", 1: "abajo", 2: "derecha", 3: "izquierda"}
BAD_UV, BAD_CHANNELS = 200, 13  # flag a trial if at least 13 of 128 channels (10 %) exceed 200 uV peak to peak


def continuous(raw, config, channels):
    """Filtered microvolts (channels, n), the epoching step in samples, and the raw samples per sample."""
    x = raw.get_data(channels, units="uV")
    if config == "causal":
        chain = CausalFilter(SFREQ_RAW, len(channels))
        return chain.process(x), 1, chain.step
    x = mne.filter.notch_filter(x, SFREQ_RAW, FIR[config]["notch"], copy=False, verbose="error")
    x = mne.filter.filter_data(x, SFREQ_RAW, *FIR[config]["band"], copy=False, verbose="error")
    return x, SFREQ_RAW // SFREQ[config], 1


def epoch(data, step, grid, onsets, sfreq):
    """(trials, channels, times). On the causal grid of 8 raw samples the onset is rounded to the nearest one."""
    offsets = np.arange(round(START * sfreq), round(STOP * sfreq)) * step
    index = np.round(onsets / grid).astype(int)[:, None] + offsets
    assert index.min() >= 0 and index.max() < data.shape[1], "an epoch runs past the recording"
    return data[:, index].transpose(1, 0, 2).astype(np.float32), offsets / step / sfreq


def build_session(subject, session):
    raw = mne.io.read_raw_bdf(bdf_path(subject, session), verbose="error")
    trials = session_trials(subject, session, raw)
    raw.pick(EEG_CHANNELS + [f"EXG{i}" for i in range(1, 9)]).load_data(verbose="error")
    raw.set_eeg_reference(["EXG1", "EXG2"], verbose="error")
    channels = EEG_CHANNELS + EXG_CHANNELS

    trials["word"] = trials["label"].map(WORD)
    trials["onset_s"] = trials["onset"] / SFREQ_RAW
    for config, sfreq in SFREQ.items():
        parts = []
        for i in range(0, len(channels), 34):  # filters act on each channel alone, so blocks only save memory
            data, step, grid = continuous(raw, config, channels[i : i + 34])
            part, times = epoch(data, step, grid, trials["onset"].to_numpy(), sfreq)
            parts.append(part)
        x = np.concatenate(parts, axis=1)
        assert np.isfinite(x).all()
        if config == "model":
            eeg = x[:, :128, times >= 0]
            trials["bad_flag"] = (np.ptp(eeg, axis=2) > BAD_UV).sum(1) >= BAD_CHANNELS
        out = DERIVED / config
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / f"sub-{subject:02d}_ses-{session:02d}.npz", eeg=x[:, :128], exg=x[:, 128:], times=times,
                 ch_names=np.array(EEG_CHANNELS), exg_names=np.array(EXG_CHANNELS), sfreq=float(sfreq),
                 trial_id=trials["trial_id"].to_numpy(dtype=str))  # fmt: skip
    (DERIVED / "events").mkdir(exist_ok=True)
    trials.to_csv(DERIVED / f"events/sub-{subject:02d}_ses-{session:02d}.csv", index=False)
    return trials


def assemble():
    """Write the combined tables from the sessions built so far."""
    tables = [pd.read_csv(f, keep_default_na=False, na_values={"action": "", "relax": "", "rest": ""})
              for f in sorted((DERIVED / "events").glob("*.csv"))]  # fmt: skip
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(DERIVED / "events.csv", index=False)
    for config in SFREQ:
        temporary = DERIVED / config / "trials.csv.part"  # renamed, so a reader never sees half a table
        table[COLUMNS].to_csv(temporary, index=False)
        temporary.replace(DERIVED / config / "trials.csv")
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subjects", type=int, nargs="+", help="1 to 10; default all, after downloading")
    subjects = parser.parse_args().subjects
    names = [line.split("  ", 1)[1] for line in download.COMMITTED_SUMS.read_text().splitlines()]
    if subjects is None and not all((download.RAW / name).exists() for name in names):
        download.main()
    for subject in subjects or range(1, 11):
        for session in (1, 2, 3):
            began = time.time()
            trials = build_session(subject, session)
            assemble()
            print(
                f"sub-{subject:02d} ses-{session:02d}: {len(trials)} trials, {trials['bad_flag'].sum()} bad_flag, "
                f"{(trials['difference'] != '').sum()} label differences, {time.time() - began:.0f} s",
                flush=True,
            )


if __name__ == "__main__":
    main()
