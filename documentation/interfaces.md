# Shared interfaces and file ownership

The lead edits this file. Agents follow it and report conflicts instead of changing it. All commands run from the
repository root as `uv run python -m src.<package>.<module>`.

## Ownership (one writer per path)

| Path | Owner |
|---|---|
| `src/preprocessing/`, `src/evaluation/signal_figures.py`, `tests/test_data.py`, `documentation/dataset.md`, `figures/signal/`, `data/` | A, EEG data |
| `src/models/`, `src/training/`, rest of `src/evaluation/`, `tests/test_models.py`, `experiments/`, `results/`, `checkpoints/`, `figures/ml/`, `demo/`, `tests/test_demo.py`, `documentation/preliminary_results.md` | B, machine learning |
| `hardware/kicad/*sch*`, `hardware/kicad/gen_schematic.py`, `hardware/kicad/expected_netlist.csv`, `hardware/datasheets/`, `hardware/BOM.csv`, `hardware/calculations.py`, `documentation/hardware_design.md` | C, electrical |
| `hardware/kicad/*pcb*`, `hardware/kicad/gen_pcb.py`, `hardware/gerbers/`, `hardware/renders/`, `hardware/reports/` | D, PCB |
| `hardware/fritzing/`, `documentation/figures/`, `documentation/system_overview.md` | E, Fritzing and docs |
| `verification/`, `documentation/verification_report.md` | F, verification (never fixes what it reviews) |
| `README.md`, `CLAUDE.md`, `pyproject.toml`, `uv.lock`, `.gitignore`, `documentation/{methodology,interfaces,limitations}.md`, git commits | Lead |

Agents do not run `git commit`, `git checkout`, `git stash` or `uv add`. Ask the lead for a dependency.

## Data

Raw files: `data/raw/ds003626/` in their original layout, read-only after download, checksums in
`data/raw/ds003626/SHA256SUMS` with a committed copy at `src/preprocessing/ds003626_sha256.txt`.

The dataset's `events.dat` and `report.pkl` files are Python pickles from the internet. Load them only through a
restricted unpickler that allows NumPy array reconstruction and nothing else.

Derived files: `data/derived/<config>/sub-XX_ses-YY.npz` plus one `data/derived/<config>/trials.csv`.

| Config | Filter on the continuous recording | Rate | Use |
|---|---|---|---|
| `model` | zero-phase FIR 0.5-40 Hz, 50 Hz notch | 128 Hz | primary decoding |
| `causal` | causal IIR 0.5-40 Hz, 50 Hz notch, state carried between chunks | 128 Hz | pre-cue control and the replay demo |
| `broad` | zero-phase FIR 0.5-100 Hz, 50 and 100 Hz notch | 256 Hz | figures and muscle-artifact analysis |

All configs: BioSemi data re-referenced to the mean of EXG1 and EXG2; no ICA, no trial rejection, no scaling learned
from data. Flags are recorded instead of dropping trials.

npz keys (rows of `eeg`, `exg` and `trial_id` line up):

- `eeg`: float32 `(n_trials, 128, n_times)`, microvolts. `exg`: float32 `(n_trials, 6, n_times)`, EXG3-EXG8, microvolts.
- `times`: float64 `(n_times,)`, seconds from concentration onset (trigger 42), covering -1.0 (inclusive) to 4.5
  (exclusive). `ch_names`, `exg_names`, `sfreq`.
- `trial_id`: str, `sub-01_ses-01_t000`.

`trials.csv` columns: `trial_id, subject, session, run, trial_in_run, condition, label, word, onset_s, emg_flag_authors,
bad_flag`. `subject`, `session`, `run` are 1-based integers and `run` counts the five task runs of a session.
`condition` is `pronounced|inner|visualized`. `label`: 0 arriba, 1 abajo, 2 derecha, 3 izquierda.

Python API in `src/preprocessing/loader.py`:

```python
WORDS = ("arriba", "abajo", "derecha", "izquierda")
WINDOWS = {"precue": (-1.0, 0.5), "cue": (0.5, 1.0), "action": (1.0, 3.5), "late_action": (1.5, 3.5),
           "end_action": (2.5, 3.5)}
load_trials(config="model", condition="inner", subjects=None, window="action", picks="eeg")
    -> X float32 (n, ch, t) in microvolts, meta DataFrame (index 0..n-1), info dict(sfreq, ch_names, times)
    # picks: "eeg" | "eog" (EXG3-6) | "emg" (EXG7-8) | list of channel names
MONTAGES: dict[int, list[str]]   # 128, 64, 32, 16, 8; nested; chosen by position
class CausalFilter:              # __init__(sfreq_in, n_channels); process(chunk (ch, n)) -> filtered, decimated chunk
```

`CausalFilter` run in chunks must equal the `causal` config computed in one pass. A test proves it.

## Model outputs

- `experiments/<run_id>/config.json`: model, split, condition, window, picks, montage, seeds, package versions, device,
  git commit, dataset checksum file hash, durations.
- `experiments/<run_id>/splits.json`: per fold, lists of `trial_id` for train, val, test.
- `experiments/<run_id>/history.csv`: fold, seed, epoch, train_loss, val_loss, val_bacc (deep models).
- `results/predictions/<run_id>.csv`: `trial_id, subject, session, fold, seed, y_true, y_pred, p0, p1, p2, p3`. This is
  the single source for every metric, so the verifier can recompute them.
- `results/summary.csv`, `results/per_subject.csv`, `results/stats.json`.

`run_id` = `<model>__<split>__<condition>__<window>__<picks>[__shuffled]`.

## Hardware

- 8 channels, one ADS1299. Electrode positions = `MONTAGES[8]`, plus reference and bias (driven right leg).
- 250 samples/s per channel, 24 bit; the decoder resamples to 128 Hz and uses 0.5-40 Hz.
- Battery only. **No USB, charger or any other mains-reachable connector on the board**: the battery is removed to
  charge it. Programming header is for bench use with nothing worn. Data leaves by Bluetooth Low Energy only.
- Every electrode line, including reference and bias, has series resistance that limits fault current. The calculation
  and the limit it is compared with go in `hardware_design.md` with the source.
- Project name `eeg_afe8`. Net names in `hardware/kicad/expected_netlist.csv`: `ref,pin,pin_name,net`.
- The silkscreen, schematic title block and every report carry: "Research prototype. Not a medical device. Not
  evaluated for safety on people."
