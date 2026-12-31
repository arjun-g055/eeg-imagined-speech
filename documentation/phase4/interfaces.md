# Phase 4 interfaces

- `from src.phase4.data import load, DEV`: `X, meta, info = load(condition, person, part="eeg")`. X is float32 (trials, channels, samples) at 128 Hz
  in microvolts. `part` can also be `pre`, `emg`, `eog` for controls (and `emg`, `eog`, `control` windows of `ds_inner`).
- `araya_overt` and `araya_minimallyovert` give the spoken and whispered trials of the same people. Use them as extra training data or as a
  positive control. They are not a score of imagined speech.
- `from src.phase4.harness import experiment, leaderboard`: read the first lines of the file. `experiment` logs each attempt.
- Shapes (channels, samples, classes): `ds_inner` 128, 320, 4. `bcic` 64, 398, 5. `agu_*` 22, 180, 4. `coretto` 6, 448, 6.
  `araya_covert` 128, 800, 5 (loader corrected, plan amendment 1): five repetitions of one word, 160 samples each.
- One file for each area: `src/phase4/ssl.py`, `src/phase4/nets.py`, `src/phase4/neuro.py`. Do not edit `data.py`, `harness.py` or the files of
  another agent. Send a message to the lead if they have an error.
- A model must train in a clean process: `fit_predict` is a top-level function, and all settings are in `params`.
- Features or weights on disk: `data/derived/phase4/` and `checkpoints/phase4/`. Git ignores both.
