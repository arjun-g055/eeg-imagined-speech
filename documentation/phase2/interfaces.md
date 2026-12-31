# Phase 2 interfaces

The lead owns this file, `plan.md` and `src/decoding/core.py`. Tell the lead about a conflict. Do not change them.
Agents do not run `git commit`, `git stash`, `git checkout` or `uv add`. Do not change `hardware/` or any phase 1 file.

## Owners

| Agent | Paths |
|---|---|
| Data | `src/preprocessing/{nemar,unified}.py`, `tests/test_unified.py`, `documentation/phase2/datasets.md`, `figures/phase2/signal/`, `data/derived/unified/` |
| Decoding | `src/decoding/` (not `core.py`), `tests/test_decoding.py`, `results/phase2/decoding/`, `figures/phase2/decoding/`, `experiments/phase2/`, `checkpoints/phase2/` |
| Evidence | `src/evidence/`, `tests/test_evidence.py`, `results/phase2/evidence/`, `figures/phase2/evidence/` |
| Application | `app/`, `src/streaming/`, `src/neurofeedback/`, `tests/test_{app,neurofeedback}.py`, `documentation/phase2/neurofeedback_protocol.md` |
| Validation | `verification/phase2/` |

## Data

```python
from src.preprocessing.unified import load
X, meta, info = load(condition, subject, window="main", sfreq=128)
# condition: "ds_inner" | "bcic" | "agu_trad" | "agu_game"; subject: int from 1; one participant for each call
# X: float32 (n, ch, t), microvolts, EEG only, 0.5-40 Hz (bcic: filter each epoch alone; released as epochs)
# window: "main" (plan section 2) | "control" (plan section 7) | "eog" | "emg" (ds_inner only) | (t0, t1) seconds
# meta columns: trial_id, dataset, subject, session, paradigm, block, cue_group, rep, order, label, word, official_split
#   order = recorded order if known, else a stable index; block = run for ds_inner; rep from 0 in a cue group
# info: sfreq, ch_names, times, positions (ch, 3) in metres, fixed8 (8 names), frontal, temporal (lists of names)
SUBJECTS = {"ds_inner": range(1, 11), "bcic": range(1, 16), "agu_trad": range(1, 16), "agu_game": range(1, 16)}
```

Cache files are in `data/derived/unified/`. The second call for one participant must take less than 1 s.

## Decoder

```python
from src.decoding.models import make_decoder      # scikit-learn estimator on band covariances of selected bands and channels
make_decoder(name)   # "lda" | "logreg" | "fbcsp" | "riemann"; fit(C, y), predict_proba(C); C: (n, bands, ch, ch)
```

A configuration is JSON: `{"condition","subject","fold","words":[a,b],"band","channels":[names],"decoder"}`.
The decoding agent writes the `stability` choice of each fold to `results/phase2/decoding/selected.json`. The evidence agent
and the application read this file. Until it exists, use `broad`, `fixed8`, `lda` and the first two words.

## Outputs

- `results/phase2/decoding/predictions/<condition>__<arm>.csv`: `trial_id, subject, fold, arm, y_true, y_pred, p_1, pair`.
- `results/phase2/decoding/{per_subject,summary,controls}.csv`; `results/phase2/evidence/{per_subject,summary,curves}.csv`.
- `per_subject.csv`: `condition, arm, subject, score, n_test, chance`. The lead calculates the 14 confirmatory tests from it.
- Fix all seeds. Record the seed, the git commit and the package versions in a `config.json` for each run.

## Compute

The Mac has 10 cores and 16 GB. Use a maximum of 4 processes for each agent, and set `OMP_NUM_THREADS=1`.

## Text

Write all Markdown in ASD-STE100: short sentences (20 words maximum in a procedure, 25 in a description), active voice,
simple tenses, one meaning for each word, one instruction in each sentence.

`fold` starts at 1 in `selected.json` and in all prediction files. `outer_folds(...)[fold - 1]` gives the rows.
