# Audit of the EEG data pipeline and experimental design

Agent F, 2026-12-30. Gate before any model is run on inner speech. No classifier was trained or scored on `inner`; only
`pronounced` recordings and simulated noise were used.

**Verdict: the data, splits, statistics and networks are correct. Do not start the inner runs until B1 is settled.** B1 is a
rule in the plan, not a bug in the data. It must be changed before results are seen, or the change loses its value.

Scripts: `check_raw.py`, `check_pipeline.py`, `check_design.py` in `verification/`. Audited source (preprocessing, training, models,
metrics.py), SHA-256 of the files joined: 8c370f2506c1. These files had uncommitted edits, so a later version needs a new check.

## Findings

### B1. BLOCKER: an above-chance `late_action` score does not rule out the cue
Amendment 1 allows "possible inner-speech decoding" if `action` and `late_action` (1.5-3.5 s) are both above chance, because no triangle
is on screen then. But the 0.5 Hz high-pass filter carries any response to the triangle into that window.
- A unit pulse lasting only 0.55-1.08 s leaves -0.20 at 1.5 s, -0.10 at 2.0 s and -0.03 at 2.5 s after the `model` filter. The
  `causal` filter does it too (-0.08, +0.14, +0.05).
- Simulation: 1/f noise (10 uV), 8 channels, a word-specific response **only while the triangle is shown**, chance 25 %:

| Response | Decoder | No filter, 1.5-3.5 s | `model`, 1.5-3.5 s | `model`, from 2.5 s |
|---|---|---|---|---|
| 10 uV | linear, signed time course | 25 % | **48-50 %** | 24 % |
| 10 uV | EEGNet (one run, 80 test trials) | not run | **50 %** | 33 % |
| 10 uV | project's `bandpower_lr` | not run | 23 % | 28 % |
| 5 uV | linear, signed time course | 26 % | 33 % | 24 % |

  The size of a word-specific response in the real data is unknown, so this shows that the rule can fail, not that it will.
  The networks are exposed; band power barely is.
- `metrics.py` turns the same rule into `may_be_called_possible_decoding`. It looks only at the two p-values, not at the signed-EOG, EOG, EMG,
  `precue` or label-shuffle controls that the plan says can overturn a result.
- Resolve, before any inner run: (1) add an amendment that withdraws the rule as sufficient evidence; (2) add a window with little filter
  aftermath, for example 2.5-3.5 s, or data without a high-pass filter and detrended inside the window, for all three models; (3) make the flag
  require every control, or remove it.

### M1. MAJOR: the design cannot separate silent speech from remembering the arrow
Each word always goes with one arrow direction. Remembered direction, covert attention and imagined movement therefore predict the word
as well as speech does, in every window. No filter or window fixes this.
- Resolve: limit the strongest allowed wording to "the four task conditions could be told apart during the inner-speech period", and say why. Optional
  exploratory test: train on `inner`, test on `visualized`. Transfer would point away from speech.

### M2. MAJOR: the code that will produce the results is not committed
Eight files in `src/models`, `src/training` and `src/evaluation` differ from the last commit, so the commit stored with each run does not contain its code. A source hash is
stored, but it cannot restore the code. Resolve: commit, then start the inner runs from a clean tree.

### Minor
| # | Finding | Resolve |
|---|---|---|
| m1 | `check_folds` accepted five faulty inputs: a `loso` fold testing two participants; two folds with one name (resuming relies on names); a `subject` column that contradicts `trial_id`; copied trials under new IDs; most training rows missing. **None occurs in the real splits.** | Check one test participant, unique names, and `trial_id` against the columns |
| m2 | The twin analysis trains on 8 participants, not 9. A lower score could come from less data. | Also drop one unrelated participant, or state it |
| m3 | Words were balanced within each run, but permutations shuffle within a session. The p-value is close, not exact. | Shuffle within run, or state it |
| m4 | A resumed run does not notice changed code or rebuilt derived data. | Compare the source hash and a hash of the derived files |
| m5 | "EOG only" channels are referenced to the earlobes, so they also contain brain signal. EOG matching EEG is a warning, not proof of eye movement. | State it |
| m6 | Undocumented: the sub-01 ses-03 recording lacks its last 1,803 bytes at the source too (after the last trial); sub-10 ses-01 has a stray code 32 three samples after a 44, correctly ignored. | Add to `dataset.md` |
| m7 | `demo/train.py --condition inner` scores an inner test session outside the plan. | Do not run it before the primary runs |

## Checked and correct
1. **Raw to derived.** With my own BDF reader, all 30 sessions and 5,640 trials: 0 word, 0 run and 0 onset differences. Exceptions are exactly those
   documented: 40 relabelled trials (sub-03 ses-01 run 3), 5 without a triangle trigger, 6 without trigger 42.
   Signals: sub-03 ses-01, sub-06 ses-02 and sub-10 ses-03 (`model`, 5 channels each) agree within 0.044 uV; those and sub-08 ses-01
   (`causal`, 15 channels) within 0.0002 uV, same scale, order and timing. For `model` I used MNE's filter coefficients but applied them myself.
   `broad` was compared only with approximate filters: no time shift, similar scale.
2. **No statistics across trials** reach the signals. Exceptions, both harmless: the session's median delay places 6 missing onsets, and `bad_flag` is a fixed
   threshold per trial. `.dat` and `.pkl` are opened only through the restricted unpickler.
3. **Causal filter:** changing the input after time t leaves all earlier output identical. `precue` needs it: with the `model` filter, the simulated 10 uV
   cue response was decoded *before* the cue at 66 %; with `causal`, 25 %.
4. **Splits:** 176 folds (within, loso, twin-excluded; with and without flagged trials; inner and pronounced metadata). 0 shared trials, sessions, runs or
   participants where forbidden; every trial tested once. Montages only select channels.
5. **Test rows are never seen:** I replaced them with noise and wrong labels. Scaler, chosen C, coefficients, early stopping and network weights stayed
   identical in all 12 cases. Temperature scaling exists only in the demo and is fitted on the validation run.
6. **Shuffle control:** training and validation labels only, within session, before scaling and tuning. Permutation p = (1 + k) / (1 + n) confirmed.
7. **Metrics:** balanced accuracy, macro F1, Holm and Wilcoxon (against all sign patterns, ties and zeros included) match my code; bootstrap limits agree within
   0.002. Used simulated predictions and the four `pronounced` runs complete at the time.
8. **Fast layers:** outputs and all gradients equal Braindecode to 1e-15 in double precision. EEGNet checkpoints loaded into the untouched network
   on CPU reproduce the saved GPU predictions within 2e-7 (420 of 420 classes).
9. **Word orders:** 05/09 identical in 15 runs, 04/06 in 7. No other pair agrees in more than 50 % of positions in any run (mean 25 %).
10. **Eye electrodes:** all 10 horizontal and 10 vertical signs confirmed in every session from the raw files, the vertical ones from blinks.
    My own right-minus-left gaze difference was small (at most 2.7 uV, one of ten participants below p = 0.05, uncorrected).

`pronounced` balanced accuracy: `bandpower_lr` 49 % within, 30 % loso; EEGNet 42 % and 29 %. The pipeline can find a signal, probably muscle.

## Not checked
- EEG-TCNet checkpoints and predictions: not finished. Its layers were checked.
- `broad` exactly; signals of the other 26 sessions; the authors' `.dat` contents beyond the comparison above.
- Claims in `dataset.md` taken from papers and other datasets, and the comparison with the authors' epochs.
- Real size of the cue response in inner speech, which B1 depends on.
