# Methodology

## Part 1. Analysis plan, fixed before any inner-speech decoding result was seen

Written 2026-12-30, before the recordings were downloaded. The git commit that adds this file is the evidence of that.
Anything changed afterwards is listed in Part 2 with the reason. Part 1 is not edited.

### Question

Can standard baseline models classify which of four words a person silently says (inner speech) from scalp EEG, better
than chance, (a) in a held-out session of the same person and (b) in a person never seen in training? If a score is
above chance, can cues, eye movement or mouth muscle activity explain it?

### Data

OpenNeuro ds003626 v2.1.2 (Nieto et al. 2022, doi:10.1038/s41597-022-01147-2). 10 participants, 3 sessions each on one
day, 128 EEG + 8 external channels, 1024 Hz. Words: arriba (up), abajo (down), derecha (right), izquierda (left).
Chance = 25 %.

Conditions: **inner** speech is the target. **Pronounced** speech is a positive control (it contains real muscle
activity, so a working pipeline should decode it). **Visualized** is not used for the primary claim.

### Known shortcut in this dataset

The word is cued by a triangle that *points in the direction of the word* from 0.5 to 1.0 s. A decoder can therefore
read the visual response to the triangle, or eye movement towards it, instead of speech. Every analysis is reported by
time window for this reason.

Time is measured from concentration onset (trigger 42):

| Window | Interval (s) | Meaning |
|---|---|---|
| `precue` | -1.0 to 0.5 | Before the cue. Must be at chance. Above chance means a leak. |
| `cue` | 0.5 to 1.0 | Triangle on screen. Above chance is visual, not speech. |
| `action` | 1.0 to 3.5 | **Primary window.** Triangle gone; starts with the response to its disappearance. |
| `late_action` | 1.5 to 3.5 | Sensitivity check: drops the first 0.5 s after the triangle disappears. |

Zero-phase filters smear the cue backwards in time, so the `precue` control uses the causal filter configuration.

### Primary outcome

Balanced accuracy, `inner` condition, `action` window, all 128 EEG channels, `model` preprocessing. One value per
participant (mean over folds and seeds). Everything else is secondary and labelled so.

### Splits

1. **Subject-dependent** (`within`): leave one session out, per participant. Train on two sessions, test on the third.
   Sessions are from the same day, so this is *not* evidence of day-to-day stability. Validation = one whole run taken
   from the training sessions.
2. **Subject-independent** (`loso`): leave one participant out. Validation = two whole participants from the training
   set.

The two are never averaged or compared as if they answered the same question. Splits are made on whole sessions or
participants before any window is cut. No overlapping windows and no augmentation are used.

### Models and settings

Published defaults; no search on the outer folds.

| Name | Model | Tuning |
|---|---|---|
| `dummy` | most-frequent and stratified guessing | none |
| `bandpower_lr` | log band power (delta, theta, alpha, beta, low gamma to 40 Hz) per channel, standardised, L2 logistic regression | C in {1e-4, 1e-3, 1e-2, 1e-1, 1} by inner grouped cross-validation on training data |
| `eegnet` | EEGNet (Lawhern 2018), Braindecode defaults | none; early stopping on validation loss |
| `eegtcnet` | EEG-TCNet (Ingolfsson 2020; temporal convolutional network), Braindecode defaults | none; early stopping on validation loss |

Deep models: Adam, learning rate 1e-3, batch 64 (`loso`) or 16 (`within`), at most 200 epochs (`within`) or 60
(`loso`), patience 30 / 10, best validation-loss weights restored. Seeds 0, 1, 2; all are reported. Per-channel
standardisation uses training-fold statistics only. Pipeline debugging uses the `pronounced` condition, never `inner`
test folds.

### Statistics

- Unit of analysis: the participant (n = 10), not the trial.
- Per model and split: mean over participants with a 95 % bootstrap interval over participants, and a one-sided
  Wilcoxon signed-rank test against 25 %. Holm correction over the six primary tests (3 models x 2 splits).
- Per participant: label-permutation p-value for `bandpower_lr` (labels permuted within session, at least 200 times).
- Label-shuffle control for every model: the whole training procedure repeated on training labels permuted within
  session. Must fall to chance.
- With n = 10 only fairly consistent effects can be detected. A non-significant result means "not demonstrated", not
  "impossible".

### Artifact and shortcut controls (all `bandpower_lr`, same splits)

1. `precue`, `cue`, `action`, `late_action` windows.
2. EOG only (EXG3-6) and mouth EMG only (EXG7-8) in place of EEG. If these match the EEG score, the EEG score is not
   evidence of neural speech decoding.
3. Primary analysis repeated without the trials the dataset authors flagged as mouth-EMG contaminated.
4. `pronounced` condition as positive control.

### Electrode ablation

`bandpower_lr` on nested montages of 128, 64, 32, 16 and 8 electrodes, chosen by position in advance, never by score.
The 8-electrode set is the one the proposed ADS1299 hardware would record. If the full montage is at chance, ablation on
inner speech cannot show anything, so the same ablation is also run on `pronounced`.

### What would count as a problem

Above-chance `precue`; above-chance label-shuffled runs; EOG/EMG-only matching EEG; `cue` well above `action`; one
participant carrying the average. Each is reported whether or not it occurs.

## Part 2. Amendments and deviations

Each entry says when it was made and whether inner-speech decoding results existed at that time.

1. **2026-12-30, before any decoding result.** The recorded triggers show that the trial timing is later than the
   paper states. In participant 01 (500 trials), measured from trigger 42: the cue appears at 0.532-0.551 s (paper:
   0.5), disappears at 1.066-1.101 s (paper: 1.0), and the relax period starts at 3.60-3.65 s (paper: 3.5). The planned
   `action` window (1.0-3.5 s) therefore still contains up to about 0.1 s of the triangle. The windows are **not**
   changed. Instead the rule for interpreting them is made stricter: an above-chance `action` score may be described as
   possible inner-speech decoding only if `late_action` (1.5-3.5 s, no triangle) is above chance too. `precue` is
   unaffected.
2. **2026-12-30, before any inner-speech decoding result.** Training everything with three seeds was estimated at 8-14
   hours. The primary runs keep seeds 0, 1 and 2. For `eegnet` and `eegtcnet`, the label-shuffle control and the added
   `late_action` runs use seed 0 only. If a network's primary score is significantly above chance after Holm
   correction, seeds 1 and 2 are added to both of its secondary runs in that split.
3. **2026-12-30, before any inner-speech decoding result.** Details the plan left open. `within` validation is the last
   run of the training sessions (as few as 20 trials, so early stopping is noisy). `loso` validation is the next two
   participants in order. `bandpower_lr` has no early stopping and therefore also trains on the validation rows; C is
   chosen by balanced accuracy over up to five grouped folds. `late_action` is run on inner speech for all three models
   as a secondary analysis, to support amendment 1.
4. **2026-12-30, before any inner-speech decoding result. Withdraws amendment 2.** Two layers of each network (the long
   temporal filter and the all-electrode spatial filter) are now computed as matrix multiplications instead of
   convolutions, and training runs on the Apple GPU (MPS) instead of the CPU. Architecture, weights, data, epochs and
   optimiser are unchanged: over 60 double-precision training steps the losses of both versions differed by less than
   1e-13. On random input a batch of 64 took about 29 ms instead of 104-143 ms. Seeds 0, 1 and 2 are therefore used for
   every network run again, including the label-shuffle and `late_action` runs. Dropout draws differ between CPU and
   GPU, so individual scores can differ from a CPU run; the device is recorded with every run.
5. **2026-12-30, before any inner-speech decoding result. Repeated word orders.** Participants 05 and 09 received the
   same word order in all 15 runs; 04 and 06 received the same order in session 1 and in runs 1-2 of session 2. Trials
   of these pairs are not independent in `loso`. Trial position is not a model input, but slow drift could carry it.
   The primary `loso` analysis is unchanged. A sensitivity analysis repeats the four affected folds, for all three
   models and seeds, with the twin participant removed from training *and* validation, and reports both scores side by
   side. `within` is unaffected: no order repeats within a participant.
6. **2026-12-30, before any inner-speech decoding result. Stronger eye-movement control.** Band power ignores the sign
   of a deflection, so the planned EOG-only control cannot tell a look to the left from a look to the right. The
   recordings suggest gaze follows the cue on average (descriptive, untested). An exploratory control is added:
   logistic regression on the *signed* EOG time course, 0.25 s means of the horizontal (EXG3 minus EXG4) and vertical
   (EXG6 minus EXG5) derivations, each trial referred to its own mean over the 0.5 s before the cue, on inner speech
   in the `cue`, `action` and `late_action` windows and both splits. The temple electrodes are swapped between
   participants, so the horizontal sign is corrected per participant from its correlation with F7/F8. That uses no word
   labels, but in `loso` it does use unlabelled data of the test participant and is therefore transductive. If this
   control is above chance, an above-chance EEG score, above all from the networks, cannot be attributed to speech.
7. **2026-12-30.** Amendment 1's timing holds in all 30 sessions: cue on 0.532-0.566 s, cue off 1.066-1.116 s, relax
   3.600-3.666 s, with no difference between words. No cue appears before 0.5 s, so `precue` is clean.
8. **2026-12-30, before any inner-speech decoding result. Completes amendment 6.** The vertical EOG electrodes are also
   swapped in one participant (06), so the vertical derivation gets a per-participant sign as well, inferred without
   word labels (`VEOG_SIGN` in `src/preprocessing/loader.py`; correlations in `dataset.md`).
9. **2026-12-30, before any inner-speech decoding result. Withdraws the interpretation rule of amendment 1.** The
   independent audit (`verification/data_audit.md`, B1) showed that the 0.5 Hz high-pass filter carries the response to
   the triangle beyond 1.5 s: 20 % of a constant response is left, with opposite sign, at 1.5 s and 3 % at 2.5 s. In a
   simulation with a 10 uV response present only while the triangle was shown, `late_action` reached about 50 %. An
   above-chance `late_action` score therefore does not rule out the cue. Changes:
   - New secondary window `end_action`, 2.5-3.5 s, for all three models, both splits and all seeds on inner speech. It
     holds only 1 s of data, so a chance result there is weak evidence of absence.
   - No automatic "possible decoding" flag is computed. The results show the score next to every control (`precue`,
     `cue`, `late_action`, `end_action`, EOG band power, signed EOG, mouth EMG, label shuffle).
10. **2026-12-30, before any inner-speech decoding result. Limits on wording.** Each word was always cued by the same
    arrow direction. Even a score that passes every control cannot separate inner speech from remembering, imagining or
    attending to a direction. The strongest wording allowed is "the cued word/direction was classified above chance
    while the participant was asked to say the word silently". Exploratory test: the primary `within` models, trained on
    inner speech, are applied without retraining to the `visualized` trials of the same held-out session. Transfer
    would point to direction, not speech.
11. **2026-12-30, before any inner-speech decoding result. Completes amendment 5.** Removing the twin also removes
    training data. For comparison, the same four folds are repeated with one non-twin training participant removed
    instead (the first training participant, in numerical order, who is not the twin).
12. **2026-12-30, before any inner-speech decoding result.** The label-permutation test uses 1000 permutations for
    `within` and 200 (the planned minimum) for `loso`. In the size-matched comparison of amendment 11, participant 04's
    twin is a validation participant while the comparison removes a training participant, so for the networks that fold
    is matched in number of participants but not in role.
13. **2026-12-30, AFTER the inner-speech results were seen. Exploratory.** The `precue` control for `loso` was above
    chance (27.1 %, uncorrected p = 0.01), which Part 1 defines as a problem. Checks added because of it: the same
    window without the twin participant and without another one, on `visualized` and `pronounced` trials, and with
    EEGNet; and prediction of the word from word order alone, without EEG. `visualized` was allowed as a condition in
    `src/training/run.py` for this. None of these runs was planned, and they are labelled so in the results.
