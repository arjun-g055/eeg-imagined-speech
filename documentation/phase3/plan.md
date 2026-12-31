# Phase 3 plan

Research prototype. Not a medical device. Date: 2026-12-31.

We wrote this plan before we calculated a score on the new data. Part 1 does not change. Put each later change in Part 2
with its date and its reason. The results of phase 1 and phase 2 stay as they are.

# Part 1. Fixed plan

## 1. Question

Does the complete method from phase 2 give better results than a standard decoder for people it has not seen?

The complete method is: personal selection of words, band and electrodes, then calibration, then an adaptive stop.
In phase 2 it scored 55.2, 54.7, 59.3 and 51.4 % (chance 50 %). We selected that combination after we saw scores, so
those numbers are not a confirmation.

## 2. What we tested before

- Six decoders: band power with logistic regression or LDA, filter-bank CSP, Riemann, EEGNet, EEG-TCNet.
- Personal selection with two rules. Three stop rules. Transfer between two paradigms.
- Not tested: pretrained EEG models.

## 3. New data

`coretto` is NEMAR dataset nm000258 (Pressel Coretto, Gareis and Rufiner, 2017): 15 people, silent speech, 6 electrodes (F3,
F4, C3, C4, P3, P4), 1024 Hz. We use the six Spanish command words. Four of them are the words of ds003626.

Before this plan we looked only at the labels, the number of trials, the number of missing values, the signal size and
the checksums. We did not decode anything. The words are mixed in time: the word changes between 88 and 94 % of
consecutive word trials. Slow drift is thus not a simple explanation of a good score.

Limits of these data:

- There are only 6 electrodes. Electrode selection has almost no effect here.
- There is no signal from before the word, and no eye or muscle channel.
- The public release was filtered from 2 to 45 Hz.
- We assume that the row order is the time order. The release does not say so.

## 4. Fixed method

- Trials: silent word trials that the authors marked as free of artifacts. Window: 0.5 to 4.0 s of the trial. Sampling rate
  after resampling: 128 Hz.
- Splits: 5 outer folds and 4 inner folds from `src/decoding/core.py`. Each trial is one cue group.
- **Approach**: `one_draw` in `src/evidence/controls.py`, arm `adaptive`, without a change. All selection uses training data.
- **Standard decoder**: band power from 4 to 40 Hz on all electrodes, shrinkage LDA, the full window, no selection. The
  score is the mean of all 15 word pairs.
- The score is balanced accuracy for each fold, then the mean for each person. The person is the statistical unit.

## 5. Tests

One-sided Wilcoxon signed-rank tests on 15 people, with Holm correction for the two tests, at 0.05.

| Test | Claim |
|---|---|
| H1 | The approach is above 50 %. |
| H2 | The approach is above the standard decoder. |

We say "confirmed" only if the corrected p-value is below 0.05. We run the test one time and report the result in all cases.
With 15 people and a spread of 6 to 9 points, a true mean gain of approximately 4 to 7 points is necessary for 80 % power.

Descriptive results, without a claim: 100 runs with shuffled training words, each with the full selection; all trials with
the artifact trials included; the personal decoder without the adaptive stop; the fixed count at the same mean time.

## 6. Pretrained models (exploratory, old data only)

- Models: CBraMod, LaBraM and REVE, with frozen weights. The published lists of training data do not include our data sets.
- Not used: EEGPT (fixed set of 58 electrodes at 256 Hz), BIOT (16 bipolar signals), LUNA (its licence does not permit
  derivatives).
- Method: the mean of the output tokens over time for each electrode, then the same LDA and the same outer folds as in phase
  2, with all words.
- Rule: a model goes into the new test as a third claim only if its mean gain against band power LDA is 2 points or more,
  and it is better in 3 or more of the 4 old sets. If not, it does not touch the new data.
- We also score the models on the three splits of `bcic` from phase 2 (official, random, whole cues) to see if the
  data leak changes their results.

## 7. Limit on work

One frozen screen, one new test. No search for architectures or settings. Self-supervised training, domain-adversarial
training, graph networks and meta-learning are not in this phase, because the old data are too small to select between
them without a false result.

## 8. Limits on claims

A good result shows that the method can find a difference between imagined words in these people. It does not show
which activity gives the difference. It is not a test across days, and it is not a test of a real-time system.

# Part 2. Amendments

## Amendment 1. Control on EEG with a known signal (2026-12-31, after the test on `coretto`)

The approach failed on `coretto` (H1 and H2, 48.5 % against 51.4 % for the standard decoder). That result stays. We do not
change the method and we do not run it on `coretto` again.

The failure has two possible causes: the method does not work, or the data do not have a signal that these decoders can
use. A new test separates them. It uses EEG in which the signal is well known.

- **Data**: `mi`, NEMAR nm000139 (BNCI 2014-001): 9 people, 22 electrodes, two different days, four imagined movements (left
  hand, right hand, feet, tongue), 72 trials for each movement on each day. **These data are not speech.** We looked only at
  the first lines of one event file before this amendment.
- **Method**: the same frozen approach. All fitting and selection use day 1. The score comes only from day 2.
- Window: 0.5 to 4.0 s after the cue, 128 Hz, the 22 EEG electrodes, all trials. The eye channels are not used.

One-sided Wilcoxon tests on 9 people, Holm correction for the two tests, at 0.05:

| Test | Claim |
|---|---|
| M1 | The approach is above the standard decoder (mean of all 6 movement pairs). |
| M2 | The adaptive stop is above a fixed count at the same mean time, with the same personal decoder. |

M1 includes the gain from the selection of an easy pair. That is part of the method, but it is not a better decoder. We
thus also give the standard decoder on the same selected pair, without a claim. We also give 100 shuffled runs.

A good result shows that the method can help **if the EEG has a signal**. It does not show that the method decodes speech.

## Correction to Amendment 1 (2026-12-31, after one run with an error)

The first run on `mi` used the wrong time window. The event in the file is the start of the trial, not the arrow. The arrow
comes 2 s later. The run thus used 1.5 s before the arrow and only 2 s after it, not 0.5 to 4.0 s after the cue as the
amendment says.

We saw the scores of that run before we found the error (approach 54.9 %, standard decoder 57.7 %, M1 not significant,
M2 corrected p = 0.074). We looked for an error because the standard decoder was much lower than usual for these data. We
confirmed it without a decoder: the README gives the interval as 2 to 6 s, and the mean response of all people at POz to
all arrows starts at 2.0 s.

The only change is the window. The invalid result stays in `results/phase3/movement_test_invalid_window.json`. Because we saw
a score before the correction, a reader must know about this repeat.

Note after the audit (2026-12-31): the mean response at POz is flat until 2.0 s and the first response comes at approximately 2.2 s.
The arrow comes at 2.0 s. The window does not change.
