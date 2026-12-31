# Phase 2 analysis plan

Research prototype. Not a medical device. Date: 2026-12-31.

We wrote this plan before we calculated any score on the new data. Part 1 does not change. Put each later change in
Part 2 with its date and its reason. The results of phase 1 stay in `documentation/preliminary_results.md`.

# Part 1. Fixed plan

## 1. Questions

1. Does personal selection of words, frequency band and electrodes increase accuracy on new data?
2. Does a stability rule select better than the highest validation score?
3. Does adaptive evidence accumulation give more correct answers in the same time?

## 2. Data

| Name | Data | Words | Known problem |
|---|---|---|---|
| `ds_inner` | ds003626, silent speech, 10 people, 3 sessions on one day | 4 | An arrow shows the word. Each word has one direction. |
| `bcic` | nm000113, 15 people, 80 epochs for each phrase | 5 | The release has no trial order. Epochs from one cue share samples. |
| `agu_trad` | nm000174, 15 people, 40 cues with 3 repetitions | 4 | The written word stays on the screen. The first repetition has a beep. |
| `agu_game` | nm000174, 15 people, 120 single trials | 4 | An arrow comes before the word. The person says the word aloud immediately after. |

The words in all four sets are real words or phrases. They are not syllables that stand for commands.

Windows: `ds_inner` 1.0 to 3.5 s after trigger 42; `bcic` the full epoch; `agu_trad` and `agu_game` 0 to 1.4 s.
A window that is longer than 1.4 s in nm000174 includes the subsequent repetition or the spoken word.

The word order in `agu_trad` and `agu_game` is one recording on one day for each person. The paper does not say if the
two paradigms were on different days. Do not call this a test across days.

## 3. Splits

- A cue group is all repetitions after one cue. A split never divides a cue group.
- `ds_inner`: the test set is one full session.
- Other sets: 5 outer folds. For each word, the cue groups go into 5 consecutive parts.
- For `bcic`, we find the cue groups from samples that two epochs share. If the method cannot group the epochs with
  high confidence, the score is only an upper limit, and the reports must say so.
- All selection uses inner folds of the training data. The code is `src/decoding/core.py`.
- The score is balanced accuracy for each fold, then the mean for each person. A person is the statistical unit.

## 4. Decoder and arms

The main decoder is log band power with shrinkage linear discriminant analysis (LDA).

Selection grid: all word pairs; 6 bands; 4, 8, 16 or all electrodes. Electrodes are ranked by the F value between the
two words, on training data only.

| Arm | Words | Band and electrodes |
|---|---|---|
| `fixed` | The pair with the best mean inner score of the **other** people | `broad`, fixed 8 electrodes |
| `conventional` | Mean of all pairs | `broad`, all electrodes |
| `peak` | Highest inner score | From the same grid cell |
| `stability` | Highest stability score | From the same grid cell |
| `cross_subject` | Same pair as `fixed` | `broad`, fixed 8 electrodes, training on other people |

Stability score = mean − 0.5 × SD − 0.25 × max(0, mean − mean with half of the training cue groups)
− 0.005 × log2(electrodes / 4). The mean and the SD are of the inner folds. The third term is the calibration cost.
Remove each term one time as an ablation.

Six decoders get the same test on the `fixed` pair and on all words: band power with logistic regression, LDA,
filter-bank CSP, Riemannian tangent space, EEGNet and EEG-TCNet.

## 5. Evidence accumulation

- An observation is one repetition in `bcic` and `agu_trad`. These are real repetitions.
- In `ds_inner` and `agu_game`, an observation is a 1 s window with a 0.25 s step in one trial. The windows overlap.
- Calibrate probabilities on inner-fold predictions. Fit one discount factor for correlated observations there also.
- Methods: one observation; fixed count; majority vote; adaptive stop with a threshold, a maximum and an abstention.
- Select thresholds on training data only.
- Main comparison: the adaptive method against the fixed count at the same mean number of observations.
- A sequence that joins different cues is a simulation. Report it separately with the label "simulated sequence".

## 6. Confirmatory tests

One-sided Wilcoxon signed-rank tests, with people as units. Holm correction applies to all 14 tests together.

- For each of the 4 data sets: `stability` > 50 %; `stability` > `fixed`; `stability` > `peak`. (12 tests)
- For `bcic` and `agu_trad`: adaptive > fixed count at the same mean number of observations. (2 tests)

All other results are exploratory. Give their p-values without a claim, and give the number of tests.

## 7. Controls

- Shuffle the words between cue groups in the training data, 20 times or more for each person. Repeat all selection steps.
- `ds_inner`: signals before the cue; only eye channels; only mouth-muscle channels.
- `agu_trad`: the rest before the word appears. `agu_game`: the time before the arrow.
- All sets: only frontal electrodes (eye activity) and only temporal electrodes (muscle activity).
- `bcic`: compare the clean split with the official split and with a random split. This measures the leak.
- EOG and EMG are controls. They are never decoder inputs.

## 8. Limits on claims

- No data set here can show that a score comes from silent speech. Each has a cue that carries the word.
- Binary chance is 50 %. Four-word chance is 25 %. Five-word chance is 20 %. Do not compare raw scores between them.
- If a control scores as high as the decoder, say so next to the decoder score.
- Report all failed runs.

# Part 2. Amendments

## Amendment 1. One word order in nm000174 (2026-12-31, before any phase 2 score)

**Finding.** All 15 people got the same word sequence in `agu_trad`, and the same sequence in `agu_game`. In the game, the
previous word partly predicts the next word. The time before the arrow in the game shows the previous movement.

**Problem.** The trial position gives the word. A slow change in the signal can thus look like a word effect. It can also
occur in the same direction in all people, so the 15 people are not fully independent tests of a word effect.

**Changes.**

1. `cross_subject` on `agu_trad` and `agu_game` is not evidence for decoding. Report it only with this warning.
2. Add a position-only control: the same folds and the same LDA, with only functions of the trial position as input.
3. Add a shift control. Move the word sequence by k cues in a circle, with the same k for all people. Use 20 values of k
   that spread evenly over the sequence. Repeat all selection steps. Compare the group mean with these 20 group means.
4. The 14 tests do not change. But a positive result on `agu_trad` or `agu_game` supports a word effect only if the
   group mean is also higher than all 20 shifted means, the position-only control and the control window.
5. `agu_trad` has 40 independent control samples, because the 3 repetitions of a cue share one rest period.
6. The fixed 8 electrodes come from `info["fixed8"]`. The nm000174 cap has no FC5, CP5, FC6 or CP6.

## Amendment 2. Cue groups in `bcic` (2026-12-31)

At this time, test scores existed for the other three sets. No clean `bcic` score existed. One replay score of 71 % for
person 1 existed, from a split that did not keep the cues whole. It is not valid.

1. Exact shared samples give 3,087 of 4,500 links between repetitions. The DC level gives the other 1,413 links. On
   hidden exact links, the DC method found 99.6 % or more. All epochs are now in cue groups.
2. 40 % of the exact links cross the official split. The official split and a random split are thus not valid tests.
3. The score on the cue-group split is not only an upper limit for this reason. But the time order of the cues is
   unknown. If the words were in blocks, slow drift could increase the score. The paper says that the cue order was
   random. Cues with a similar DC level have the same word in 19.9 % of cases, and chance is 19.2 %. This is weak
   evidence, because the DC level also changes much in one cue. Give this limit with each `bcic` score.

## Correction to Amendment 2 (2026-12-31)

The value "99.6 % or more" for hidden links was wrong. The DC method found 3,077 of 3,087 hidden links (99.7 %) in total.
For person 4 it found 96 %. All 3,026 high-confidence links were correct. Person 11 has one group of 8 epochs that the
method cannot divide. The method limits a chain to 4 epochs. Thus "all chains have 4 epochs" is not independent proof.

## Correction to Amendment 1 and notes from the audit (2026-12-31)

1. The title of Amendment 1 says "before any phase 2 score". The first `ds_inner` scores were 13 s older than its commit.
   The author did not see them. The nm000174 scores, which the amendment is about, came later.
2. The decoding and evidence code entered git together with the results. Git thus does not prove that the code is older.
   The auditor ran the code again and got the same scores.
3. The plan did not name the word pair for the two evidence tests. The agent set it before the scores: the first two words.
4. The rest control in `agu_trad` has 40 samples, and the main result has 120. With 40 samples, both scores are 50.3 %.
   The rest control thus cannot show that the main result comes from the word.
5. The position-only control is one observation, not 15, because all people have the same order.
