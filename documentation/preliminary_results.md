# Preliminary results

Research prototype. Not a medical device. Offline analysis of a public dataset (OpenNeuro ds003626, 10 people). All
scores are balanced accuracy; guessing gives 25 %. Intervals are 95 % bootstrap intervals over participants; p-values
are one-sided Wilcoxon tests over the 10 participants, uncorrected unless marked Holm. Tables were generated from
`results/summary.csv`, `per_subject.csv`, `confusion.csv`, `stats.json` and `experiments/`. The plan, and which parts
were added later, is in `methodology.md`.

## Main result

**No model classified silently spoken words significantly better than guessing**, neither in a held-out session of the
same person nor in a new person.

| Model | Split | Mean % (95 % interval) | Above 25 % | p | p, Holm | Macro F1 |
|---|---|---|---|---|---|---|
| Band power + logistic regression | held-out session | 26.7 (24.5-29.1) | 5 of 10 | 0.194 | 0.583 | 0.25 |
| EEGNet | held-out session | 26.5 (25.0-28.1) | 6 of 10 | 0.049 | 0.244 | 0.26 |
| EEG-TCNet | held-out session | 25.2 (24.5-25.9) | 4 of 10 | 0.379 | 0.758 | 0.17 |
| Band power + logistic regression | held-out person | 25.1 (23.4-26.9) | 4 of 10 | 0.559 | 0.758 | 0.19 |
| EEGNet | held-out person | 26.5 (25.6-27.4) | 8 of 10 | 0.010 | 0.059 | 0.25 |
| EEG-TCNet | held-out person | 25.7 (24.8-26.6) | 7 of 10 | 0.084 | 0.336 | 0.18 |

The closest is EEGNet on new people: 26.5 %, 1.5 points above guessing, Holm p = 0.059. This is **not** evidence of
inner-speech decoding: it misses the threshold set in advance, and the same model is at or below 25 % in both later
time windows, where the triangle's influence is smaller. If there is an effect, it may sit in the first half second,
where the response to the triangle and eye movement are also present.

"Not demonstrated" is not "impossible". With 10 people and small standard models, a weak effect could be missed.

![Model comparison](../figures/ml/model_comparison.png)

## The pipeline can learn: spoken words

| Model | Held-out session | p | Held-out person | p |
|---|---|---|---|---|
| Band power + logistic regression | 49.3 (45.7-52.9) | 0.001 | 29.7 (27.1-32.5) | 0.008 |
| EEGNet | 41.7 (35.8-48.2) | 0.001 | 29.1 (26.8-31.4) | 0.005 |
| EEG-TCNet | 42.9 (37.1-49.4) | 0.001 | 30.3 (27.5-33.4) | 0.003 |

The same code classifies words said **aloud** well above chance. These trials contain mouth, face and eye activity, so
this shows that the pipeline works, not that it reads speech from the brain. It also shows how much harder new people
are than new sessions.

## Controls

Band power with logistic regression, inner speech, except for the eye-direction rows:

| Input or window | Held-out session | p | Held-out person | p |
|---|---|---|---|---|
| Before the cue | 24.6 (22.8-26.2) | 0.719 | 27.1 (25.8-28.4) | 0.008 |
| Cue on screen | 26.6 (25.5-27.8) | 0.016 | 25.2 (23.0-27.6) | 0.467 |
| **Action (primary)** | 26.7 (24.5-29.1) | 0.194 | 25.1 (23.4-26.9) | 0.559 |
| Late action, 1.5-3.5 s | 26.3 (24.1-28.3) | 0.125 | 25.8 (24.8-26.8) | 0.131 |
| End of action, 2.5-3.5 s | 25.7 (23.6-28.0) | 0.374 | 25.5 (24.7-26.3) | 0.169 |
| Eye channels, band power | 25.2 (22.8-27.6) | 0.460 | 24.8 (23.2-26.5) | 0.555 |
| Mouth muscle channels | 24.9 (23.2-26.4) | 0.500 | 23.9 (22.4-25.3) | 0.930 |
| Without flagged trials | 24.9 (23.1-26.9) | 0.587 | 24.8 (23.6-26.1) | 0.652 |
| Shuffled labels | 25.1 (24.1-26.2) | 0.512 | 24.7 (24.0-25.4) | 0.688 |
| Eye direction, cue on screen | 28.2 (25.6-31.5) | 0.024 | 27.7 (25.4-30.2) | 0.051 |
| Eye direction, action | 26.1 (24.3-27.9) | 0.155 | 26.2 (24.1-28.4) | 0.238 |
| Eye direction, late action | 24.9 (22.7-27.0) | 0.471 | 25.8 (23.9-27.7) | 0.195 |

Networks, inner speech:

| Network and window | Held-out session | p | Held-out person | p |
|---|---|---|---|---|
| EEGNet, action (primary) | 26.5 (25.0-28.1) | 0.049 | 26.5 (25.6-27.4) | 0.010 |
| EEGNet, late action | 25.3 (24.1-26.5) | 0.246 | 24.1 (23.2-24.9) | 0.949 |
| EEGNet, end of action | 24.7 (23.3-26.1) | 0.722 | 24.9 (23.5-26.5) | 0.644 |
| EEGNet, shuffled labels | 24.8 (23.7-25.8) | 0.607 | 25.4 (24.2-26.5) | 0.255 |
| EEG-TCNet, action (primary) | 25.2 (24.5-25.9) | 0.379 | 25.7 (24.8-26.6) | 0.084 |
| EEG-TCNet, late action | 25.2 (24.4-26.1) | 0.339 | 25.2 (24.7-25.6) | 0.148 |
| EEG-TCNet, end of action | 25.1 (24.4-25.8) | 0.339 | 24.9 (24.4-25.5) | 0.508 |
| EEG-TCNet, shuffled labels | 25.2 (24.3-26.0) | 0.375 | 25.3 (24.5-26.2) | 0.278 |

- Training on **shuffled labels** gives chance for every model, as it must.
- **Eye direction while the triangle is on screen** gives the highest inner-speech score of all (held-out session). Gaze
  seems to follow the triangle in some people. This is exploratory and uncorrected, and it leans on participant 08.
- **Random guessing** in proportion to the word counts scored 26.1 % in the held-out-session split (p = 0.041). That
  is pure luck, and about as high as the models.
- **Mouth muscle** channels are at chance.
- 6 of 49 tests on inner speech have p <= 0.05 without correction. The tests share data, so the number expected
  by chance is not exact, but without any effect it would be about 2 or 3. So there are somewhat more than expected;
  they are mostly in windows or inputs that hold the triangle, gaze or its after-effects.

### One warning sign: the pre-cue control

The plan says that the window before the cue must be at chance and that a higher score means a problem. For new people
it was 27.1 %. The checks added after seeing this (exploratory):

| Data | Model | Mean % (95 % interval) | p |
|---|---|---|---|
| Inner (planned control) | Band power + logistic regression | 27.1 (25.8-28.4) | 0.008 |
| Visualized | Band power + logistic regression | 24.5 (22.6-26.1) | 0.512 |
| Pronounced | Band power + logistic regression | 22.4 (20.1-24.6) | 0.967 |
| Inner | EEGNet | 24.9 (24.1-25.9) | 0.624 |

It does not appear in the two other sets of trials (same people, different trials) or with EEGNet. Removing the participant with the same word
order does not lower it, and word order alone, without EEG, predicts nothing (23.7-23.9 %,
`verification/precue_followup.py`). The auditor looked for a leak through overlap with the previous trial, the
previous word, slow drift, word order and the filter, and found none; the score moves between 24.9 and 27.8 % when the
training trials are resampled. It is probably chance, but this was one of only two planned pre-cue tests, so chance is
not a complete explanation, and the cause is not proven. It
is also **larger than every primary score**, which shows how little a score of 26-27 % means in this dataset.

![Scores by time window](../figures/ml/window_controls.png)

### Do the models read direction instead of speech?

Models trained on silent speech, tested without retraining on trials where the person imagined movement in the cued
direction (exploratory):

| Model | Tested on silent speech | Tested on imagined movement | p |
|---|---|---|---|
| Band power + logistic regression | 26.7 (24.5-29.1) | 25.3 (22.8-27.0) | 0.087 |
| EEGNet | 26.5 (25.0-28.1) | 25.7 (24.8-26.7) | 0.082 |
| EEG-TCNet | 25.2 (24.5-25.9) | 25.6 (24.9-26.4) | 0.098 |

There is no clear transfer, but as nothing was decoded in the first place, this test cannot answer the question.

### Participants with the same word order

Mean over participants 04, 05, 06 and 09, new-person split, in %:

| Model | Everybody else | Without the twin | Without another person |
|---|---|---|---|
| Band power + logistic regression | 25.5 | 25.4 | 24.0 |
| EEGNet | 25.7 | 24.9 | 24.8 |
| EEG-TCNet | 24.5 | 24.6 | 24.5 |

Removing the twin makes no clear difference.

## Fewer electrodes

Band power with logistic regression:

| Electrodes | Inner, session | Inner, person | Spoken, session | Spoken, person |
|---|---|---|---|---|
| 128 | 26.7 (24.5-29.1) | 25.1 (23.4-26.9) | 49.3 (45.7-52.9) | 29.7 (27.1-32.5) |
| 64 | 25.8 (24.0-27.3) | 23.8 (22.9-24.7) | 48.3 (46.1-50.7) | 28.5 (25.9-31.2) |
| 32 | 26.1 (24.6-27.5) | 23.7 (22.9-24.4) | 49.0 (46.6-51.3) | 29.8 (27.1-32.8) |
| 16 | 26.6 (24.8-28.2) | 25.8 (24.3-27.3) | 48.0 (43.8-52.6) | 29.6 (24.9-34.3) |
| 8 | 26.4 (24.3-28.4) | 26.2 (24.9-27.7) | 47.7 (44.4-50.9) | 29.4 (25.9-33.2) |

For silent speech there is nothing to lose, so the comparison says nothing. For words said aloud, 8 electrodes do about
as well as 128. That is encouraging for the 8-channel board only in a narrow sense: the signal there is probably
muscle and eye activity, which is large and easy to record.

## Errors and learning

EEGNet, new person, silent speech; each row adds up to 100 %:

| Said \ predicted | arriba (up) | abajo (down) | derecha (right) | izquierda (left) |
|---|---|---|---|---|
| arriba (up) | 33 | 22 | 24 | 21 |
| abajo (down) | 34 | 22 | 23 | 20 |
| derecha (right) | 32 | 20 | 27 | 21 |
| izquierda (left) | 33 | 20 | 24 | 23 |

The rows are almost the same: the model prefers "arriba" and "derecha" whatever was said. There is no pair of words
that is confused in particular.

| Model | Split | Fits | Training time, min | Median best epoch | Training loss, last epoch | Validation loss, last epoch |
|---|---|---|---|---|---|---|
| EEGNet | session | 90 | 3.3 | 4 | 0.15 | 1.99 |
| EEGNet | person | 30 | 5.3 | 5 | 1.20 | 1.48 |
| EEG-TCNet | session | 90 | 4.9 | 20.5 | 1.21 | 1.46 |
| EEG-TCNet | person | 30 | 9.7 | 17 | 1.39 | 1.39 |

**Overfitting is clear**, most of all for EEGNet within one person: it learns its training trials almost perfectly while
the validation loss rises above 1.39, the loss of guessing. Early stopping therefore keeps a very early version.

![Learning curves](../figures/ml/learning_curves.png)

## Individual participants

The permutation test for the logistic regression gives p <= 0.02 for participants 02 and 09 (held-out session) and 08
(held-out person), out of 20 uncorrected tests; about one is expected below 0.05 by chance. No participant reaches
that level in both splits. All values: `results/per_subject.csv`.

## Replay demo

The inner-speech model in the demo got 20 of 80 held-out trials right, exactly chance. Its confidence values therefore
mean nothing, and the page says so.

## What this supports

1. A tested, leakage-checked pipeline with standard baselines exists.
2. In this dataset those baselines do not decode silent speech, and scores of 26-27 % can appear without any word
   information.
3. The design of the experiment matters at least as much as the model: here cues, gaze and word meaning are tied
   together.

It does not support any claim that inner speech was decoded, that decoding works in real time, or that it would help a
patient. See `limitations.md`.
