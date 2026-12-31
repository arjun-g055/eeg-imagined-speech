# Phase 3: findings

Research prototype. Not a medical device. Not evaluated for safety on people. Date: 2026-12-31.

## 1. Summary

- **The approach does not decode imagined words on untouched data.** We had not used the data of these 15 people before. The training
  for each person used other trials of the same recording. In this test it scored 48.5 %. A simple band power decoder scored
  51.4 %. Chance is 50 %.
- **The approach works when the EEG has a known signal.** For imagined movement in 9 people, trained on one day and tested on
  another day, it scored 82.4 %. The simple band power decoder scored 69.8 %. The approach was better in all 9 people
  (corrected p = 0.004). This result is not about speech.
- **The approach is not better than a stronger usual method for movement.** The audit tested a common spatial pattern (CSP) decoder. It
  scored 80.3 % without any selection. With the pair that our approach selected, it scored 86.4 %.
- **Three large pretrained EEG models did not help.** With correct splits they were near chance.
- **The data leak in a known competition set also increases the scores of pretrained models.** REVE scored 32.8 % with the
  official split and 22.4 % with a correct split. Chance is 20 %.

The first two results agree with one explanation: the method can use a signal if one is there, and these speech data have no
signal that these decoders can use. They do not prove it. The two data sets also differ in electrodes, trials, people and task.

![The approach on two data sets](../../figures/phase3/approach.png)

## 2. Test on new speech data

The plan fixed the method and the two tests before the first score. We ran the test one time.

| | Score [95 % CI] | Corrected p |
|---|---|---|
| Approach | 48.5 [46.6, 50.6] | H1, above chance: 1.00 |
| Simple band power decoder | 51.4 [49.9, 52.7] | |
| Difference | −2.9 [−5.0, −0.6] | H2, above the simple decoder: 1.00 |

- 3 of 15 people were above chance. 80 of 100 runs with shuffled words were as good or better.
- The phase 2 scores of the same method (55.2, 54.7 and 59.3 %) did not repeat. We had selected that method after we saw its scores.
  This is the reason for a test on new data.
- These data have only 6 electrodes. The result does not show that decoding is impossible with more electrodes.

## 3. Test on EEG with a known signal

The data are nm000139 (BNCI 2014-001): imagined movement of the left hand, right hand, feet and tongue. All selection and training used
day 1. All scores come from day 2.

| | Score [95 % CI] |
|---|---|
| **Approach** | **82.4** [73.7, 90.8] |
| Simple band power decoder, mean of all pairs | 69.8 [63.0, 76.4] |
| Simple band power decoder, on the pair that the approach selected | 75.1 [65.7, 84.4] |
| Same personal decoder, fixed count at the same mean time | 81.0 [71.6, 89.9] |
| CSP decoder, mean of all pairs (not planned) | 80.3 |
| CSP decoder, on the pair that the approach selected (not planned) | 86.4 |

- M1, approach against the simple decoder: +12.6 points [8.7, 16.1], 9 of 9 people, corrected p = 0.004.
- 5.3 of these points come from the selection of an easier pair. The other 7.3 points [4.2, 10.9] stay when the simple decoder gets
  the same pair (p = 0.004, not planned).
- **Personal selection also helps the better decoder.** CSP gains 6.1 points from the selected pair, in 7 of 9 people (not planned,
  two-sided p = 0.020). Personal selection with CSP is the best idea for a next version. It needs a new test.
- M2, adaptive stop against a fixed count: +1.4 points [0.2, 2.6], corrected p = 0.061. **This is not significant.** Most of the
  gain thus comes from the personal selection and the short windows, and not from the adaptive stop.
- No shuffled run of 100 was as good.

**The first run had an error.** It used a window that started 2 s too early. In that run the approach scored 54.9 % and the simple decoder
57.7 %. We found the error from the README and from the mean brain response, not from a decoder. We corrected only the
window. Because we saw a score before the correction, this test is weaker than a test with one run. See the correction in
`documentation/phase3/plan.md`.

## 4. Pretrained models

Frozen weights, the mean of the output for each electrode, then the same LDA. All words. Mean balanced accuracy in %.

| Model | `ds_inner` | `bcic` | `agu_trad` | `agu_game` | Mean gain |
|---|---|---|---|---|---|
| Chance | 25.0 | 20.0 | 25.0 | 25.0 | |
| Band power, LDA | 27.0 | 22.1 | 27.8 | 23.1 | |
| CBraMod | 25.4 | 21.8 | 26.2 | 27.2 | +0.1 |
| LaBraM | 27.3 | 22.2 | 26.3 | 25.8 | +0.4 |
| REVE | 26.2 | 22.4 | 27.3 | 28.1 | +1.0 |

The plan asked for a gain of 2 points. No model reached it, so no model went to the new test. We did not train the weights
of these models further. Full training can give a different result.

## 5. The leak and pretrained models

![Leak](../../figures/phase3/leak.png)

In `bcic`, four repetitions follow each cue. The official split puts repetitions of one cue in the training set and in the
test set. All four decoders lose accuracy when the repetitions stay together. Two papers (CBraMod and CSBrain) report 41 to 60 % for this
data set and say that they use its given split. We did not repeat their training. Thus we cannot say how much of their scores comes from the leak.

We found no earlier report of this leak in a short search. That search is not sufficient to call it new.

## 6. What we did not do

The brief for this phase also asked for self-supervised training, domain-adversarial training, graph networks, meta-learning and
full training of large models. We did not do them. The old test sets were already used, and a large search on them would find a
good score by chance. The replay application did not change, because no better speech decoder exists.

## 7. Limits

- **Eye movement carries information in the movement data.** A decoder with only the eye channels scored 71.1 % on the selected
  pairs. When the audit removed the linear eye part, the approach kept 81.8 %. Eye movement is thus not a sufficient explanation
  of the mean. For person 5 it is: the score fell from 66.7 to 51.4 %.
- In the movement data, each arrow direction always goes with one movement. The data cannot separate the two fully.
- A score for imagined movement is not a score for speech.
- Nine people is a small group.
- All results come from recorded data. Nothing ran on a person or in real time.

## 8. Audit

A separate AI agent did an audit with its own scripts: `verification/phase3/audit.md`. It loaded the movement data from other files and
got the same labels and the same score. It destroyed all day 2 data, and no choice or parameter changed. Thus no day 2 data went into
the training. It also added the CSP and eye channel tests above. No human expert has examined this work.
