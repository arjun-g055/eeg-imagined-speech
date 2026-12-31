# Phase 4 notes: neural networks

> **Note after the audit.** These notes are from before the held-back and sealed steps. The audit found statements here that go too far. See
> `verification/phase4/audit.md`, section 6, and use `findings.md` for conclusions.

Research prototype. Not a medical device. Date: 2026-12-31. Code: `src/phase4/nets.py`. All runs used the CPU.

## Answer

**No network is better than FBCSP or Riemann on imagined words.** The switches for time, space, nuisance signals and other people
gave no gain that is larger than luck. The scores are +1 to +2 points of kappa. This is 1 to 2 % of the way from chance to perfect, and it has no
practical use. The same network finds spoken words and imagined movement, so the method works.

## Method

- One backbone: spatial filters, one band filter for each spatial filter, power, pooling over time, dropout, a linear layer. It is a
  trainable form of FBCSP. It has 2,000 to 7,000 weights.
- Scale and whitening come from fit rows only. Test trials are used only for prediction. No result is transductive.
- Early stopping uses one part of `task.inner()` (whole cue groups). The part changes with the outer fold.
- `araya_covert`: the five repetitions share all weights. The network averages their logits.
- We chose no whitening and log-variance pooling with the positive controls, not with imagined speech. The number of filters (32), the learning
  rate and the dropout are fixed values. We did not tune them.
- Learning curves: `results/phase4/curves/nets_*.csv`. Weights of seed 0: `checkpoints/phase4/nets/`.

## Positive controls (not imagined speech, not in the log)

Kappa x 100, one seed. Spoken words: `araya_overt`, people 1 to 3, the folds of the harness. Movement: four imagined movements, nine people,
training on day 1 and test on day 2.

| Configuration | Spoken | Movement |
|---|---|---|
| Reference: LDA (spoken, from the plan), FBCSP (movement) | +25.9 | +40.4 |
| log-variance, no whitening (`logvar`, the default) | +37.1 | +51.7 |
| `adv_time` | +36.5 | +51.6 |
| `multiscale` | +38.1 | +46.9 |
| log-variance, with whitening | +19.8 | +55.6 |
| with whitening: random start of the band filters | +29.0 | +53.2 |
| with whitening: 60 epochs, no early stopping | +21.5 | +56.2 |
| with whitening: `segments` | +7.8 | +33.2 |
| with whitening: `segments_shift` | +12.1 | +41.9 |
| with whitening: `template` | +10.9 | +37.9 |
| graph network on band power (`gcn`) | +13.6 | +26.8 |

- Pooling without a fixed onset is better than fixed segments (+22 on movement). A random time shift gives back a part of this loss (+9).
- Person 1 is at chance in the spoken task with nearly all networks. Muscles can help in the spoken task.
- These runs had 150 epochs at most, except `adv_time` and `multiscale` (100, as in the table below).

## All configurations on imagined words

Kappa x 100, mean of the people in each set. 0 is chance. `–`: not run. `Mean` is the mean of the sets that we ran.
The parameters are the `CONFIGS` entry of the same name.

| Configuration | Experiment ids | ds_inner | bcic | agu_trad | agu_game | coretto | araya_covert | Mean | Mean of each seed |
|---|---|---|---|---|---|---|---|---|---|
| `adv_time` | 2bc545a07e | +2.4 | +0.5 | +5.7 | +2.2 | +1.1 | -0.3 | +1.93 | 1.9 |
| `adv_session` | f1c7fe738b | +2.1 | +0.5 | +5.7 | +2.2 | +1.1 | -0.3 | +1.89 | 1.9 |
| `multiscale` | 530a42c0b9, 85f57b3e9a | +1.9 | +2.0 | +4.3 | -0.5 | +0.2 | +3.0 | +1.81 | 2.7, 1.4, 1.3 |
| `graph` | 9269f398f0 | +3.7 | +0.4 | +3.6 | +2.6 | +1.7 | -1.3 | +1.79 | 1.8 |
| `chandrop` | 41f8af0a03 | +2.0 | +1.0 | +7.1 | +2.1 | -0.3 | -2.6 | +1.55 | 1.5 |
| `segments` | 943802c07e | +3.1 | +1.8 | +3.8 | +0.6 | -0.8 | +0.7 | +1.53 | 1.5 |
| `segments_shift` | 91cd760db5 | +1.4 | +2.6 | +1.9 | +1.9 | +0.3 | +0.3 | +1.43 | 1.4 |
| `pretrain` | 8df1975fc8 | +0.0 | +3.2 | – | – | +0.4 | +2.0 | +1.42 | 1.4 |
| `shallow` | 7bdd01a984 | – | – | +5.6 | -1.0 | -0.9 | – | +1.23 | 1.2 |
| `attention` | 9d76f34450 | +0.9 | +0.9 | +4.6 | -0.6 | +1.7 | -0.2 | +1.20 | 1.2 |
| `warp` | e74fe89c3a | +0.2 | +2.4 | +3.1 | +1.8 | -1.4 | +1.0 | +1.18 | 1.2 |
| `logvar` | e2c2db639f, b9d95c7305 | +1.9 | +1.4 | +3.2 | +1.1 | +0.6 | -1.3 | +1.15 | 1.5, 0.6, 1.3 |
| `template` | c204540f3d | +0.5 | +1.0 | +2.9 | +2.9 | -1.2 | +0.1 | +1.03 | 1.0 |
| `max` | 10d8b1f348 | +0.9 | +1.9 | +3.5 | -1.5 | +0.3 | -0.0 | +0.84 | 0.8 |
| `gcn` | fb18a82c39 | +1.5 | +2.4 | +0.4 | +1.2 | +0.2 | -1.0 | +0.79 | 0.8 |
| `eegnet` | 7478a81f28 | +1.9 | – | -1.5 | +1.7 | +0.4 | – | +0.61 | 0.6 |
| `pretrain_align` | de4d0d3228 | +1.2 | +1.0 | – | – | -0.9 | -0.6 | +0.19 | 0.2 |
| `adv_artifact` | 3a08326d2d | +1.0 | – | – | – | – | -1.1 | -0.05 | -0.1 |
| `aux_artifact` | a348bd1003 | -0.2 | – | – | – | – | +0.0 | -0.09 | -0.1 |
| `pretrain_adv` | c0c8f1b906 | +0.0 | +1.4 | – | – | -1.3 | -4.6 | -1.12 | -1.1 |
| Control: `multiscale` with mixed training words | 0cadaa5845, 3d9228ca6b | -0.7 | +0.5 | -0.9 | -1.6 | +1.1 | -0.3 | -0.30 | 1.0, -1.2, -0.6 |

References with the same people: FBCSP +2.17, Riemann +2.04, random predictions −0.61.

- `adv_session` is the same as `adv_time` in all sets except `ds_inner`.
- Whitening alone, four networks averaged (`bag4`), the fixed graph, the electrode gate, random start and fixed epochs were not scored on imagined
  words. Time was short. `eegnet` and `shallow` skip the sets where they are too slow. We stopped one earlier `eegnet` run and one `chandrop` run before they had a score.
- Before the screen, a speed test printed the accuracy of person 1 in `ds_inner`, `bcic` and `agu_trad` after 10 epochs (three networks, outside the
  log). We did not use these values for a choice.
- We did not write a soft-DTW layer. `template` (sum over all onsets) and `warp` (one learned shift for each trial) answer the same question.

## Evidence: no gain over the references, and at most a very small signal

1. **The scores are only slightly above the control with mixed training words.** The control gives −0.3 (three seeds: +1.0, −1.2, −0.6). `multiscale`,
   `logvar` and `adv_time` are 2.1, 1.4 and 2.2 points higher (two-sided Wilcoxon over 40 people, p = 0.03, 0.02 and 0.01, no correction for the
   number of tests, and we selected two of them for their score). Without `agu_trad` (see the warning below) the differences are 1.5, 0.9 and 1.4 points,
   and p = 0.13, 0.11 and 0.18. This is a hint at most.
2. **The validation loss never beats a guess without information.** At the best epoch the mean validation loss is 0.02 to 0.08 above ln(number of
   words) in all sets for the backbone. Then it increases, while the training loss decreases. This is fitting of noise.
3. **The best screen result did not repeat.** `multiscale` had +2.7 with seed 0, and +1.4 and +1.3 with two new seeds.
4. **The networks are not better than the references.** `multiscale` (three seeds) minus Riemann: −0.2. Minus FBCSP: −0.4. Two-sided Wilcoxon
   test over 40 people: p = 0.91 and p = 0.68.

## Warning for all methods: `agu_trad`

The word order in `agu_trad` gives information without EEG. We guessed each word from the words of the nearest training trials in time
(exponential weight, width 3 to 20 trials). This gives kappa **+10 to +13, above 0 in 8 of 8 people**. All people have the same word order, so this is
one accident that repeats eight times. A decoder that follows slow drift can use it. The positive `agu_trad` values of most methods
(+2 to +7) are thus not evidence of speech. We did not prove that a decoder uses this path. In the other sets the same guess gives +0.5 (`ds_inner`) or values below 0 (−2 to −11).
Without `agu_trad` the means are: FBCSP +1.7, Riemann +1.7, `multiscale` +1.3, `adv_time` +1.2, `logvar` +0.7.
This check has no EEG and is not in the log. Script: `data/tmp/nets/timeonly.py`.

## What failed, and why

| Idea | Result | Evidence |
|---|---|---|
| Fixed segments | Fits noise fastest | Training loss goes to 0.06 to 0.2. Best epoch is 0 to 5 |
| Unknown onset (attention, max, template, shift) | No gain | `logvar` (+22) and `template` (+5) are better than `segments` on movement. On imagined words there is no difference. `attention`, `max` and `warp` had no positive control |
| Graph on electrode distance | No gain | In the backbone it is only a smoothness rule for the spatial filters. The separate graph network is weaker in both controls |
| Adversary for time and session | No gain | Linear probe on the features, `ds_inner`: time 0.30 to 0.21 (chance 0.25), session 0.59 to 0.50 (chance 0.50). `araya_covert`: time 0.54 to 0.45 only. There was little nuisance information to remove in `ds_inner`. Strength 1.0 was not better |
| Adversary or auxiliary loss for eye and muscle signals | No gain | The features of the plain network do not predict the eye or muscle amplitude (R2 0.02 and −0.30). The auxiliary loss puts it there (R2 0.24 and 0.27) without help for the words |
| Training on other people, personal layer | No gain | Mean +1.4 against +0.7 for the backbone in the same four sets and seed. With alignment +0.2, with a person adversary −1.1 |

The probe uses random folds of the training rows. It is a diagnostic, not a score of words.
For `araya_covert` the training on other people also used spoken and whispered trials of people 1 to 3. We compared the word order of
all runs: no pair of runs shares its order (equal labels at the same position: 40 % at most).
In `ds_inner` the harness left out the labels of the person with the same word order (amendment 2). All our runs with
other people started after that correction, so no result of this file is leaked.

## Recommendation

We do not recommend a network as a finalist on merit. If the lead wants one network from a different family, use `multiscale`, with averaged seeds:

`experiment("net_multiscale", "nets", fit_predict, {"kernels": [17, 33, 65, 97], "tag": "multiscale"}, seeds=(0, 1, 2))`

The second choice is `{"adv": {"time": 0.3}, "tag": "adv_time"}` (one seed only).
Expect a score near chance.
