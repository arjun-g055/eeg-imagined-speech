# Phase 4 notes: pretraining without labels (ssl)

Research prototype. Not a medical device. All scores are exploratory (development people only).

## 1. Answer

**No, we have no evidence that pretraining helps.** The best single score was a mean kappa of +2.7 (`mae_wave`, frozen). Riemann has +2.0 and FBCSP
has +2.2. The same network **with random weights** has +2.5, +1.9 as the mean of 3 random networks. After fine-tuning, both pretrained encoders were
below the random network. A gain of a few points in kappa is too small for this test to find, so this is a null result, not a proof of no effect.

## 2. Method

**Data without labels.** `nm001812` (speech, 64 electrodes, 3.5 s windows) and the trials of other development people. We verified the size and
the SHA-256 of each recording before use. The first encoders used the 7 recordings that were complete at 14:07. `con_aug`, `con_cross` and
`mae_spec_15` used all 15. No held-back or sealed person is in the training data.

**Leak rule.** We divided the development people into two halves. The encoder for a person learned only from `nm001812` and from the other half.
Thus no encoder saw a person that it serves. `uv run python -m src.phase4.ssl check` proves this from the source list in each checkpoint. It also
shows that the features of a trial do not depend on the other trials. We did not use labels of other people. Thus the change of `task.others()`
(persons 5 and 9 of `ds_inner`) has no effect here.

**Encoder.** Transformer, 4 layers, width 128. One token is 0.31 s of one electrode. The electrode position is an input, so one model accepts all
channel sets. Sets with 128 electrodes keep 62. Each window has its own average reference and one scale.

| Encoder | Pretraining |
|---|---|
| `random` | None. The same network with random weights. This is the control |
| `mae_wave` | Hide 60 % of the electrodes on one side of the head. Predict their signal |
| `mae_spec` | The same, but predict the log spectrum |
| `mae_spec_15` | The same as `mae_spec`, with all 15 people of `nm001812`. A second, independent training |
| `con_aug` | Contrast. Two views of one window. The other windows come from many people |
| `con_hard` | The same, but the other windows are near in time in the same recording. Time and person cannot help |
| `con_cross` | Contrast. The two views come from different sessions, or are far apart in time, of one person |

All encoders had 3000 steps of 64 windows, but `con_aug` and `con_cross` had only 1500, because the GPU time ended. They also had more
people of `nm001812`. Thus a comparison of `con_hard` with `con_aug` is not exact.

**Decoders.** *Frozen*: shrinkage LDA on the tokens, mean over time. `chan` keeps the electrodes, `mean` is one vector for each trial. *Tuned*: all
weights and a new head learn for 10 fixed epochs, 32 electrodes. We fixed the settings before the
first score of each decoder, but we added `mae_spec_15` after we saw the score of `mae_spec`.

**Foundation model.** CBraMod: the last block and a new head learn for 15 epochs. The control has the same network with new random weights in all layers.

**Linear pretraining.** Principal axes of the band power of other people. `zca` whitens with these axes. `drop` removes the largest axes.

## 3. All configurations

Kappa x100. 0 is chance. Seed 0 if there is no other value.

| Experiment | Name | Settings | ds_inner | bcic | agu_trad | agu_game | coretto | araya_covert | Mean | Log loss |
|---|---|---|---|---|---|---|---|---|---|---|
| fd09df85c5 | ssl_spatial_whiten | ridge 0.1, use whiten | +1.6 | +2.7 | +4.3 | -2.6 | -1.0 | -0.2 | +0.81 | 2.76 |
| 7d06b15fe3 | ssl_spatial_whiten | ridge 0.5, use whiten | +1.6 | +2.7 | +4.3 | -2.6 | -1.0 | -0.2 | +0.81 | 2.76 |
| 2c2946bbcb | ssl_spatial_drop | drop 5, use drop | +0.9 | +2.7 | +4.2 | -3.3 | -0.0 | -0.3 | +0.68 | 2.71 |
| 047a0144db | ssl_frozen | encoder random, pool chan | +3.2 | +2.6 | +7.1 | -0.1 | +1.4 | +0.8 | +2.49 | 6.60 |
| 771a1d2906 | ssl_spatial_drop | drop 20, use drop | +1.6 | +2.6 | +0.3 | -1.5 | +0.3 | -0.7 | +0.41 | 2.60 |
| 72f1353486 | ssl_frozen | encoder random, pool mean | +4.0 | +1.0 | -0.1 | -0.6 | +0.8 | +0.9 | +1.01 | 1.46 |
| 0f58e5ae74 | ssl_frozen | encoder mae_spec, pool chan | +0.8 | +1.8 | +8.1 | -1.8 | +0.3 | +0.4 | +1.60 | 6.64 |
| 2db071174c | ssl_spatial_zca | ridge 0.1, use zca | +3.3 | +2.6 | +4.2 | -2.4 | -2.1 | -0.7 | +0.82 | 2.75 |
| cca1e0a733 | ssl_frozen | encoder mae_spec, pool mean | +2.1 | +1.6 | +5.6 | +0.7 | +2.0 | +1.2 | +2.21 | 1.66 |
| fcf478e1a5 | ssl_spatial_zca | ridge 0.5, use zca | +2.2 | +2.2 | +4.4 | -3.3 | -1.9 | -0.6 | +0.50 | 2.85 |
| 6d57191bc3 | ssl_tuned | augment True, channels 32, encoder mae_spec, epochs 10, lr 0.0001 | +3.9 | +1.3 | +4.0 | +2.5 | -0.5 | -3.0 | +1.36 | 1.00 |
| b1dd501320 | ssl_tuned | augment True, channels 32, encoder random, epochs 10, lr 0.0001 | +0.1 | +4.1 | +2.6 | +0.0 | +0.5 | +2.4 | +1.64 | 1.00 |
| 44bc15157a | ssl_frozen | encoder con_hard, pool chan | +1.1 | +2.0 | +5.3 | +1.0 | +0.1 | -1.2 | +1.38 | 6.65 |
| 0d9773a0f8 | ssl_frozen | encoder con_hard, pool mean | -0.3 | +1.5 | +1.7 | -3.6 | -0.0 | +2.2 | +0.24 | 1.95 |
| 4d180d7c0f | foundation_last_block | epochs 15, init pretrained, lr 0.0001, model cbramod | -0.2 | +1.1 | +1.8 | -0.3 | -0.4 |  | +0.40 | 1.06 |
| c21248faf2 | ssl_frozen | encoder mae_wave, pool chan | +2.7 | +2.3 | +7.1 | +1.2 | +1.3 | +1.4 | +2.66 | 6.54 |
| df9f47c0c7 | ssl_frozen | encoder mae_wave, pool mean | +5.5 | +1.5 | +4.3 | +2.1 | -1.3 | -1.3 | +1.79 | 2.06 |
| 21311781f9 | ssl_frozen | encoder random, pool chan, seeds 1, 2 | +1.5 | +2.4 | +6.2 | -0.7 | +0.7 | -0.5 | +1.62 | 6.67 |
| b49acbd240 | ssl_frozen | encoder random, pool mean, seeds 1, 2 | +4.0 | +0.5 | +1.4 | -1.0 | +0.7 | -1.4 | +0.69 | 1.44 |
| ec8a47cbd0 | ssl_frozen | encoder con_aug, pool chan | +1.0 | +1.3 | +4.9 | +1.5 | +0.9 | -2.0 | +1.26 | 6.71 |
| 8f247ea20e | ssl_frozen | encoder con_aug, pool mean | +0.4 | +2.0 | +1.1 | -1.0 | +1.2 | +2.8 | +1.09 | 2.06 |
| 6efa90cb0d | foundation_last_block | epochs 15, init random, lr 0.0001, model cbramod | -2.1 | +0.7 | +1.9 | +0.7 | +0.5 |  | +0.36 | 1.03 |
| a024387334 | ssl_frozen | encoder con_cross, pool chan | +2.1 | +2.2 | +3.8 | -1.1 | +0.8 | +0.7 | +1.39 | 6.71 |
| cdca9aadc5 | ssl_frozen | encoder con_cross, pool chan | +2.1 | +2.2 | +3.8 | -1.1 | +0.8 | +0.7 | +1.39 | 6.71 |
| af93a97e9a | ssl_frozen | encoder con_cross, pool mean | +1.1 | +1.7 | -0.3 | +3.1 | +0.6 | +1.2 | +1.24 | 2.22 |
| 09f04fa727 | ssl_frozen | encoder con_cross, pool mean | +1.1 | +1.7 | -0.3 | +3.1 | +0.6 | +1.2 | +1.24 | 2.22 |
| 7acaa3e227 | ssl_frozen | encoder mae_spec_15, pool chan | -0.6 | +1.4 | +8.1 | -1.7 | +1.1 | +0.5 | +1.47 | 6.65 |
| 32c55412b3 | ssl_frozen | encoder mae_spec_15, pool mean | +2.3 | +1.4 | +5.7 | +1.3 | +1.1 | +1.4 | +2.19 | 1.65 |
| c868d3b543 | ssl_tuned | augment True, channels 32, encoder mae_wave, epochs 10, lr 0.0001 | -0.5 | +1.8 | +4.7 | -1.1 | +0.3 | -1.5 | +0.63 | 1.00 |

`ssl_spatial_whiten` (fd09df85c5, 7d06b15fe3) is **not a test of whitening**. Our LDA scales each column, and this cancelled the gain. We found the
error because two different settings gave the same score. Read these two rows as "a rotation of band power". `zca` is the corrected version.
Experiment e8300a69d4 has 40 error rows: the checkpoint did not load. We corrected the loader and ran it again as 0f58e5ae74.

## 4. Does pretraining help? Comparison with the random network

Difference in kappa x100, mean of the sets. The random value for frozen decoders is the mean of 3 random networks. The test is a two-sided Wilcoxon
test over people, **without** correction. People of `agu_trad` and `agu_game` count two times, so the p values are approximate.

| Encoder | Decoder | Difference | Without agu_trad | People better | p |
|---|---|---|---|---|---|
| cbramod | last block tuned | +0.04 | +0.09 | 18 of 37 | 0.96 |
| con_aug | frozen, chan | -0.65 | -0.45 | 17 of 40 | 0.47 |
| con_aug | frozen, mean | +0.29 | +0.30 | 20 of 40 | 0.84 |
| con_cross | frozen, chan | -0.52 | -0.07 | 17 of 40 | 0.40 |
| con_cross | frozen, mean | +0.44 | +0.76 | 23 of 40 | 0.48 |
| con_hard | frozen, chan | -0.53 | -0.39 | 18 of 40 | 0.29 |
| con_hard | frozen, mean | -0.55 | -0.82 | 19 of 40 | 0.31 |
| mae_spec | frozen, chan | -0.32 | -0.69 | 16 of 40 | 0.50 |
| mae_spec | frozen, mean | +1.41 | +0.76 | 27 of 40 | 0.02 |
| mae_spec_15 | frozen, chan | -0.45 | -0.84 | 15 of 40 | 0.36 |
| mae_spec_15 | frozen, mean | +1.39 | +0.71 | 24 of 40 | 0.11 |
| mae_wave | frozen, chan | +0.74 | +0.78 | 25 of 40 | 0.23 |
| mae_wave | frozen, mean | +1.00 | +0.51 | 21 of 40 | 0.31 |
| mae_spec | tuned | -0.28 | -0.61 | 16 of 40 | 0.73 |
| mae_wave | tuned | -1.01 | -1.63 | 14 of 40 | 0.20 |

These are 15 tests. The smallest p is 0.02, and 0.25 after a Bonferroni correction. `mae_spec` with `mean` is the only hint. A second training
(`mae_spec_15`) gave almost the same difference. But it used the same trials for the score, so it shows only that the training is stable. Half of the
difference comes from `agu_trad` (section 5). The tuned `mae_spec` did not show the gain.

## 5. What failed, and the evidence

- **The pretraining tasks worked, but they do not teach words.** The masked losses fell to 0.56-0.65 (1 = no prediction). `con_hard` found the correct
  window in 34-36 % of the cases (chance 1.6 %). `con_cross` found it in only 6-7 %. The word scores did not follow.
- **Random networks are as good as phase 4 baselines.** The first random network gave +2.5 (`chan`). Two more gave a mean of +1.6. A score of +2 to +3
  is thus not evidence for pretraining.
- **`agu_trad` gives most of the `chan` scores.** It gives +4 to +8 for almost all encoders, also for the random ones. A control of another
  agent uses only the time of the trial (3b15ccfd25, 3c6536f737) and gives +10 to +13 in this set. Slow drift can thus explain these scores.
  We did not test this for our encoders.
- **Overfitting.** On the inner split, the training loss fell for 30 epochs (from 1.60 to 1.39 with `mae_spec`), but the validation loss was lowest near epochs 5
  to 10 (1.53) and then increased to 1.59. The validation accuracy stayed within 3 points of chance for both encoders.
- **CBraMod.** With pretrained weights it gave +0.4, and with random weights +0.4. The pretrained weights did not help (5 sets, 37 people).
- **The LDA on `chan` features is badly calibrated** (log loss 6.5 to 6.7, where 1 is chance). Do not use its probabilities in an ensemble
  without calibration.

## 6. Limits

- We did not run these: temporal contrast with near windows as positives (`con_near`), an encoder from `nm001812` only (`mae_spec_nm`), the last
  blocks of REVE and LaBraM, more adaptation on the training trials of a fold, and several seeds of the tuned models. The time ended.
- Pretraining was short (3 to 15 minutes for one encoder) and the network is small. A larger one can be different.
- Foundation models and our data: the model card of CBraMod names only the TUEG hospital corpus. The card of LaBraM names none of our sets. REVE used 92
  sets, and its card does not list them, so we **cannot exclude** an overlap. `bcic` is a benchmark in the REVE card (BCI2020-3).
- We ran on MPS, torch 2.16.0. Small differences from the CPU are possible.

## 7. Recommendation

We do not recommend an encoder as a finalist. If the lead wants one entry of this family to show the null result on held-back people, use
`ssl_frozen` with `{"encoder": "mae_spec_15", "pool": "mean"}`, and always with `{"encoder": "random", "pool": "mean"}` beside it. We chose it with the
development scores, so its +2.2 is too high. **`half()` in `ssl.py` finds a person in `DEV` only. For held-back people it stops with an error.** The lead must
first add a rule there. Both encoders are clean for held-back people, because neither saw them.

## 8. Files

`src/phase4/ssl.py`. Checkpoints: `checkpoints/phase4/ssl/<encoder>_h<half>.pt`. Loss curves: `results/phase4/curves/ssl_pretrain_*.csv` and
`ssl_finetune.csv` (inner split of the training data of fold 0, two people of each set; a diagnosis, not a score). 2-D representation (t-SNE without
labels, each person centred, people that the encoder never saw): `results/phase4/embedding_ssl.csv`.
