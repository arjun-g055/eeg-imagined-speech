# Phase 4 notes: pretraining without labels (ssl)

Research prototype. Not a medical device. All scores are exploratory (development people only).

## 1. Answer

@ANSWER@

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

All encoders had 3000 steps of 64 windows, but `con_aug` and `con_cross` had only 1500, because the GPU time ended. Thus a comparison of `con_hard`
with `con_aug` is not exact.

**Decoders.** *Frozen*: shrinkage LDA on the tokens, mean over time. `chan` keeps the electrodes, `mean` is one vector for each trial. *Tuned*: all
weights and a new head learn for 10 fixed epochs, 32 electrodes. We fixed all settings before the first score.

**Foundation model.** CBraMod: the last block and a new head learn for 15 epochs. The control has the same network with new random weights in all layers.

**Linear pretraining.** Principal axes of the band power of other people. `zca` whitens with these axes. `drop` removes the largest axes.

## 3. All configurations

Kappa x100. 0 is chance. Seed 0 if there is no other value.

@TABLE@

`ssl_spatial_whiten` (fd09df85c5, 7d06b15fe3) is **not a test of whitening**. Our LDA scales each column, and this cancelled the gain. We found the
error because two different settings gave the same score. Read these two rows as "a rotation of band power". `zca` is the corrected version.
Experiment e8300a69d4 has 40 error rows: the checkpoint did not load. We corrected the loader and ran it again as 0f58e5ae74.

## 4. Does pretraining help? Comparison with the random network

Difference in kappa x100, mean of the sets. The random value for frozen decoders is the mean of 3 random networks. The test is a two-sided Wilcoxon
test over people, **without** correction. People of `agu_trad` and `agu_game` count two times, so the p values are approximate.

@PAIRS@

## 5. What failed, and the evidence

- **The pretraining tasks worked, but they do not teach words.** The masked losses fell to 0.56-0.65 (1 = no prediction). `con_hard` found the correct
  window in 34-36 % of the cases (chance 1.6 %). `con_cross` found it in only 5-6 %. The word scores did not follow.
- **Random networks are as good as phase 4 baselines.** The first random network gave +2.5 (`chan`). Two more gave a mean of +1.6. A score of +2 to +3
  is thus not evidence for pretraining.
- **`agu_trad` gives most of the `chan` scores.** It gives +4 to +8 for almost all encoders, also for the random ones. A control of another
  agent uses only the time of the trial (3b15ccfd25, 3c6536f737) and gives +10 to +13 in this set. Slow drift can thus explain these scores.
  We did not test this for our encoders.
- **Overfitting.** @CURVES@
- **CBraMod.** @CBRAMOD@
- **The LDA on `chan` features is badly calibrated** (log loss 6.5 to 6.7, where 1 is chance). Do not use its probabilities in an ensemble
  without calibration.

## 6. Limits

- We did not run these: temporal contrast with near windows as positives (`con_near`), an encoder from `nm001812` only (`mae_spec_nm`), the last
  blocks of REVE and LaBraM, more adaptation on the training trials of a fold, and several seeds of the tuned models. The time ended.
- Pretraining was short (3 to 10 minutes for one encoder) and the network is small. A larger one can be different.
- Foundation models and our data: the model card of CBraMod names only the TUEG hospital corpus. The card of LaBraM names none of our sets. REVE used 92
  sets, and its card does not list them, so we **cannot exclude** an overlap. `bcic` is a benchmark in the REVE card (BCI2020-3).
- We ran on MPS, torch 2.16.0. Small differences from the CPU are possible.

## 7. Recommendation

@RECO@

## 8. Files

`src/phase4/ssl.py`. Checkpoints: `checkpoints/phase4/ssl/<encoder>_h<half>.pt`. Loss curves: `results/phase4/curves/ssl_pretrain_*.csv` and
`ssl_finetune.csv` (inner split of the training data of fold 0, two people of each set; a diagnosis, not a score). 2-D representation (t-SNE without
labels, each person centred, people that the encoder never saw): `results/phase4/embedding_ssl.csv`.
