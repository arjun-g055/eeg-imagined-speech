# Phase 4 notes: signal features (neuro)

> **Note after the audit.** These notes are from before the held-back and sealed steps. The audit found statements here that go too far. See
> `verification/phase4/audit.md`, section 6, and use `findings.md` for conclusions.

Research prototype. Not a medical device. All scores are exploratory (development people only).

## 1. Hypotheses

We wrote this section on 2026-12-31 14:05, before the first score of this area. These are hypotheses, not facts.

| No. | Hypothesis | Source that we opened | Test |
|---|---|---|---|
| H1 | Theta and low-beta power carry more word information than gamma power. | Proix 2022 [1]: electrodes in the brain, imagined speech, Fisher distance theta 0.45, low beta 0.40, low gamma 0.41, high frequency 0.40 | Band power, one band at a time |
| H2 | The coupling of theta or low-beta phase to a faster amplitude carries information. | Proix 2022 [1]: best coupling was low beta to 80-150 Hz. Our data stop at 45 Hz, so we test only up to 45 Hz | Phase-amplitude coupling for each electrode |
| H3 | Short windows are better than one long window. | eNeuro 2025 [2]: effects of the content of an inner syllable at 6-10 Hz (50-300 ms, near Cz), 5-7 Hz (350-600 ms, near F2) and 40-65 Hz (170-220 ms). It compares groups of trials. It does not decode | Time-resolved band power |
| H4 | The slow amplitude (0.5-8 Hz) in time carries information. | eNeuro 2025 [2]: N1 and P2 amplitudes change with the content of the inner syllable. A sound was present there, so the effect can be absent here | Slow potentials, xDAWN covariance |
| H5 | Connectivity and phase do not beat band power. | Adeika 2026 [3]: phase, connectivity and coupling, 54 tests, none above chance after correction. Against this: [4] reports that theta synchrony changes between speech modes (10 people, no word decoding) | Coherence, imaginary coherence, phase locking |
| H6 | Data of other people do not help, also after alignment. | Adeika 2026 [3]: 18 alignment tests, none above chance after correction | Re-centred transfer |
| H7 | Time in the session is a shortcut in sets with blocks. | Tates 2026 [5]: competition data were above chance in the rest period after the imagery. Xu 2024 [6]: labels can be decoded from watermelons when one block is on both sides of the split | Decoder with trial time only; removal of drift |
| H8 | A tangent-space decoder with strong shrinkage is as good as larger models, but it can use muscle activity at the edge of the cap above 30 Hz. | Tates 2026 [5]: largest weights at the frontal and temporal edge; score of the competition data fell below 40 Hz | Tangent space with and without gamma; region tables |

Sources: [1] Proix et al., Nat Commun 13:48, PMC8748882. [2] eNeuro 12(2) ENEURO.0297-24.2025, PMC11810546. [3] Adeika and Osuagwu, arXiv 2610.20954.
[4] arXiv 2511.07918. [5] Tates et al., University of Essex repository 43678. [6] Xu et al., arXiv 2405.17024.
We read [1], [2] and [4] through an extraction tool, and only the abstract and parts of [3], [5] and [6].

## 2. Method

- `src/phase4/neuro.py` has all features and decoders. Run `uv run python -m src.phase4.neuro cache`, then a stage name.
- Each cached feature comes from one trial alone and uses no label. All steps that learn from more than one trial use the training folds only.
  `neuro check` tests this for four families: a change of the test trials does not change the training features.
- Classifier `l2`: logistic regression with a ridge penalty. The inner folds select the penalty with the log loss.
- The decoders have no random step (except stability selection and shuffled labels), so more seeds do not change the result.
- p values (`neuro null`): we exchange the labels of whole cue groups inside each test fold of the saved predictions, 2000 times.
  People with the same word order get the same permutation. `p_search` compares with the best of all six-set configurations of this area
  in each permutation, so it includes our search. It does not include the search of the other two agents.
- These p values are about these people. They do not show that the effect generalises to other people.

## 3. Shortcuts: decoders without EEG

Mean kappa x100. Chance is 0.

| Decoder | ds_inner | bcic | agu_trad | agu_game | coretto | araya_covert | Experiment |
|---|---|---|---|---|---|---|---|
| Vote of the nearest trials in time (width 3) | -0.1 | -2.9 | **+13.3** | -6.7 | -4.8 | -10.7 | 3b15ccfd25 |
| The same, width 20 | +0.1 | -3.0 | **+10.0** | -3.3 | -5.4 | -6.9 | 3c6536f737 |
| Trial time, waves and blocks | +0.6 | -3.5 | **+6.7** | -2.2 | -4.6 | -5.8 | cb54f0b401 |
| Training labels of the neighbour trials | -1.2 | +0.9 | -2.2 | **+14.4** | **+3.3** | **+7.0** | de00cc6354 |
| Word of other people at the same trial number | **+17.3** | -0.2 | blocked | blocked | -0.8 | -3.9 | bcab671041 |

- `agu_trad`: trial time alone is better than all our EEG decoders. An EEG score in this set can come from slow drift. All 8 people had one word
  order, so the time decoder gives one value and not 8 independent values.
- `coretto`, `bcic`, `araya_covert`: trial time alone is **below** 0. The split puts consecutive trials of a word in the test fold, so the training
  trials near a test trial have other words. Slow drift can thus make an EEG score too low in these sets.
- The neighbour labels are a property of the word order. EEG can use them only if a trial contains activity of the trial before it.
- `ds_inner`: people 5 and 9 had the same word order in all sessions (kappa +43 without EEG). The lead changed the harness.
- The electrodes of `araya_covert` are a dense patch on the **left** side of the head. This set gives no information on the right side.

## 4. All configurations

Mean kappa x100 of the development people. `mean` is the mean of the sets in the row. `w/o trad` is the mean without `agu_trad`. SD of the mean by
luck: about 0.7. Log loss: 1 is a uniform guess, less than 1 is better.

| Experiment | Name | Parameters | ds_inner | bcic | agu_trad | agu_game | coretto | araya_covert | mean | w/o trad | p_search | Log loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e0fb965c97 | riemann16 | [[riemann, {k: 16}]] | +7.0 | +2.2 | +4.7 | +5.0 | +0.4 | +3.9 | +3.85 | +3.67 | <0.001 | 1.01 |
| 67baf0b6d8 | riemann_coh_xdawn | [[riemann, {k: 16}], [conn, {measure: coh}], [xdawn, {}]], join: mean | +4.7 | +4.3 | +4.7 | +2.8 | -0.7 | +7.2 | +3.85 | +3.67 | <0.001 | 1.00 |
| 09a1f2f246 | riemann16 | clf: svm, [[riemann, {k: 16}]] | +6.8 | +2.8 | +5.6 | +4.9 | +1.2 | +1.8 | +3.84 | +3.50 | <0.001 | 1.00 |
| ec3e21050f | riemann16_without | [[riemann, {[delta, theta, alpha, low_beta, gamma], k: 16}]] | +5.0 | +1.9 | +5.7 | +3.8 | +0.7 | +4.7 | +3.62 | +3.20 | <0.001 | 1.00 |
| 4581659182 | riemann16_without | [[riemann, {[delta, theta, alpha, high_beta, gamma], k: 16}]] | +5.0 | +2.1 | +5.1 | +3.8 | +0.6 | +4.8 | +3.56 | +3.25 | <0.001 | 1.01 |
| 2449a50d2f | riemann16_without | [[riemann, {[theta, alpha, low_beta, high_beta, gamma], k: 16}]] | +6.6 | +2.2 | +3.5 | +3.3 | +1.4 | +3.8 | +3.47 | +3.47 | <0.001 | 1.01 |
| f82a3546d8 | riemann16_without | [[riemann, {[delta, theta, alpha, low_beta, high_beta], k: 16}]] | +4.3 | +2.1 | +4.3 | +4.0 | +1.0 | +5.1 | +3.47 | +3.30 | <0.001 | 1.00 |
| 2a5af02341 | riemann16_places | [[riemann, {k: 16, [all other regions]}]] | +8.3 | +3.0 | +3.6 | +4.7 | +0.4 | +0.6 | +3.43 | +3.40 | <0.001 | 1.00 |
| 4507036e9b | riemann16_without | [[riemann, {[delta, theta, low_beta, high_beta, gamma], k: 16}]] | +4.1 | +2.5 | +4.9 | +4.7 | -0.3 | +4.0 | +3.31 | +3.00 | 0.001 | 1.01 |
| 718899f49f | riemann16 | [[riemann, {centre: session, k: 16}]] | +6.6 | +2.4 | +4.7 | +5.0 | +0.4 | +0.8 | +3.30 | +3.02 | 0.001 | 1.01 |
| 6fcd38e168 | riemann16_drift | [[riemann, {drift: 10, k: 16}]] | +5.3 | +3.2 | +1.5 | +2.2 | +2.6 | +4.6 | +3.25 | +3.59 | 0.001 | 1.00 |
| 052fc54bb2 | riemann16_drift | [[riemann, {drift: 40, k: 16}]] | +7.5 | +2.5 | +4.2 | +2.5 | +1.3 | +0.4 | +3.06 | +2.84 | 0.002 | 1.00 |
| 066f1e5deb | riemann16_without | [[riemann, {[delta, alpha, low_beta, high_beta, gamma], k: 16}]] | +8.3 | +3.0 | +2.6 | +2.2 | -0.9 | +2.9 | +3.04 | +3.12 | 0.002 | 1.00 |
| 5ad1aa89ec | all_families | 7 families, join: stack | +4.0 | +2.3 | +2.2 | +4.0 | +0.2 | +4.7 | +2.92 | +3.06 | 0.002 | 1.00 |
| 1e1d16ff5e | riemann_sizes | [[riemann, {k: 8}], [riemann, {k: 16}], [riemann, {k: 32}]], join: mean | +4.1 | +2.0 | +2.5 | +3.9 | +0.4 | +4.7 | +2.92 | +3.01 | 0.002 | 1.00 |
| 32ca389a0f | conn | [[conn, {measure: coh}]] | +5.7 | +2.3 | +5.4 | +0.8 | +0.6 | +2.5 | +2.89 | +2.38 | 0.002 | 1.00 |
| 69e47b57c3 | riemann32 | [[riemann, {k: 32}]] | +4.8 | +3.2 | +4.3 | +3.1 | +0.4 | +1.0 | +2.79 | +2.49 | 0.002 | 1.00 |
| 4ca2df4cd6 | all_families | 7 families, join: mean | +4.3 | +2.3 | +2.8 | +2.8 | +0.3 | +4.2 | +2.78 | +2.78 | 0.002 | 1.00 |
| 1e56f449d9 | riemann8 | [[riemann, {k: 8}]] | +4.9 | +1.6 | +4.2 | +2.1 | +0.4 | +3.2 | +2.72 | +2.43 | 0.003 | 1.00 |
| 6f1d45bd06 | mdm | k: 16 | +5.2 | +2.3 | +3.9 | +2.1 | -0.4 | +2.2 | +2.55 | +2.28 | 0.009 | 1.01 |
| 074d30b0d3 | riemann16 | clf: lda, [[riemann, {k: 16}]] | +3.3 | +0.5 | +4.3 | +2.8 | +1.4 | +2.6 | +2.50 | +2.13 | 0.013 | 4.42 |
| 2f561bffb9 | riemann16_band | [[riemann, {[theta], k: 16}]] | +0.4 | -1.0 | +5.7 | +4.7 | +0.2 | +4.3 | +2.39 | +1.73 | 0.020 | 1.00 |
| bfc458fb20 | power_drift | [[power, {drift: 40}]] | +4.8 | +1.9 | +6.4 | +0.8 | -0.7 | +0.4 | +2.26 | +1.44 | 0.032 | 1.00 |
| fc87847b49 | riemann_sizes | [[riemann, {k: 8}], [riemann, {k: 16}], [riemann, {k: 32}]], join: pick | +4.6 | +0.9 | +3.1 | +4.4 | +0.4 | +0.1 | +2.25 | +2.09 | 0.033 | 1.01 |
| 486d3a148f | tfr_region | clf: lda, [[tfr, {space: region}]] | +0.3 | +1.8 | +3.6 | +1.9 | -0.4 | +5.7 | +2.17 | +1.88 | 0.046 | 4.71 |
| 5b088366cd | conn | [[conn, {measure: icoh}]] | +1.9 | +1.4 | +5.7 | +0.8 | +0.8 | +1.9 | +2.11 | +1.39 | 0.060 | 1.00 |
| a98c5a4a23 | tfr_region_drift | [[tfr, {drift: 40, space: region}]] | +5.0 | +2.1 | +3.8 | -1.4 | -2.7 | +5.4 | +2.04 | +1.70 | 0.079 | 1.00 |
| a38b834359 | tfr_region_drift | [[tfr, {drift: 10, space: region}]] | +3.6 | +3.7 | +0.4 | +0.3 | -1.5 | +5.3 | +1.97 | +2.28 | 0.111 | 1.00 |
| 660bca2844 | conn | [[conn, {measure: wpli}]] | +0.7 | +2.2 | +4.0 | +2.8 | -0.1 | +1.5 | +1.85 | +1.42 | 0.164 | 1.00 |
| 5661ffcaba | tfr_region | [[tfr, {space: region}]] | +3.9 | +2.7 | +5.0 | -1.2 | -2.9 | +3.2 | +1.77 | +1.12 | 0.216 | 1.00 |
| 36a7ebd3cf | riemann16_stable | [[riemann, {k: 16}]], stable: true | +1.8 | +3.0 | +3.9 | +3.2 | +0.5 | -1.8 | +1.76 | +1.33 | 0.232 | 1.00 |
| 2f38e9438a | power | [[power, {}]] | +4.6 | +1.3 | +3.8 | +1.2 | -1.4 | +0.6 | +1.66 | +1.25 | 0.300 | 1.00 |
| 3ffc4ca854 | xdawn | [[xdawn, {}]] | -1.1 | +4.4 | +1.7 | +0.0 | -0.6 | +5.6 | +1.64 | +1.64 | 0.312 | 1.00 |
| 90299cfdac | power | clf: lda, [[power, {}]] | +2.1 | +1.7 | +3.1 | -0.1 | -0.1 | +3.2 | +1.63 | +1.35 | 0.323 | 3.40 |
| 5a04eea1f3 | tfr_stable | [[tfr, {}]], stable: true | +4.3 | +3.0 | +2.5 | -2.1 | -0.2 | +2.0 | +1.58 | +1.40 | 0.371 | 1.00 |
| 798c032edf | power | clf: svm, [[power, {}]] | +3.1 | +1.1 | +4.6 | -1.4 | +0.6 | +1.0 | +1.51 | +0.90 | 0.437 | 1.00 |
| ddcff870e0 | slow | [[slow, {}]] | -1.3 | +1.5 | -1.1 | +1.7 | +1.1 | +6.5 | +1.41 | +1.92 | 0.533 | 1.00 |
| 598c076460 | all_families | 7 families, join: early | -1.7 | +3.1 | +5.6 | +0.7 | -1.9 | +2.6 | +1.40 | +0.57 | 0.542 | 1.00 |
| 1f3b6f749a | power_drift | [[power, {drift: 10}]] | +3.1 | +2.3 | +1.0 | +0.8 | +0.2 | +0.9 | +1.38 | +1.46 | 0.574 | 1.00 |
| 1c3e55c957 | tfr | [[tfr, {}]] | +3.4 | +3.1 | +3.6 | -2.6 | -2.7 | +3.4 | +1.37 | +0.92 | 0.586 | 1.00 |
| d4937a1cc8 | riemann16_band | [[riemann, {[low_beta], k: 16}]] | +2.5 | +3.0 | +1.4 | +2.5 | -0.7 | -0.6 | +1.34 | +1.34 | 0.607 | 1.01 |
| 4a4601fba2 | conn | [[conn, {measure: plv}]] | +4.7 | +3.0 | +3.2 | -0.8 | -0.9 | -1.3 | +1.31 | +0.94 | 0.633 | 1.00 |
| 1c6a64d9ce | riemann16_band | [[riemann, {[high_beta], k: 16}]] | +4.9 | +2.1 | -1.9 | +2.5 | -1.0 | +1.1 | +1.28 | +1.92 | 0.666 | 1.00 |
| 890a981caf | power_band | [[power, {[gamma]}]] | +2.3 | +3.6 | +2.2 | +0.4 | -0.2 | -1.0 | +1.21 | +1.01 | 0.723 | 1.00 |
| 13c643abfa | power_band | [[power, {[high_beta]}]] | +1.0 | +0.5 | +0.4 | +2.2 | +0.7 | +2.3 | +1.20 | +1.36 | 0.732 | 1.00 |
| 57bb8a3d13 | phase | [[phase, {}]] | -1.1 | +1.1 | -1.2 | +5.0 | +0.3 | +2.3 | +1.07 | +1.54 | 0.840 | 1.00 |
| 8acb6e5d19 | riemann16_band | [[riemann, {[delta], k: 16}]] | +0.0 | +2.0 | +3.6 | -1.0 | -0.3 | +1.7 | +1.02 | +0.50 | 0.874 | 1.00 |
| 54fbbce103 | riemann16_band | [[riemann, {[alpha], k: 16}]] | +4.3 | -0.3 | +0.7 | +0.4 | -0.2 | +1.0 | +0.99 | +1.05 | 0.894 | 1.00 |
| 91346538d5 | power_band | [[power, {[alpha]}]] | +2.4 | -1.3 | +1.5 | +0.6 | +1.0 | -0.1 | +0.67 | +0.50 | 0.985 | 1.00 |
| 561caaaaab | power_band | [[power, {[delta]}]] | -0.5 | +0.6 | +3.5 | +1.8 | -0.6 | -1.3 | +0.58 | +0.01 | 0.993 | 1.00 |
| a2b9475ba9 | power | clf: l1, [[power, {}]] | -0.3 | +1.9 | +1.4 | +0.0 | -1.3 | +0.9 | +0.43 | +0.24 | 0.998 | 1.00 |
| 42fc4b9bad | power_band | [[power, {[low_beta]}]] | +1.7 | +0.8 | -1.4 | -2.8 | +1.5 | +2.3 | +0.35 | +0.70 | 0.999 | 1.00 |
| 4cd55e1dcf | power | clf: enet, [[power, {}]] | +0.9 | +0.6 | -0.1 | +0.0 | -0.2 | +0.5 | +0.27 | +0.36 | 1.000 | 1.00 |
| 9b7006c90d | riemann16_band | [[riemann, {[gamma], k: 16}]] | +2.3 | +2.5 | +0.3 | -3.1 | -2.7 | +2.1 | +0.22 | +0.21 | 1.000 | 1.00 |
| 95d0558d8c | subset | model: riemann | +1.0 | -0.6 | +2.4 | -1.8 | -0.3 | +0.4 | +0.18 | -0.26 | 1.000 | 1.98 |
| 5649d0b943 | power_band | [[power, {[theta]}]] | +0.2 | +0.4 | +1.0 | -0.3 | -1.3 | +0.9 | +0.14 | -0.03 | 1.000 | 1.00 |
| ac37ccd819 | tfr_pca | clf: lda, [[tfr, {pca: 30}]] | -1.4 | +1.8 | +0.3 | +0.7 | -2.9 | +2.2 | +0.10 | +0.07 | 1.000 | 1.12 |
| c94c7d2b73 | riemann_coh_xdawn_shuffled | [[riemann, {k: 16}], [conn, {measure: coh}], [xdawn, {}]], join: mean, shuffle: true | -1.8 | -0.2 | -0.6 | +1.2 | +0.5 | +1.1 | +0.06 | +0.18 |  | 1.00 |
| 35c41f1dd8 | pac | [[pac, {}]] | +2.3 | -1.0 | +0.8 | +0.3 | -0.8 | -1.4 | +0.04 | -0.12 | 1.000 | 1.00 |
| 019656bd07 | riemann16_shuffled | [[riemann, {k: 16}]], shuffle: true | +0.5 | -1.0 | -2.2 | +0.3 | +0.6 | -0.1 | -0.31 | +0.08 |  | 1.00 |
| 3c1a2660a3 | subset | - | -2.8 | +0.7 | +4.7 | +0.6 | -0.2 | -5.3 | -0.40 | -1.42 | 1.000 | 3.39 |
| e7c5fcbfce | repetitions | - |  |  |  |  |  | +4.3 | +4.29 | +4.29 |  | 1.00 |
| 5894988671 | riemann16_places | [[riemann, {k: 16, [prefrontal and temporal]}]] | +4.4 | +2.3 | +5.7 | +2.1 |  | +1.1 | +3.13 | +2.49 |  | 1.00 |
| 4a0f2fb5ef | transfer | k: 12, weights: [0, 0.3, 1.0] | +2.7 | +1.5 |  |  | +0.5 | +3.6 | +2.08 | +2.08 |  | 1.00 |
| 790f99aaa9 | phase | [[phase, {}]] |  |  | -1.2 | +5.0 | +0.3 |  | +1.36 | +2.66 |  | 1.00 |
| 366a1e197c | riemann16_live@emg | [[riemann, {k: 16}]], live: true | +2.1 |  |  |  |  | +0.2 | +1.12 | +1.12 |  | 1.00 |
| 2c7a1748a1 | riemann16_live@pre | [[riemann, {k: 16}]], live: true | -1.4 |  | +0.4 | +0.7 |  | +2.2 | +0.50 | +0.52 |  | 1.01 |
| 56fd23e884 | riemann16_live@eog | [[riemann, {k: 16}]], live: true | +2.1 |  |  |  |  | -1.8 | +0.12 | +0.12 |  | 1.00 |
| f87f005f61 | transfer | k: 12, weights: [-1.0] | -0.8 | +0.2 |  |  | +0.1 | -2.3 | -0.68 | -0.68 |  | 1.00 |

Failed runs that stay in the log: the first `phase` run (wrong index in our code, 3 sets), and `time_only` for person 3 of `ds_inner` (empty inner fold).
We stopped the first two starts of the `subset` run with the Riemann model before it gave a score, because too many processes ran.

## 5. Results for each hypothesis

| No. | Result |
|---|---|
| H1 | Weak support. Tangent space of one band: theta +2.4, low beta +1.3, high beta +1.3, delta +1.0, alpha +1.0, gamma +0.2. The luck SD is 0.7, so the order is uncertain. Theta is best only in the `agu` sets and `araya_covert`. In `ds_inner` high beta and alpha are best |
| H2 | No support. Phase-amplitude coupling +0.0. We could not test 80-150 Hz |
| H3 | No support. Eight time windows: +1.4 (electrodes) and +1.8 (regions). One window: +1.7 |
| H4 | Open. Slow potentials +1.4 and xDAWN +1.6 are not above the search limit. The value is high only in `araya_covert` (+6.5, +5.6; 3 people) and `bcic` (+1.5, +4.4) |
| H5 | Not as expected. Coherence +2.9 is more than band power, but coherence contains volume conduction. Imaginary coherence (+2.1), wPLI (+1.9) and phase locking (+1.3) do not pass the search limit. Phase at fixed times: +1.1 |
| H6 | Supported. Other people only: -0.7. Own data and other people: +2.1. Own data only, same four sets: +3.4 |
| H7 | Supported. See section 3 |
| H8 | Supported. The small tangent space (16 components) with a ridge penalty is best. It does not need gamma (+3.5 without it) or the edge of the cap (+3.4 without it) |

What failed and the evidence:

- **Sparse models** (L1 +0.4, elastic net +0.3) and **stability selection** (+1.8 with Riemann, compared with +3.9): the information is weak and spread over many
  features. No band is necessary: without any one band the score stays from +3.0 to +3.6.
- **Selection of one band, region or window** by the inner score: -0.4 (power) and +0.2 (Riemann). The inner scores of 120 to 400 trials are too noisy to select with.
- **PCA of time-frequency maps**: +0.1. The strongest components are not the components with word information.
- **Ensembles of all seven families**: joined +1.4, mean +2.8, stacked +2.9. The weak families add noise. The mean of the three families Riemann,
  coherence and xDAWN gives +3.8, the same as Riemann alone. We chose these three after we saw their outer scores.
- **More sizes of the Riemann model** (8, 16, 32): the inner folds select one, +2.2; mean of the three, +2.9. The size 16 can thus be a lucky choice. We fixed
  16 before the first score, and 8 (+2.7) and 32 (+2.8) are lower but also above the search limit.
- **Voting over the five repetitions** (`araya_covert`): +4.3, compared with +3.9 for Riemann and +3.4 for power in time windows. With 3 people we cannot see a difference.
- **Re-centring of each session** with its unlabelled trials (transductive): +3.3, no gain.

## 6. Controls of the best candidate

| Control | Result (kappa x100) | Experiment |
|---|---|---|
| Shuffled training labels, 5 seeds | -0.3 | 019656bd07 |
| Period before the word (4 sets that have it) | +0.5 (ds_inner -1.4, agu_trad +0.4, agu_game +0.7, araya_covert +2.2) | 2c7a1748a1 |
| Eye channels only | ds_inner +2.1, araya_covert -1.8 | 56fd23e884 |
| Lip-muscle channels only | ds_inner +2.1, araya_covert +0.2 | 366a1e197c |
| Prefrontal and temporal electrodes only (5 sets) | +3.1 | 5894988671 |
| All other electrodes | +3.4 | 2a5af02341 |
| Without gamma | +3.5 | f82a3546d8 |

Gain over the decoders without EEG:

| Decoder | Compared with | ds_inner | bcic | agu_trad | agu_game | coretto | araya_covert |
|---|---|---|---|---|---|---|---|
| Riemann, 16 components | Best decoder with trial time | +6.4 | +5.1 | **-8.6** | +7.2 | +4.9 | +9.7 |
| Riemann, 16 components | Best of all four, with neighbour labels | +6.4 | +1.3 | **-8.6** | **-9.4** | **-2.9** | **-3.1** |
| The same, drift removed (10 trials) | Best decoder with trial time | +4.7 | +6.1 | **-11.8** | +4.4 | +7.2 | +10.4 |
| The same, drift removed (10 trials) | Best of all four, with neighbour labels | +4.7 | +2.3 | **-11.8** | **-12.2** | **-0.7** | **-2.3** |

Only `ds_inner` and `bcic` are above all decoders without EEG. A large positive gain over trial time in the other sets is mostly the negative value of
the time decoder. It is not proof of more information.

## 7. Bands, regions and times

`results/phase4/neuro_importance.csv` gives the mean **inner** kappa of each band, region and time window alone. No test fold is used. The values are
small compared with the spread between people. The two models disagree: gamma is the best band of the power model and the worst band of the Riemann model.
Thus we found **no** reliable band, region or time. Regions have different numbers of sets, because some sets have too few electrodes there.

| Model | Kind | Best to worst (mean of sets, inner kappa x100; people above 0) |
|---|---|---|
| power | band | gamma +1.3 (31/40), delta +1.1 (22/40), alpha +0.7 (22/40), high_beta +0.5 (22/40), theta +0.1 (19/40) |
| power | region | temporal_right +1.7 (19/29), frontal_right +1.1 (21/37), central_left +0.9 (21/40), frontal_mid +0.7 (16/29), central_right -1.1 (13/37) |
| power | window | 6 of 8 +0.8 (23/40), 1 of 8 +0.7 (23/40), 4 of 8 +0.6 (22/40), 8 of 8 +0.6 (22/40), 7 of 8 -0.1 (20/40) |
| riemann | band | alpha +1.8 (26/40), theta +1.7 (25/40), delta +1.5 (23/40), high_beta +1.4 (23/40), gamma +0.8 (26/40) |
| riemann | region | central_right +1.6 (9/13), frontal_left +1.6 (20/32), frontal_right +1.5 (18/29), prefrontal +1.4 (20/29), occipital +0.3 (17/29) |

The last item of each row is the worst one. Best of each set (power model):

- `ds_inner`: band delta +1.6, region temporal_right +1.5, window 6 of 8 +2.2
- `bcic`: band delta +3.2, region frontal_mid +2.9, window 6 of 8 +2.2
- `agu_trad`: band gamma +2.3, region frontal_right +3.6, window 2 of 8 +2.6
- `agu_game`: band delta +0.5, region temporal_left +1.0, window 1 of 8 +3.8
- `coretto`: band low_beta +1.6, region parietal +1.4, window 7 of 8 +1.7
- `araya_covert`: band high_beta +2.2, region frontal_left +0.9, window 8 of 8 +1.4

## 8. Recommendation

1. **`riemann16`** (e0fb965c97): `decode`, params `{"features": [["riemann", {"k": 16}]], "live": true}`. Mean +3.8, 95 % interval over
   people +2.5 to +5.3, p_search < 0.001. `live` gives the same probabilities without the cache (tested for three people).
   Compared with the reference (`riemann` in `baselines.py`, +2.0): +1.8, 95 % interval +0.5 to +3.1, signed-rank p = 0.06.
2. **`riemann_coh_xdawn`** (67baf0b6d8): `decode`, params `{"features": [["riemann", {"k": 16}], ["conn", {"measure": "coh"}], ["xdawn", {}]], "join": "mean"}`.
   Mean +3.8, 95 % interval +2.2 to +5.5, p_search < 0.001. It is higher in `bcic` (+4.3) and `araya_covert` (+7.2) and lower in `ds_inner` (+4.7). Compared with the
   reference: +1.8, interval 0.0 to +3.7, signed-rank p = 0.20. Shuffled labels: +0.1 (2 seeds, c94c7d2b73). It writes a feature cache for each new person.

Use number 1 if there is place for only one: it is simple, and its settings were fixed before the first score.

Check for drift: `riemann16_drift` (6fcd38e168), params `{"features": [["riemann", {"k": 16, "drift": 10}]]}`. It subtracts the mean of the 10 trials before each trial
(no labels, only past trials, which can be test trials). Mean +3.2, p_search 0.001. `agu_trad` falls from +4.7 to +1.5, as expected if a part of that score is
drift. The mean without `agu_trad` does not change (+3.7 and +3.6). Thus slow drift is not a likely explanation in the other sets.

## 9. Limits

- The effect is very small. Kappa +3.8 is about 28 % correct for four words (chance 25 %). It is of no practical use.
- The log loss is 1.00 to 1.01. The probabilities are not better than a uniform guess. Only the order of the words has some information.
- We selected `riemann16` from many configurations. Its true value is probably lower. The held-back people must show this.
- The effect is largest in `ds_inner` (+7.0, 5 of 5 people). An arrow shows the word there. In people 5 and 9 the eye channels are also positive (+6 and +7), and in
  people 7 and 9 the muscle channels (+7 and +9). We cannot exclude eye or muscle activity.
- `coretto` shows no effect (+0.4).
- We did not test the coupling above 45 Hz, source localisation, or a Laplacian reference.
