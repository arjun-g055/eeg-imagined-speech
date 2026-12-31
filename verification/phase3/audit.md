# Phase 3 audit

Research prototype. Not a medical device. Not evaluated for safety on people. Date: 2026-12-31.

A separate AI agent did this audit. It did not write the phase 3 code. The scripts and logs are in this directory.

## 1. Verdicts

| Claim | Verdict |
|---|---|
| 1. Speech: 48.5 % and 51.4 %, H1 and H2 not significant | Confirmed |
| 2. Movement: 82.4 % and 69.8 %, 9 of 9 people, p = 0.0039 | Confirmed with a condition |
| 2b. Same pair 75.1 %; adaptive stop +1.4 points, p = 0.061 | Confirmed |
| 3. The first window was wrong; the arrow comes 2 s after the event | Confirmed |
| 4. Pretrained models near chance on clean splits, higher on leaky splits | Confirmed with a condition |

Condition for claim 2: the numbers are correct. They do not show that the approach is better than a good usual decoder. They do not
show that all the signal comes from the brain.

Condition for claim 4: all four decoders increase on the leaky splits, not only REVE. The word "near" is necessary.

## 2. Day 2 data do not reach the fit (check a)

- We replaced all day 2 signals with strong noise. We also shuffled the day 2 labels.
- In all 9 people, these items stayed identical: pair, band, electrodes, calibration, discount, stop threshold and
  all decoder weights.
- The mean score then fell to 50.3 %.
- We changed the scale of the day 1 trials. The fitted values then changed in all 9 people.
- The perturbation started after the loader. We read the loader. It processes each trial alone.

## 3. Movement scores from an independent route (check b)

- We read the original `.mat` files. Labels and days agree for all 576 trials of each person.
- The largest signal difference between the two routes is 0.00001 uV.
- The approach gives the same score on our arrays: 82.41 %, difference 0.
- Our own LDA with one pooled covariance gives 69.8 % for all pairs and 75.2 % for the same pair.
- The LDA of scikit-learn gives 69.1 % and 73.6 %. It shrinks the covariance of each class separately.
- Window: the mean response at POz is flat from 1.5 to 2.0 s (below 0.5 uV). It reaches 11 uV between 2 and 3 s. It passes two times the
  noise at 2.17 s.
- The left-right difference of 8-13 Hz power (C3 minus C4) is below 0.07 before 2.5 s. It is 0.31 from 2.5 to 3.0 s.
- With only the 2 s before the arrow, the approach scores 48.3 %.

## 4. Statistics (check c)

- We calculated the exact p-values with our own code. M1, H2 and all means agree.
- M2 is 0.0645 from the CSV file and 0.0605 from full precision. The CSV file has 5 decimals, and this makes or breaks ties. The reported
  0.0605 is correct.
- H1 is 0.951 from the CSV file and 0.950 in the result file. The probable cause is the same. We did not check it at full precision.
- Our bootstrap intervals agree within 0.3 points.
- The result files name the correct commits and plan checksums. The plan was committed before each run.

## 5. Is the movement comparison fair? (check d)

| Part of the 12.6 points | Points |
|---|---|
| Selection of an easier pair | 5.3 |
| All other parts, on the same pair | 7.3 |

- Approach against standard on the same pair: +7.3 points, one-sided p = 0.0039, 8 of 9 people and one tie. **This test was not planned.**
- The 7.3 points include band and electrode selection, short windows and the adaptive stop. The planned test of the stop is not significant.

**A usual decoder for movement is as good.** We tested CSP (8 to 30 Hz, 6 filters) with LDA. This was not planned.

| Decoder, day 1 to day 2 | All pairs | Same pair |
|---|---|---|
| Standard decoder of the plan (band power) | 69.8 | 75.1 |
| CSP and LDA | 80.3 | 86.4 |
| Approach | - | 82.4 |

- CSP without any selection is 2.1 points below the approach (two-sided p = 0.29).
- CSP on the same pair is 4.0 points above the approach (two-sided p = 0.16).
- Thus the gain is a gain over a weak decoder. The plan fixed that decoder, so the test is valid.

**Eye movement and the arrow.** These are controls, not results.

| Control | Score |
|---|---|
| Eye channels only, slow time course below 8 Hz, same pair | 71.1 |
| Eye channels only, slow time course, all pairs | 70.8 |
| Eye channels only, power in six bands, same pair | 61.5 |
| Approach, eye part removed with day 1 weights | 81.8 |
| Approach, only 3.5 to 6.0 s | 74.6 |

- The eye channels alone predict the movement above chance (p = 0.002). The eyes thus follow the arrow or the task in some people.
- Eye channels also record some brain signal. The control does not separate the two.
- The mean score stays when we remove the linear eye part. The gain over the standard decoder is then 10.8 points (p = 0.004).
  Eye movement is thus not a sufficient explanation of the mean.
- Person 5 falls from 66.7 to 51.4 %. That person used the gamma band. Do not use person 5 as evidence of a brain signal.
- The late window still gives a score far above 50 %. It is also shorter, so the lower score has two possible causes.
- Each movement always had the same arrow direction. No analysis of these data can fully separate arrow and movement.

## 6. Speech (check e)

- We ran only the frozen code. We did not run a new decoder. All 15 scores repeat.
- Rows, word codes and the start at 0.5 s agree with the file. There are no missing values.
- The EEG is usable. Near electrodes agree (correlation 0.73 to 0.76). Pronounced words have more power at 30 to 45 Hz than
  imagined words in 14 of 15 people (p = 0.0001). This also supports the label of the two types.
- The mean response repeats each 0.75 s in the imagined trials. The segments are thus locked to an event in the protocol.
- A window error as in the movement test is improbable. The loader uses 3.5 of the 4.0 s that the file gives.
- We cannot prove the position of the 4 s in the protocol. The local files do not document it.

## 7. Pretrained models (check f)

- CBraMod: all 211 tensors in the file are in the model. LaBraM: 219 of 221. REVE: 139 of 140.
- The rest of REVE is a query token and a new output layer. The method does not use the output layer. We did not trace the query token.
- LaBraM: the file has `norm`, but the model uses a new `fc_norm` (scale 1, shift 0). **This has no effect here.** `norm` only
  scales and shifts each feature, and the LDA scales each feature itself. With the file weights, 0 of 2000 predictions changed.
- Each trial is embedded alone. The features do not change when we replace the other trials of the batch.
- Split labels are correct. The share of test trials with a repetition of the same cue in training is 0 % (clean), 100 % (official) and
  99.5 % (random).
- The scores repeat from the saved features. Band power also increases, from 22.1 to 31.6 %. REVE is only 1.2 points above band power on the
  official split.
- Some clean scores are a little above chance, for example REVE on `agu_game` (28.1 %, uncorrected p = 0.003).

## 8. Wording that must change

1. "Public speech data did not give it a signal" and "the public speech data are the weak point". The two data sets differ in electrodes
   (6 and 22), trials, people and task. Write: "The result agrees with a lack of usable signal in the speech data. It does not prove it."
2. "New people". The decoder trains on trials of the same person. Write: "people whose data we had not used, with personal training in
   the same recording".
3. "Standard decoder". For movement, write "a simple band power decoder". Add the CSP result.
4. "**Yes.** 12.6 points better". Add in the same line that 5.3 points come from an easier pair.
5. Add the eye channel control to the limits of the movement result.
6. "The leak increased the score of one of them". It increased all three, and also band power.
7. "Most of the gain thus comes from the personal selection". The fixed count also uses short windows. Write: "from the personal
   selection and the short windows".
8. The plan says that the response at POz "starts at 2.0 s". It starts after 2.0 s, at approximately 2.2 s.

## 9. What we did not check

- We did not repeat the 100 shuffled runs.
- We did not write our own version of the complete approach. We ran the repo code on our arrays.
- We did not calculate the features of the pretrained models again for all people. We compared 6 trials of one person.
- We did not check if the pretraining data exclude our data sets.
- We did not check the 41 to 60 % from the two papers. We had no network.
- We did not check the meaning of the artifact code in the speech data against a document.
