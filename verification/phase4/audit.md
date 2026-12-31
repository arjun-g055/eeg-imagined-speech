# Phase 4 audit

Research prototype. Not a medical device. Date: 2026-12-31. The auditor wrote none of the phase 4 code.
All kappa values are x100. 0 is chance. p values are one-sided signed-rank tests over people, without correction, if we do not say otherwise.

## 1. Result

- The numbers in `held_back.csv` and `sealed.csv` are correct. Neither planned test is significant (S1 p = 0.146, S2 p = 0.219, both 0.29 after Holm).
- We found no leak.
- The unplanned `reference` result is not an artifact of the folds or of slow drift. But it is **not evidence of imagined speech**. Section 5 gives the reasons.

## 2. Recomputed numbers (`recompute.py`, `recomputed.csv`)

- Our scorer agrees with each logged score (largest difference 0.000005) and with each mean, count and Holm value.
- Our intervals differ by 0.0012 at most. The cause is the random numbers of the bootstrap.
- One p value differs: `multiscale_net` in `ds_inner`, 0.5625 in our code and 0.5938 in the file. Two people have almost equal values, and the logged scores have only
  5 decimals. This makes or breaks a tie. The conclusion does not change.
- The pooled `reference` value is correct: +2.36 [1.22, 3.52], 26 of 37.

## 3. Leaks (`leaks.py`, `areeg_time.py`, `position_control.py`)

- **Perturbation.** We used one fold of 8 combinations of method, set and person. We replaced half of the test trials with large noise. All fitted
  parameters and the predictions of the other half stayed exactly the same. We mixed the test labels. All parameters and predictions stayed the same.
  We tested the network in `ds_inner` and `coretto` only.
- **Splits.** Our own fold code gives the same scores. No cue group is in both parts. `ds_inner` and `areeg` hold out whole sessions.
- **Labels.** The scored words of the 18 sealed people agree with the raw events files in number and order. No two trials have the same signal. We did not repeat
  the raw label check for the old sets. Phases 2 and 3 did it.
- **Window of `araya`.** Lip-muscle activity in spoken trials is larger before the marker for people 1 to 3 (1.5 to 2.2, compared with 0.9 to 1.2 after it). It is larger after
  the marker for people 4 to 9 (1.5 to 2.6, compared with 1.0 to 1.1 before it). The loader is right. The start is uncertain by about 0.5 s.
- **Window of `areeg`.** The posterior electrodes show a response 50 to 200 ms after the marker, and none before it. The marker is the start of the written word.
- Person 10 of `areeg` has two word markers only 0.12 s apart (session 11). Both are in one fold. This is a small error in the data, not a leak.
- **Word order.** No person has an order that repeats between sessions or runs in a useful way (position control −1.7 to +2.3 in the closed people).

## 4. Order of events

- The plan (13:49:21) is before the first score (13:49:42). The finalists, the rule and the controls (16:06:30) are before the held-back step (16:06:32). The final method (16:10:33)
  is before the sealed step (16:10:34).
- Each version of `experiments.csv` in git is still fully in the present file. Each row has a prediction file, and each prediction file has a row.
- No row of a closed person is before its stage. Scripts opened the sealed signals at 14:03 and 14:35 for a check of the structure. The plan reports this, and those scripts compute no score.
- **Limits of this evidence.** Git times are local, and the owner can change them. Scores outside the harness leave no trace in the log. The first `araya` control and the
  positive controls of the networks were outside it (the notes and the plan report them).
- **The held-back people are not new for the reference.** Phase 2 scored the same Riemann decoder on the same even people of `ds_inner` and `bcic`, with almost the same result
  (correlation over people 0.94).

## 5. The unplanned `reference` result

### 5.1 What did not destroy it

| Test | Result |
|---|---|
| Shuffled training labels, 60 full runs | Mean +0.04, SD 0.56, largest +1.68. No run reaches +2.36 (p = 0.016, the smallest possible value) |
| Labels rotated in time, 60 runs. This keeps word order and drift | Mean 0.00, SD 0.62, largest +1.66. p = 0.016 |
| Trial time only (3 controls) | −2.0, −1.4, −1.6. The folds do not move chance above 0 |
| Leave one set out | +1.97 to +3.07, all p < 0.002 |
| Eyes only (`ds_inner`, `araya`, 11 people) | +0.01 |
| Window before the word (23 people) | −0.29 [−1.55, +0.95]. EEG minus this window: +2.3 [+0.1, +4.6] |
| With the `agu` sets (51 people) | +2.19 [+0.86, +3.44]. The omission of these sets does not make the result |

The rotation keeps the folds of the true labels, so it is not an exact copy of the split rule.

### 5.2 What weakens it

1. **It is not new for 12 of the 37 people.** Phases 1 to 3 already examined all people of `ds_inner`, `bcic` and `coretto`. Phase 2 used this decoder in `ds_inner` and `bcic`,
   and phase 3 used other decoders in `coretto`. The 12 known people give +4.04. The 25 other people give +1.55 [+0.51, +2.59]. The 18 people that nobody decoded before give +1.43
   [+0.07, +2.82], p = 0.04.
2. **It does not repeat in the development people.** 24 people: +1.55 [−0.52, +3.81], 11 of 24 above 0, p = 0.22.
3. **Only one set is clear when we use all its people, and that set shows an arrow.**

| Set, all people | Kappa | Above 0 | p | Word cue |
|---|---|---|---|---|
| `ds_inner` | +4.8 [+2.2, +7.5] | 8 of 10 | 0.004 | Arrow at the start |
| `bcic` | +2.6 [−0.1, +5.4] | 8 of 15 | 0.07 | Heard before the window |
| `coretto` | +1.2 [−0.7, +3.2] | 9 of 15 | 0.17 | Before the window |
| `araya_covert` | +1.0 [−1.8, +3.9] | 5 of 9 | 0.25 | Probably before the window. The files do not say it |
| `areeg` | +0.9 [−0.3, +2.0] | 7 of 12 | 0.10 | Written word during the window |

4. **Muscles are as good as EEG in `araya`.** Lip muscles only: +2.7 in people 4 to 9 (5 of 6). EEG only: +2.5. In all 9 people: muscles +3.0 (8 of 9, p = 0.01), EEG +1.0.
   With shuffled labels the muscle result of people 4 to 9 has p = 0.095, so it is a warning and not a proof.
5. **EEG and muscles tend to be correct in the same trials.** In 11 people the EEG accuracy is 7.6 points higher where the muscle decoder is correct (3.4 points with
   shuffled labels, p = 0.02, the smallest possible value of 40 runs, without correction for the 6 comparisons). The eye and pre-word decoders do not show this.
6. **We selected it after the test.** It is one of three methods. On the same 37 people the planned method gives +1.43 [+0.07, +2.86]. The difference is not significant (p = 0.11, one-sided).
   The network gives −0.2 in the 19 held-back people.
7. The neighbour control (word order, no EEG) gives +0.8 for the pool, +3.8 in `araya` and +2.2 in `coretto`. EEG minus this control is +1.6 [−0.03, +3.2]. The rotated labels and
   the pre-word window show no such carry-over, so we think that this path is not likely.

Without `ds_inner` and `areeg`, the 20 closed people give +2.8 [+1.1, +4.6]. All 39 people of these three sets give +1.7 [+0.2, +3.2], 22 of 39 above 0, p = 0.04.

### 5.3 Explanations that remain

| Explanation | Status |
|---|---|
| Shift of chance by the folds | Rejected |
| Slow drift | Not likely. The rotated labels keep the drift and give 0 |
| Eye activity | Not supported in the two sets with eye channels. Not tested in `bcic`, `coretto` and `areeg` |
| Muscle activity | **Remains.** It is as good as EEG in `araya`. There are no muscle channels in `bcic`, `coretto` and `areeg` |
| Activity from the cue | **Remains.** The word is visible in `ds_inner` and `areeg`. In the other sets the cue comes shortly before the window. No set excludes it |
| Imagined speech | Possible, but no test here separates it from the two explanations above |

**What a careful student may claim:** "In an exploratory analysis after the planned tests failed, a standard decoder was about 2 % of the way from chance to perfect over 37 people,
more than shuffled labels allow, but muscle activity or the response to the cue can explain it, so it is not evidence that we can decode imagined speech."

## 6. Statements in the notes that the data do not support (`notes_check.py`)

All 670 kappa values in the tables agree with the log. These conclusions go too far:

| File | Statement | Problem |
|---|---|---|
| `notes_neuro.md`, 8 | "Thus slow drift is not a likely explanation in the other sets" | The equal mean (+3.7, +3.6) hides changes that cancel: `agu_game` −2.8, `ds_inner` −1.7, `coretto` +2.2. Subtraction of 10 earlier trials is also not a full test of drift |
| `notes_neuro.md`, 5 | H8 "Supported": 16 components are best | 16, 8 and 32 differ by about 1 point, and the luck SD is 0.7. On the 37 closed people the full tangent space is higher (+2.4 and +1.4) |
| `notes_neuro.md`, 5 | "the information is weak and spread over many features" | A guess. Scores near chance after sparse selection do not show where information is |
| `notes_neuro.md`, 9 | "`coretto` shows no effect (+0.4)" | No significant effect in 8 people is not proof of no effect |
| `notes_neuro.md`, 8 | "p_search < 0.001" and "+0.5 to +3.1" better than the reference | The p value covers the search in one file and these 40 people only. The gain over the reference had p = 0.06 and it changed sign in the closed people (−0.9) |
| `notes_neuro.md`, 1 and 8 | Hypotheses and settings were written "before the first score" | Git has these files only from 16:02, after all scores. A copy of the code from 14:26 has the value 16, but it does not prove the claim |
| `notes_nets.md`, Answer | "The same network finds spoken words ..., so the method works" | Muscles can give the spoken words. Only the movement control supports this sentence |
| `notes_nets.md`, Evidence 2 | "The validation loss never beats a guess" | True for the backbone. `eegnet` is below the guess in all its 4 sets (0.01 to 0.02), but the best epoch is a selected value |
| `notes_nets.md`, What failed | "There was little nuisance information to remove in `ds_inner`" | One probe with random folds. The session result (0.59, chance 0.50) has no interval |

`notes_ssl.md`: we found no such statement. Its conclusion (no evidence of a gain) agrees with its data.
`results/phase4/curves/nets_final.csv` has rows of an artificial person 99 from a test with random data. Remove them before you use the file in a figure.

## 7. What we did not check

- We used the project functions for the filters, covariances, tangent space and LDA. We did not write them again.
- The recovery of cue groups in `bcic` and the raw labels of the old sets come from the earlier audits.
- The controls of the final method (`final_control`) were still running, so we did not audit them.
