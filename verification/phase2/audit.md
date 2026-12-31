# Audit of phase 2

Research prototype. Not a medical device. Date: 2026-12-31. The scripts `v1` to `v10` are in this folder.
Run them with `OMP_NUM_THREADS=1 uv run python verification/phase2/<script>`. The auditor did not change other files.

## Verdict

The saved numbers are correct. No leak was found. No planned test is significant after the Holm correction.
The result is **inconclusive**. It does not show that there is no effect. There are no blockers.

## Checks

| # | Check and method | Result |
|---|---|---|
| 1 | Folds: all 55 people, 1,273 outer and inner train/test pairs (`v2`) | Pass. No trial and no cue group is on both sides. Each trial is tested one time. |
| 1 | Corrupted test signals and words: persons 1 to 3 of each set (`v2`) | Pass. The inner scores, choices, electrodes, calibration, discount and threshold do not change. The evidence check used fold 1 only. |
| 1 | `fixed` arm (code read) | Pass. The pair comes from the inner scores of other people. In nm000174 all people share one word order, so those people are not fully independent. |
| 2 | `bcic` shared samples: own search in the EDF files, 15 people (`v3`) | Pass. We found 2,869 links of 6 samples or more. All are in the 3,087 saved links. The other 218 links share 5 samples or fewer. This search left those out. |
| 2 | Links that cross the official split (`v3`) | Pass. 1,139 of 2,869 (39.7 %). |
| 2 | Real gaps, joined without the word (`v3`) | Pass. 1,609 of 1,609 strong links join the same word. The distances are similar to those of the hidden links. The validation is fair. |
| 2 | One cue in two groups (`v3`) | None for the exact and the strong links. 23 links have low confidence. Errors between two cues of the same word stay possible, but are not likely. |
| 3 | nm000174 events, 15 people (`v4`) | Pass. There is one word order for each paradigm. Repetitions are 1.4 s apart. The last sample is at 1.398 s. |
| 3 | Filter (`v4`) | Pass. A later sample does not change an earlier output. 95 % of the impulse energy arrives in 52 ms. Slow activity from before the window can continue into it. |
| 4 | Scores, 14 p-values, Holm, intervals, optimism (`v1`) | Pass. The largest score difference is 5e-7. Exact p-values differ a little because of ties and zeros. No conclusion changes. |
| 4 | Word labels (`v1`, `v4`) | Pass for `bcic`, `agu_trad` and `agu_game`. |
| 4 | Planted 10 Hz signal in real data (`v5`) | Pass. The pipeline finds the word and the band. The score increases to 88-93 % at the largest size. |
| 4 | Real difference: imagery against rest, nm000174 (`v5`) | Pass. The same LDA gives 71 % and 72 %. The decoder is not broken. |
| 5 | Evidence: own calculation of each adaptive decision, `bcic` and `agu_trad` (`v7`) | Pass. No decision differs. The matched scores agree (`v1`). |
| 5 | Evidence on a planted signal in `bcic` (`v9`) | The adaptive method gains 0.8 points (p = 0.22) and 1.8 points (p = 0.009). |
| 5 | Protocol times | Pass. Median start-to-start time in `bcic` is 2.96 s in the exact links (these cannot exceed 3.1 s). The `agu_trad` cycle of 11.8 s agrees with the events. |
| 7 | Controls and shuffles run again with the present code: samples of people (`v10`) | Pass. The largest difference is 3e-6. |
| 8 | Replay with corrupted later samples, person 1 of each set (`v9`) | Pass. Earlier outputs do not change. The code refuses trained trials. |
| 8 | Practice: 400 schedules; EOG and EMG names or types (`v9`) | Pass. No symbol or delay predicts the word. The decoder refuses the channels. The page has the label "Simulation". |

## Smallest effect that the test can show (`v6`)

This is a simulation with the spread of the shuffled scores. It gives the true mean score that has 80 % power.

| Set | p < 0.05 | First Holm step (p < 0.0036) |
|---|---|---|
| `ds_inner`, 10 people | 55-57 % | 57-61 % |
| `bcic`, 15 people | 54-56 % | 57-59 % |
| `agu_trad`, 15 people | 54-56 % | 57-59 % |
| `agu_game`, 15 people | 55-56 % | 58-60 % |

The higher value applies if the true score differs between people with an SD of 5 points.
The observed means are 52.1 % to 54.3 %. The study could not reliably detect effects of this size.

## Major points

1. **Do not write "no effect".** The group mean of `stability` is higher than all 100 shuffled means in `ds_inner`, `bcic`
   and `agu_trad` (p = 0.0099, the smallest possible value). This test is exploratory and applies to these people only.
   It is not valid alone for `agu_trad`, because all people share one word order. There, 0 of 20 shifts reach the real mean.
   In `agu_game`, 2 of 20 shifts reach it.
2. **The controls do not exclude muscle or eye activity.** For temporal electrodes, the interval of main minus control
   includes 0 in all four sets. For frontal electrodes, it includes 0 in three sets (not in `ds_inner`). In `agu_game`,
   both controls score as high as the decoder or higher. A low score of a control also proves nothing at this power.
   The temporal set in nm000174 is only T7, T8, P7 and P8. This is a weak muscle control.
3. **The time controls are not equal to the main arm.** The `agu_trad` control has 40 samples, but the main arm has 120.
   With the same 40 samples, the main window scores 50.3 %, and the control also scores 50.3 %. The `ds_inner` control
   has a 1.5 s window and a causal filter. The main window has 2.5 s and a zero-phase filter. The `agu_game` control
   window is 1.0 s, not 1.4 s. Thus "main is higher than the control window" is not evidence for a word effect.
4. **The two evidence tests cannot answer question 3.** They use the first two words, where the decoder is at chance
   (51-52 %). In 60 % (`bcic`) and 52 % (`agu_trad`) of folds, the calibration slope is at its lower limit.
   `agu_trad` has only 20 test cues for each person. Only planted or simulated signals support the method.

## Minor points

1. Amendment 1 says "before any phase 2 score". The `ds_inner` score files have the time 11:09:54. The commit has 11:10:07.
   The amendment changes only nm000174, whose scores have the time 11:12:26. Correct the sentence.
2. Git does not prove that the decoding and evidence code is older than the scores. The code entered git with or after
   the results. The plan and the test script are older. The present code gives the same scores.
3. The plan does not state the word pair for the evidence tests. The text "fixed before the first score" is only in the code.
4. The position-only control has the same score for all 15 people. It is one observation, not 15. Its interval has no width.
   Its `conventional` score in `agu_trad` is 55.3 %, higher than the real 52.2 %. Amendment 1 item 4 thus fails for that arm.
5. Imagery latency for `bcic` counts 2.0 s for each observation. The decoder reads 3.105 s. Add this to each imagery-rate table.
6. ds003626 was already scored in phase 1. It is not new data.
7. Inner scores after shuffling (66-71 %) are as high as the real inner scores (66-70 %). Never report an inner score alone.

## Not checked

- Word labels of `ds_inner` against the raw triggers in this phase. The phase 1 audit did this.
- Labels of nm000174 against the original XDF files. The word order of the `bcic` cues: the release has none.
- Corrupted test data for persons 4 and higher, and for the evidence part in folds 2 and higher.
- The six-decoder comparison, EEGNet, EEG-TCNet, the transfer scores and the leak table: we did not calculate them again.
- Protocol times against the papers. Speech or movement during the silent periods: no data set can show this in full.
- The figures, the application in a browser, and the text of reports that did not exist at this time.
