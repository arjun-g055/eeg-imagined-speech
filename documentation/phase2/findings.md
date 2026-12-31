# Phase 2: preliminary findings

Research prototype. Not a medical device. Not evaluated for safety on people. Date: 2026-12-31.

## 1. Summary

- We tested personal selection and evidence accumulation on three public data sets with 40 people in total.
- None of the 14 planned tests is significant after correction. The smallest corrected p-value is 0.25.
- The result is **inconclusive**. It does not show that the methods work. It also does not show that they do not work.
- The official split of one competition data set leaks. The leak causes most of the score above chance of our decoders.
- Validation scores after a large search were near 70 %. The scores on new data were 52 to 54 %.

All results come from recorded data. No live EEG and no new participant was used.

## 2. Data

| Name | Source | People | Words | Main problem |
|---|---|---|---|---|
| `ds_inner` | OpenNeuro ds003626 | 10 | 4 | An arrow gives the word |
| `bcic` | BCI Competition 2020, track 3 (nm000113) | 15 | 5 | The official split leaks |
| `agu_trad` | nm000174, written cue | 15 | 4 | The word stays on the screen. One word order for all people |
| `agu_game` | nm000174, game | 15 | 4 | The person says the word aloud after. One word order for all people |

The same 15 people are in `agu_trad` and `agu_game`. Full details are in `datasets.md`.

## 3. Main result: personal selection of words, band and electrodes

The table gives balanced accuracy for two words on new data, as the mean of all people. Chance is 50 %.

| Method | `ds_inner` | `bcic` | `agu_trad` | `agu_game` |
|---|---|---|---|---|
| Fixed words and electrodes | 49.7 | 54.2 | 55.0 | 52.6 |
| Mean of all pairs, all electrodes | 50.7 | 51.1 | 52.2 | 48.4 |
| Personal, highest inner score | 55.0 | 51.2 | 51.6 | 50.1 |
| **Personal, stability score** | **54.2** | **52.8** | **54.3** | **52.1** |
| Training on other people | 49.7 | 48.2 | 49.4* | 51.1* |

\* Not evidence for decoding, because all people had the same word order.

![Scores of the methods](../../figures/phase2/decoding/arms.png)

### Planned tests

| Test | `ds_inner` | `bcic` | `agu_trad` | `agu_game` |
|---|---|---|---|---|
| Stability > 50 %: p (corrected p) | 0.018 (0.25) | 0.083 (0.83) | 0.047 (0.51) | 0.149 (1.00) |
| Stability − fixed, points | +4.5 | −1.5 | −0.7 | −0.4 |
| p (corrected p) | 0.029 (0.38) | 0.765 (1.00) | 0.769 (1.00) | 0.538 (1.00) |
| Stability − highest inner score, points | −0.8 | +1.6 | +2.8 | +2.0 |
| p (corrected p) | 0.732 (1.00) | 0.163 (1.00) | 0.032 (0.38) | 0.145 (1.00) |

**Power.** This study needs a true mean of about 57 to 61 % to find an effect after correction. A smaller true effect can
stay hidden.

**Exploratory.** We shuffled the words 100 times and repeated all selection steps. The stability score was higher than all
100 shuffled means in `ds_inner`, `bcic` and `agu_trad` (p = 0.01, the smallest possible value). It was not in `agu_game`
(p = 0.10). This is a reason for a larger study. It is not a confirmed result.

![Shuffled and shifted words](../../figures/phase2/decoding/nulls.png)

### High validation scores do not show success

The inner score of the selected configuration was 66 to 70 %. The score on new data was 12 to 17 points lower. Shuffled
words also give inner scores near 70 %. A report that gives only the best validation score would thus be wrong.

## 4. The competition split leaks

The person imagined each phrase four times after one cue. The release contains the repetitions as separate epochs in a
mixed order. The time between repetitions is almost equal to the epoch length, so many epochs share raw samples.

- We found 3,087 pairs of epochs with identical samples on all 64 channels. Each pair has the same word.
- 40 % of these pairs cross the official train, validation and test sets. This occurs in all 15 people.
- Each official test epoch has another repetition of its cue in the training data.

| Decoder and task | Chance | Whole cues | Official split | Random split |
|---|---|---|---|---|
| LDA, five words | 20 | 22.1 [20.9, 23.3] | 31.6 [28.1, 34.8] | 29.5 [27.8, 31.2] |
| Riemann, five words | 20 | 21.6 [19.6, 23.8] | 31.6 [28.0, 35.3] | 28.0 [25.6, 30.6] |
| LDA, mean of all pairs | 50 | 51.1 [49.4, 52.7] | 60.7 [58.7, 62.7] | 58.9 [57.0, 60.4] |

![Leak](../../figures/phase2/decoding/leak.png)

For these decoders, 80 to 90 % of the score above chance disappears when all repetitions of a cue stay together. This
does not tell how much the leak changed the published competition scores, because other models gave those scores. We did
not search the literature for earlier reports of this problem. Do that before you call it new.

## 5. Evidence accumulation

The comparison uses the same mean number of observations for the two methods.

| Set | Fixed count | Adaptive stop | Difference [95 % CI] | p (corrected p) |
|---|---|---|---|---|
| `bcic` | 51.7 | 52.3 | +0.7 [−1.4, 2.9] | 0.37 (1.00) |
| `agu_trad` | 50.5 | 51.3 | +0.8 [−1.8, 3.3] | 0.18 (1.00) |
| `ds_inner` (exploratory) | 48.8 | 48.2 | −0.6 [−2.3, 1.2] | not planned |
| `agu_game` (exploratory) | 52.8 | 52.7 | −0.1 [−1.5, 1.1] | not planned |

The decoder in this test was at chance, so there was almost no evidence to accumulate. The test cannot answer the
question. In a **simulation** with a known signal, the adaptive method gains 3 points with 3 or 4 observations and 5
points with 20 observations. The simulation shows only that the method is correct.

Calibration decreased the calibration error of one observation from 8 to 15 % to 1 to 4 %. In 44 to 63 % of the folds the
calibration found no useful information in the decoder output.

### Personal decoder with adaptive stop (exploratory)

This was not a planned test. We asked for the controls after we saw the scores. The table gives accuracy in %.

| | `ds_inner` | `bcic` | `agu_trad` | `agu_game` |
|---|---|---|---|---|
| **Personal decoder with adaptive stop** | **55.2** [53.7, 57.0] | **54.7** [50.8, 59.0] | **59.3** [52.3, 66.0] | **51.4** [48.4, 54.6] |
| People above 50 % | 10 of 10 | 8 of 15 | 10 of 15 | 8 of 15 |
| Gain against a fixed count at the same time, points | +1.6 | +2.2 | +4.0 | +0.7 |
| Shuffled runs with the same or a higher score | 0 of 20 | 0 of 20 | 0 of 20 | 3 of 20 |
| Shifted runs with the same or a higher score | not used | not used | 0 of 20 | 3 of 20 |
| Only temporal electrodes | 50.0 | 51.7 | 53.0 | 52.8 |
| Only frontal electrodes | 49.3 | 50.7 | 54.0 | 50.2 |
| Only eye channels / only mouth-muscle channels | 49.5 / 51.5 | no channels | no channels | no channels |
| Before the word | 48.3 | not possible | 50.0 | 49.6 |
| Main method with the same amount of data as "before the word" | 51.0 | not possible | 54.8 | 51.2 |

![Controls of the combined method](../../figures/phase2/evidence/personalised_artifacts.png)

- The combined method is the best result of phase 2. In three of four sets, no shuffled run was as good.
- Each shuffled run repeated the full selection. With 20 runs, the smallest possible p-value is 0.048. It does not stay
  below 0.05 after a correction for the number of comparisons.
- With the same amount of data, the main method is not clearly better than the signal before the word. The differences are
  +2.7, +4.8 and +1.7 points, and all three intervals include 0.
- In `bcic` and `agu_trad`, the intervals do not exclude eye or muscle activity. In `ds_inner` they do for the tested
  channels, but the arrow still gives the word.
- `bcic` depends on a few people. Without the best three people, the mean is 51.5 %.
- We stopped after these controls. More variants would find a good score by chance.

A new study can use this as its hypothesis. It must fix the method before the first recording.

## 6. Six decoders

Exploratory. Mean balanced accuracy in %. "Pair" is the two words that other people's data selected (chance 50 %). "All" is
all words (chance 25 %, but 20 % in `bcic`). All decoders use all electrodes.

| Decoder | `ds_inner` pair / all | `bcic` pair / all | `agu_trad` pair / all | `agu_game` pair / all |
|---|---|---|---|---|
| Band power, logistic regression | 50.9 / 25.9 | 53.8 / 22.3 | 52.8 / 28.2 | 47.1 / 23.9 |
| Band power, LDA | 50.9 / 27.0 | 52.5 / 22.1 | 52.0 / 27.8 | 47.7 / 23.1 |
| Filter-bank CSP | 53.6 / 27.0 | 50.7 / 21.8 | 51.6 / 26.6 | 49.3 / 26.4 |
| Riemann | 51.7 / 28.9 | 51.4 / 21.6 | 51.6 / 27.5 | 52.1 / 25.7 |
| EEGNet, 3 seeds | 51.3 / 26.0 | 51.4 / 22.3 | 51.4 / 26.3 | 51.1 / 26.9 |
| EEG-TCNet, 3 seeds | 50.3 / 25.4 | 50.4 / 21.0 | 51.1 / 24.8 | 49.5 / 25.5 |

No decoder is clearly better than the others in all sets. The two networks were not better than the simple decoders.

## 7. Controls

| Control (stability method) | `ds_inner` | `bcic` | `agu_trad` | `agu_game` |
|---|---|---|---|---|
| Main result | 54.2 | 52.8 | 54.3 | 52.1 |
| Before the word or cue | 50.5 | not possible | 50.3 | 49.4 |
| Only frontal electrodes (eye activity) | 48.4 | 51.3 | 51.6 | 53.4 |
| Only temporal electrodes (muscle activity) | 53.1 | 52.3 | 51.2 | 52.2 |
| Only eye channels / only mouth-muscle channels | 49.7 / 51.0 | no channels | no channels | no channels |

- No set separates the main score from the temporal electrodes. Muscle activity thus stays a possible explanation.
- In `agu_game`, the frontal and temporal electrodes are as good as the full decoder.
- The controls before the word have less data or a shorter window. They cannot prove that the score comes from the word.
- Training on one nm000174 paradigm and testing on the other gives 49 to 52 %.

![Controls](../../figures/phase2/decoding/controls.png)

## 8. Comparison with phase 1

Phase 1 used four words, where chance is 25 %. Its scores were 25.1 to 26.7 %, with no significant result. Those results do
not change. See `documentation/preliminary_results.md`. Do not compare the two-word scores here with the four-word scores
there: their chance levels are different. Relative to chance, the two phases agree: any effect is small.

## 9. What was checked

A separate AI agent did an audit with its own code. It found no leak and no wrong score. Its report is
`verification/phase2/audit.md`. The audit came before the tables of the six decoders and the controls of the combined method,
so those have no independent check. No human expert has examined this work.

Phase 3 tested the combined method of section 5 on untouched data from 15 other people. It did not work there. See `documentation/phase3/findings.md`.
