# Data sets of phase 2

Research prototype. Not a medical device. Not evaluated for safety on people. Date: 2026-12-31.

This document describes the public data that phase 2 uses. The words "we measured" mean a check in this repository.
All other statements come from the cited source.

| Name in the code | Data set | People | Words | Trials for each person | Electrodes used | Rate |
|---|---|---|---|---|---|---|
| `ds_inner` | OpenNeuro ds003626 | 10 | 4 | 180 to 240 | 128 | 128 Hz (derived) |
| `bcic` | NEMAR nm000113 v1.0.0 | 15 | 5 | 400 | 64 | 256 Hz |
| `agu_trad` | NEMAR nm000174 v1.1.0, session 1 | 15 | 4 | 120 | 22 | 500 Hz |
| `agu_game` | NEMAR nm000174 v1.1.0, session 2 | 15 | 4 | 120 | 22 | 500 Hz |

## 1. Main limitations

1. **All 15 people in nm000174 had the same word order.** We measured 1 distinct sequence in `agu_trad` and 1 in
   `agu_game`. The position of a trial thus gives the word. Slow changes that occur at the same time in all people can
   look like a word effect. Section 4 gives the evidence.
2. **The official split of nm000113 leaks.** Epochs in the train, validation and test files share raw samples.
3. **The order of the cues in nm000113 is unknown.** A fold can contain cues from all parts of the recording.
4. **Each paradigm has a cue that carries the word.** No data set here can show that a score comes from silent speech.
5. **No data set has a test on a different day that we can prove.**

## 2. How to load the data

```python
from src.preprocessing.unified import load
X, meta, info = load("bcic", 3)            # microvolts, 0.5 to 40 Hz, 128 Hz
```

| Command | Result |
|---|---|
| `uv run python -m src.preprocessing.nemar` | Downloads nm000113 and nm000174. Compares each file with its checksum. |
| `uv run python -m src.preprocessing.cue_groups` | Finds the cue groups of nm000113. |
| `uv run python -m src.preprocessing.unified` | Builds the cache in `data/derived/unified/`. |
| `uv run python -m src.preprocessing.unified_checks` | Does the checks in sections 3 and 4. |
| `uv run python -m src.preprocessing.unified_figures` | Makes the figures in `figures/phase2/signal/`. |

| Condition | Main window | Control window | Filter |
|---|---|---|---|
| `ds_inner` | 1.0 to 3.5 s after trigger 42 | -1.0 to 0.5 s | Main: phase 1 files, zero phase. Control: causal. |
| `bcic` | 0 to 3.105 s, the full epoch | None. The release starts at the imagined speech. | Zero phase, on each epoch alone |
| `agu_trad` | 0 to 1.4 s | The last 1.4 s of the rest before the word | Causal |
| `agu_game` | 0 to 1.4 s | -2.4 to -1.4 s | Causal |

- The filter of `bcic` removes a line from each epoch, extends the epoch by reflection and then filters it. A filter
  across epochs would mix different parts of the recording.
- The filter of `agu_*` is causal. In the game the person speaks aloud 1.402 s or more after the event. A zero-phase
  filter would move that signal back into the main window.
- The causal filter delays the signal by some milliseconds. Do not compare response times between data sets.
- The change to 128 Hz in `agu_*` uses linear interpolation. The calculated loss of amplitude is 3 % at 40 Hz and
  0.8 % at 20 Hz.
- We re-referenced nm000174 to the mean of M1 and M2 and then removed these two channels.
- The cap of nm000174 has no FC5, CP5, FC6 or CP6. Its `fixed8` set uses F3, P3, F4 and P4 as replacements.
- No step removes bad channels, blinks or trials.

The electrode positions are template positions from MNE, not measured positions. We do not use the positions in the
nm000174 files: they give values such as 860 with the unit "metre".

## 3. nm000113: BCI Competition 2020, track 3

**Access.** <https://doi.org/10.82901/nemar.nm000113>. The original files are at <https://osf.io/pq7vb/overview>.
**Licence.** CC-BY-4.0. **Paper.** Jeong et al. (2022), Frontiers in Human Neuroscience 16, 898300.

**Protocol.** The person hears a phrase for 2 s. A cross shows for 0.8 to 1.2 s. Then the person imagines the phrase for
2 s on a black screen. The cross and the imagined speech occur four times. A rest of 3 s follows. The phrases are
"Hello", "Help me", "Stop", "Thank you" and "Yes". The paper says that the order of the cues is random.

**Structure.** Each person has 64 electrodes and 80 epochs for each phrase. An epoch has 795 samples at 256 Hz (3.105 s).
Runs 00, 01 and 02 are the official train, validation and test sets with 300, 50 and 50 epochs. The EDF file joins
separate epochs, so its time axis is not a recording time. An epoch is longer than the 2 s of imagined speech. We
assume that it starts with the imagined speech. The files do not say this.

### 3.1 Cue groups

The time between two repetitions is 2.8 to 3.2 s, and an epoch is 3.105 s long. So the end of one epoch is frequently
the start of the next epoch. Each cue has 4 repetitions, so each person must have 100 cues and 300 links.

![Shared samples](../../figures/phase2/signal/bcic_shared_samples.png)

**Exact links.** We compared the first sample of each epoch with all samples of all other epochs, on 64 channels.

| Check | Result |
|---|---|
| Exact links | 3,087 of 4,500 possible links |
| Shared samples in one link | 1 to 74 (median 35) |
| Largest difference in an exact link | 0.5 rounding steps of the EDF file |
| Smallest difference at the best place of all other epochs | 28.5 rounding steps |
| Exact links that join two different words | 0 |
| Epochs with two partners on one side, or chains of more than 4 | 0 |
| Exact links that cross the official split | 1,221 (40 %); 71 to 95 for each person |
| Cues with repetitions in two or three official sets | 75 % in each person |

**Inferred links.** The other 1,413 links have a gap of a small number of samples. No sample is shared there. The raw
level of the 64 electrodes changes little across this gap. We measured the distance between the levels at the two edges.

We tested this method on the exact links. We hid the overlap, and we also removed 1 to 25 samples before the next epoch.

| Check on hidden exact links | Result |
|---|---|
| Correct links | 3,077 of 3,087 (99.7 %). Lowest person: 203 of 211 (96 %, person 4) |
| Correct links in the class "high" | 3,026 of 3,026 |
| Pairs that the final groups divide | 0 of 3,087 |
| Links with a small distance when the method does not know the words | 4,426; all 4,426 join the same word |

The last row is also a check of the labels, because it includes the labels of the official test set.

**Result.** All 6,000 epochs are in chains of 4. The protocol makes this number of 4 a condition of the method, so it is
not an independent proof. 1,390 inferred links have high confidence, and 23 have low confidence. 98.5 % of the epochs
are in a chain without a low link. The table is `results/phase2/bcic_cue_groups.csv`.

- **An independent sign that the chains are correct:** the official test set has the same pattern in 74 of the 75 sets
  of one person and one word. It contains four first, two third and four fourth repetitions. The method does not use
  the official split. Wrong chains would not give the same pattern in all people.
- **The exception is "Yes" of person 11.** Two chains there have weak links, and the official split has a different
  pattern. Possibly one cue is not complete. We merged the 8 epochs into one cue group. Do not use their `rep` values.
- Two consecutive repetitions are not independent: they can share up to 0.29 s of signal.

### 3.2 Problems

- The paper gives 1,000 Hz and 62 electrodes in one place and 64 electrodes in another. The files have 64 at 256 Hz.
- The files have a large 60 Hz signal. We measured a peak 27 to 872 times the power at 50 to 56 Hz.
- 11 epochs of single channels are saturated or constant: Fp2 of person 6 (4), F8 and Oz of person 13 (3), FT10 of
  person 14 (2), Fp1 and Fp2 of person 15 (2).
- Fp1 and Fp2 have more than 5 times the median amplitude in persons 4, 9 (Fp2 only) and 12 (also AF7). Eye activity
  can cause this.
- There are no eye or muscle electrodes, and there is no signal before the cue.

## 4. nm000174: two paradigms from Tecnologico de Monterrey

**Access.** <https://doi.org/10.82901/nemar.nm000174>. **Paper.** Aguilera-Rodríguez et al. (2025), Scientific Data,
<https://doi.org/10.1038/s41597-025-05926-5>.

**Licence.** CC-BY-NC-ND-4.0. Do not publish changed data. The raw data and the cache stay out of git. Three figures show
signals from this data set: their names contain `nm000174`. Decide on the licence before you publish these figures.

**Words.** "avanzar" (go forward), "retroceder" (go back), "derecha" (right), "izquierda" (left).

![Windows](../../figures/phase2/signal/timelines.png)

### 4.1 Traditional paradigm (`agu_trad`)

A written word shows for 7 periods of 1.4 s. A beep sounds at periods 1 to 5. The person imagines the word in each
period. The files mark only periods 5, 6 and 7. A rest of 2 s follows.

We measured: 40 cues with 3 events each, 1.4 s between events and 11.8 s between cues. This agrees with 7 × 1.4 s + 2 s.
The first three events have the label 05, which is not a word. Their times (5.6, 7.0 and 8.4 s) agree with one more cue
before the first true cue. We exclude them. 120 good events remain for each person.

**Control window.** The mean signal of 15 people shows a large response at -5.6 s, when the word appears, and small
responses to the beeps. It also shows a response at -7.6 s, when the previous word disappears. The assumed times are
thus correct. The three repetitions of a cue share one rest, so there are 40 independent control samples and not 120.

### 4.2 Game (`agu_game`)

An arrow shows the next direction for 1.4 s, and the person decides on a word. Green borders show for 1.4 s, and the
person imagines the word. Blue borders show for 1.4 s, and the person says the word. Then the character moves for
approximately 1 s. The event is the start of the imagined speech.

We measured: 5.2 to 5.4 s between most events. The marker for the spoken word comes 1.402 to 1.414 s after the event.
Person 1 has 121 events. The last event has no spoken part, and it comes 14 s after event 120. We exclude it.

**Control window.** The window from -2.4 to -1.4 s is not a rest. It contains the movement of the character in the
**previous** trial, soon after the person said the previous word. It also contains responses to that movement.

### 4.3 The same word order in all people

| Previous word (`agu_game`) | avanzar | retroceder | derecha | izquierda |
|---|---|---|---|---|
| avanzar | 2 | 13 | 8 | 7 |
| retroceder | 10 | 0 | 9 | 11 |
| derecha | 9 | 10 | 1 | 9 |
| izquierda | 8 | 7 | 12 | 3 |

| Measure | `agu_trad` | `agu_game` |
|---|---|---|
| Distinct word sequences in 15 people | 1 | 1 |
| The next cue has the same word | 18 % | 5 % |
| The same measure after 2,000 shuffles | 23 % | 24 % |
| Longest series of one word | 3 cues | 2 cues |
| Test for words that occur early or late | p = 0.98 | p = 0.89 |

- The words are not in blocks. Each word is spread across the full recording.
- In the game, a word follows itself less frequently than chance (p = 0.0005). The previous word thus gives information
  about the next word. If a decoder knew only the previous word, its best guess would be correct in 39 % of trials.
  Chance is 25 %. The control window contains signals from the previous word, so its score can be more than chance.
- The game used the same three mazes for all people, so the same order is expected. The paper calls the order of the
  traditional paradigm "pseudo-randomized". It does not say that all people had the same order.

### 4.4 Time between the two paradigms

**This is unknown.** Do not call a test from one paradigm to the other a test across days.

- The paper says "two sessions" between June and October 2023. It does not give the time between them.
- The dates in session 1 are not recording dates. For 13 people they are on 4 September 2023 between 16:33 and 16:40,
  approximately 30 s apart. A recording is 8 minutes long. The dates are probably the times of a file export.
- All dates in session 2 are 2025-01-01, which is a replacement value. The XDF files contain no date.

### 4.5 Other checks and problems

- Labels: the events agree with the original EDF files (15 of 15) and with the original XDF files (15 of 15).
- The amplitudes are plausible: the median SD is 5 to 15 µV after the filter.
- Version 1.0.4 had amplitudes that were wrong by a factor of 1,000,000. Use version 1.1.0 or later.
- The file has no peak at 60 Hz, although it gives 60 Hz as the mains frequency. We do not know the cause.
- F7 of person 4 and POz of person 9 (`agu_trad`) are noisy. Pz of person 14 (`agu_game`) is almost flat.
- The paper counts 36 spoken errors in the game in 15 people. The files do not mark these trials, so we keep them.
- There are no eye or muscle electrodes.

![Check of the times](../../figures/phase2/signal/timeline_check_nm000174.png)

## 5. ds003626: silent speech from phase 1

`documentation/dataset.md` gives the access, licence, protocol and problems. Phase 2 uses only the "inner" trials.

- An arrow shows the word from 0.55 to 1.10 s. The main window starts at 1.0 s, so it contains the last 0.1 s of the arrow.
- The three sessions of a person are on one day.
- Two pairs of people had the same word order in some or all runs: 5 and 9, and 4 and 6.
- The words are not in blocks: 25 % of trials repeat the previous word, and shuffles give 24 %.

## 6. Checks of all data

`results/phase2/data_integrity.csv` and `results/phase2/word_order.csv` give the values for each person.

| Check | `ds_inner` | `bcic` | `agu_trad` | `agu_game` |
|---|---|---|---|---|
| Same number of trials for each word | yes | yes | yes | yes |
| Median SD of the filtered signal, lowest to highest person (µV) | 7 to 13 | 8 to 15 | 6 to 12 | 5 to 15 |
| Duplicate epochs | 0 | 0 | 0 | 0 |
| Missing values | 0 | 0 | 0 | 0 |

![Spectra](../../figures/phase2/signal/spectra_open.png)

`tests/test_unified.py` tests the shapes, the windows, the filters, the cue groups and the folds.

## 7. Not known

- The order and the times of the cues in nm000113.
- The exact start of an nm000113 epoch in relation to the imagined speech.
- The dates of the recordings in nm000174, and which game trials contain a spoken error.
- If the people did imagine the words. No data set has a measurement of this.
