# Dataset: inner speech EEG, OpenNeuro ds003626

Research prototype. Not a medical device. This page describes public recordings made by others. Numbers marked
**measured** come from our files with `uv run python -m src.preprocessing.describe`; the rest are cited.

## Source and licence

- Nieto, Peterson, Rufiner, Kamienkowski, Spies: "Inner Speech", OpenNeuro ds003626, version 2.1.2 (14 March 2022),
  doi:10.18112/openneuro.ds003626.v2.1.2. Licence CC0. Paper: *Scientific Data* 2022, doi:10.1038/s41597-022-01147-2
  (PMC8844234). Authors' code: github.com/N-Nieto/Inner_Speech_Dataset (read at commit 3bd761a).
- Ethics approval by CEySTE, CCT-CONICET, Santa Fe (stated in `dataset_description.json`); written consent (paper).
- We use the 30 raw BioSemi recordings and the authors' event and report files: 93 files, 19.6 GB. We do not use their
  cleaned epochs, except one session as a check of our own.

## Participants

Ten adults: 4 women, 6 men, age 24 to 56, mean 34.4 (from the authors' report files). The paper adds: right-handed,
native Spanish speakers, no hearing or speech loss, no neurological or psychiatric disorder, no experience with
brain-computer interfaces. Ten healthy adults do not represent the patients such a system would be for.

Each person did three sessions **on the same day**. A held-out session therefore tests stability over hours at most, not
over days.

## Recording

- BioSemi ActiveTwo, 24 bit, 1024 samples/s, hardware low-pass 208 Hz (both read from the file headers). 128 scalp
  electrodes in the BioSemi "ABCD" layout (A1-D32), 8 external electrodes, and one trigger channel.
- Positions are the standard BioSemi-128 template in MNE. They were not measured on each head.

| Electrode | Place (paper) | Use here |
|---|---|---|
| EXG1, EXG2 | earlobes | reference: their mean is subtracted from every channel |
| EXG3, EXG4 | left temple, right temple | horizontal eye movement |
| EXG5, EXG6 | above and below the right eye | blinks, vertical eye movement |
| EXG7, EXG8 | above and below the mouth, right side (orbicularis oris) | mouth muscle activity |

**The eye electrodes are not where the paper says in every participant** (measured). EXG3 behaves like the *right* temple
in participants 01, 04, 06 and 07, and EXG6 behaves like the electrode *above* the eye in everyone except 06. We derived the positions from the signals,
without word labels: EXG3 minus EXG4 was correlated with right-minus-left scalp pairs after the blink signal at Fpz was
regressed out, and EXG6 minus EXG5 with Fpz, where a blink is positive (`model` data, whole epochs, no `bad_flag` trials).
All four pairs agree in sign in every participant, and the vertical sign is the same in all three sessions.

| Participant | F8-F7 | AF8-AF7 | FT8-FT7 | T8-T7 | right temple | EXG6-EXG5 with Fpz, sessions 1 / 2 / 3 | above the eye |
|---|---|---|---|---|---|---|---|
| 01 | 0.53 | 0.66 | 0.33 | 0.46 | EXG3 | 0.92 / 0.90 / 0.91 | EXG6 |
| 02 | -0.73 | -0.71 | -0.30 | -0.40 | EXG4 | 0.64 / 0.60 / 0.26 | EXG6 |
| 03 | -0.54 | -0.02 | -0.41 | -0.39 | EXG4 | 0.67 / 0.76 / 0.70 | EXG6 |
| 04 | 0.63 | 0.27 | 0.46 | 0.39 | EXG3 | 0.97 / 0.91 / 0.94 | EXG6 |
| 05 | -0.42 | -0.40 | -0.37 | -0.24 | EXG4 | 0.93 / 0.94 / 0.92 | EXG6 |
| 06 | 0.42 | 0.52 | 0.41 | 0.28 | EXG3 | -0.64 / -0.78 / -0.90 | **EXG5** |
| 07 | 0.59 | 0.54 | 0.50 | 0.38 | EXG3 | 0.81 / 0.92 / 0.93 | EXG6 |
| 08 | -0.23 | -0.22 | -0.34 | -0.40 | EXG4 | 0.54 / 0.63 / 0.73 | EXG6 |
| 09 | -0.64 | -0.59 | -0.58 | -0.56 | EXG4 | 0.44 / 0.42 / 0.56 | EXG6 |
| 10 | -0.51 | -0.41 | -0.59 | -0.20 | EXG4 | 0.97 / 0.98 / 0.99 | EXG6 |

The signs are stored as `HEOG_SIGN` and `VEOG_SIGN` in `src/preprocessing/loader.py`. They are inferred, not documented by
the authors. Participant 08 has the weakest horizontal values.

## Task

A triangle pointing up, down, right or left shows the word: *arriba*, *abajo*, *derecha*, *izquierda*. Then, depending on
the run (paper):

- **pronounced:** say the word aloud, repeatedly;
- **inner:** imagine one's own voice repeating the word as an order, without moving the mouth or tongue;
- **visualized:** imagine the dot on the screen moving in that direction, with no word.

A session has five runs: one pronounced, two inner, two visualized, always in that order, so condition is confounded
with time in the session. Comparisons between conditions are therefore not clean. Adeika and Osuagwu (arXiv:2610.20942)
report the same problem. After some inner and visualized trials the participant was asked for the last direction; the
report files count 364 right and 15 wrong answers.

### Trial timing, measured

Seconds from trigger 42 (white dot). 5,640 trials; trials with a missing trigger are left out of that row.

| Event | Trigger | Paper | Minimum | Median | Maximum |
|---|---|---|---|---|---|
| triangle on | 31 up, 32 down, 33 right, 34 left | 0.5 | 0.532 | 0.550 | 0.566 |
| triangle off, action starts | 44 | 1.0 | 1.066 | 1.084 | 1.116 |
| relax, dot turns blue | 45 | 3.5 | 3.600 | 3.633 | 3.666 |
| rest, blank screen | 46 | 4.5 | 4.633 | 4.683 | 4.717 |
| next trial | 42 | 6.0 to 6.5 | 6.184 | 6.483 | 31.1 (after a question) |

- **The triangle stays until about 1.08 s, not 1.0 s.** The planned `action` window (1.0-3.5 s) contains its last
  0.07-0.12 s. `late_action` (1.5-3.5 s) does not.
- No triangle appears before 0.5 s, so the `precue` window (-1.0 to 0.5 s) contains no cue.
- No session median differs from participant 01 by more than 0.016 s (triangle on 0.000, triangle off 0.016, relax
  0.001).
- **Timing does not depend on the word.** The medians of triangle on (0.550 s), triangle off (1.084 s) and relax (3.633 s)
  are the same for the four words. Kruskal-Wallis tests on session-centred times give p = 0.58 to 0.87 for the six
  intervals tested.
- Triggers mark when the computer sent the code, not when the screen changed. The screen delay is unknown.

Other codes: 11/12 recording start/end (the authors' code notes that the paper's "1" is a misprint), 13/14 baseline,
15/16 run start/end, 21/22/23 pronounced/inner/visualized run, 51 pause, 17 question, 61-64 answer. The paper calls code
65536 spurious. It is bit 16 of the BioSemi status word, which the manufacturer describes as "High when new Epoch is
started"; we ignore it.

## Trials, measured

The four words are equally frequent in every session and condition, so chance is 25 %. Trials **per word**, sessions
1 / 2 / 3:

| Participant | pronounced | inner | visualized | all trials |
|---|---|---|---|---|
| 01 | 10 / 10 / 5 | 20 / 20 / 10 | 20 / 20 / 10 | 500 |
| 02 | 10 / 10 / 10 | 20 / 20 / 20 | 20 / 20 / 20 | 600 |
| 03 | 10 / 10 / 5 | 10 / 20 / 15 | 30 / 20 / 5 | 500 |
| 04 | 10 / 10 / 10 | 20 / 20 / 20 | 20 / 20 / 20 | 600 |
| 05 | 10 / 10 / 10 | 20 / 20 / 20 | 20 / 20 / 20 | 600 |
| 06 | 10 / 10 / 7 | 20 / 20 / 14 | 20 / 20 / 14 | 540 |
| 07 | 10 / 10 / 10 | 20 / 20 / 20 | 20 / 20 / 20 | 600 |
| 08 | 10 / 10 / 5 | 20 / 20 / 10 | 20 / 20 / 10 | 500 |
| 09 | 10 / 10 / 10 | 20 / 20 / 20 | 20 / 20 / 20 | 600 |
| 10 | 10 / 10 / 10 | 20 / 20 / 20 | 20 / 20 / 20 | 600 |
| **Total** | **1,128 trials** | **2,236 trials** | **2,276 trials** | **5,640** |

There are 150 runs: 130 of 40 trials, 5 of 28 and 15 of 20.

### Our labels against the authors' corrected labels, measured

We read the words and conditions from the trigger channel and compared all 5,640 trials with the authors' corrected
`events.dat`. **We use the corrected labels.** Every disagreement:

- **40 trials, condition:** participant 03, session 1, run 3 carries the trigger for inner speech but is labelled visualized.
  The participant said afterwards that they had visualized (authors' code). This rests on that statement; the signals
  cannot confirm it. To compensate, session 3 had three inner runs and one visualized run.
- **5 trials, no triangle trigger:** sub-05 session 1, sub-06 session 2, sub-07 session 3, sub-08 session 1, sub-10
  session 1. The authors placed the cue 563 samples (0.550 s) after trigger 42 and gave it the word that was one short in
  that session. The word is therefore inferred, not recorded.
- **6 trials, no trigger 42:** we place it 0.550 s (the session median) before the triangle. Labels are not affected.
- 21 other trigger codes are missing (triggers 44, 45 or 46). Nothing we compute depends on them.
- In all other trials the word, the condition and the cue sample are identical.

### Is the order of words a shortcut?

**Within a run, no evidence of one.** The stimulus program shuffles an equal number of each word in every run. Compared
with 2,000 random shuffles of each run (measured): word-to-word transitions p = 0.58, word by quarter of the run p = 0.54,
immediate repeats 1,289 against 1,260 expected, p = 0.37. Words are not blocked in time.

**Between participants, yes: some orders are repeated.** 22 pairs of runs have exactly the same order of 40 words:

- participants 05 and 09: all 15 runs;
- participants 04 and 06: all 5 runs of session 1 and runs 1 and 2 of session 2.

By chance this would practically never happen. A random generator that restarts from the same seed would explain it, but
we cannot check that. The recordings themselves are different (inner speech, electrode Cz, same trial number, participants
05 and 09: median correlation 0.02). No order repeats within a participant. The consequence is for the
subject-independent split: these participants are not independent in word order. The pairs are listed as `TWINS` in
`loader.py`, and the plan adds a sensitivity analysis (methodology, amendment 5).

## Known problems

- **The cue shows the answer.** A triangle that points in the direction of the word evokes a visual response and can draw
  the eyes. In our figures the right-cue and left-cue eye signals differ on average (`figures/signal/CAPTIONS.md`,
  figure 09). Success at telling the words apart is not in itself evidence of speech.
- **Muscle activity.** Pronounced speech raises mouth muscle power by several decibels (figure 10) and must not be read as
  a brain-signal control. The reference electrodes on the earlobes are near jaw muscles, so muscle activity can enter
  every channel through the reference. The arXiv audit cited above could decode pronounced words from the two reference
  electrodes alone.
- **Flagged trials.** The authors flagged 115 trials for mouth activity: 72 inner, 43 visualized; pronounced runs were not
  checked. 42 of the 115 are participant 02 (38 in session 1). They stay in the data as `emg_flag_authors`.
- **`bad_flag`** is ours: at least 13 of 128 channels exceed 200 µV peak to peak between 0 and 4.5 s after 0.5-40 Hz
  filtering. It marks 188 trials: 49 inner, 100 pronounced, 39 visualized. Nothing is dropped.
- **Baselines** of participant 03 session 3 and participant 08 session 2 are contaminated (paper). We do not use them.
- **Rate.** The paper's text says 254 Hz after decimation. The authors' epoch file that we checked says 256 Hz, which is
  1024/4.
- **Small differences from the paper.** Its text says 475 to 570 trials per person; its own table and the files give 500 to
  600. Participant 05 is 30 years old in the paper and 31 in the report files. Trial counts per word and condition match
  the paper's table exactly.

## Why this dataset

| | ds003626 (this one) | Kara One | BCI Competition 2020, track 3 |
|---|---|---|---|
| Participants | 10 | 14 | 15 |
| Prompts | 4 words, one meaning group | 7 sounds and 4 words (pat, pot, knew, gnaw) | 5 words or phrases (hello, help me, stop, thank you, yes) |
| Trials | 45-60 inner trials per word and person | mostly 132 per person over 11 prompts, 12 per prompt | 80 per class and person (60/10/10) |
| Scalp electrodes | 128, 1024 Hz raw | 62 of 64, 1000 Hz | 64, 256 Hz |
| Eye and mouth channels | 4 eye, 2 mouth muscle | eye channels, face tracking, sound | none mentioned |
| Sessions per person | 3 (one day) | 1 recording | not stated |
| Conditions | inner, spoken, visualized | imagined, then spoken | imagined |
| Cue | visual arrow-like triangle | text and sound | sound |
| Licence | CC0 | free for academic use | none found |

Sources: Kara One page of the University of Toronto; Jeong et al. 2022 (PMC9354666); the 256 Hz figure comes from later
papers that use the competition data. The table was compiled from those pages, not from the files.

We chose ds003626 because it has raw data, a clear licence, more trials per word than Kara One, repeated sessions,
dedicated eye and mouth electrodes to test for shortcuts, a spoken condition to test the pipeline, and an 8-electrode
subset can be taken from 128 positions. Its main weakness is the pointing cue. Kara One and the competition data do not
have a pointing cue, but they have fewer trials per word or fewer control channels.

## Processing

One command rebuilds everything: `uv run python -m src.preprocessing.build`. Order: subtract the earlobe mean, filter the
continuous recording, cut from -1.0 to 4.5 s around trigger 42, reduce the rate. No ICA, no rejection, no scaling, nothing
learned from data.

| Config | Filter | Rate | Attenuation where aliasing starts |
|---|---|---|---|
| `model` | zero-phase FIR (Hamming, 6,759 taps, 6.6 s), -6 dB at 0.25 and 45 Hz, 50 Hz notch | 128 Hz | 61 dB or more from 64 Hz |
| `causal` | Butterworth high-pass (order 2, 0.5 Hz), 50 Hz notch (Q 30), Chebyshev II low-pass (order 8) | 128 Hz | 60 dB or more from 60 Hz |
| `broad` | zero-phase FIR, -6 dB at 0.25 and 112 Hz, 50 and 100 Hz notch | 256 Hz | 53 dB or more from 128 Hz |

- The causal filter delays the signal by 17-24 ms at 5-30 Hz, 45 ms at 2 Hz and 147 ms at 1 Hz. Its epochs start on the
  nearest 128 Hz sample, at most 3.9 ms from the trigger. Fed in chunks, it gives the same output as in one pass (tested).
- Zero-phase filters spread the cue response backwards in time. Use `causal` for the pre-cue control.
- Check against the authors: for participant 01 session 3, our `broad` EXG3-EXG8 epochs correlate with their published
  ones at a median of 0.9992 or more per channel. Their scalp channels differ (median 0.87) mainly at the forehead, as
  expected because they removed eye components with ICA and we did not.

### Electrode subsets

Each 10-10 position was matched to the nearest BioSemi-128 electrode on the shared template sphere. The largest distance
is 12.0 degrees (P9, P10); within the 32-electrode set it is 8.4 degrees. FC1 lies almost exactly
between two electrodes, so FC1 (C24) and FC2 (B32) are not mirror images. The sets are nested and were fixed by position
before any decoding (figure 03).

The 8-electrode set, for one 8-channel ADS1299 with an earlobe reference:

| Site | F7 | FC5 | T7 | CP5 | Fz | Cz | FC6 | CP6 |
|---|---|---|---|---|---|---|---|---|
| BioSemi | D7 | D10 | D23 | D26 | C21 | A1 | B29 | B16 |

Reasoning: speech production and perception are usually left-sided in right-handed people, so four sites cover the left
frontal, temporal and temporo-parietal scalp. Fz and Cz lie near midline motor-planning areas. FC6 and CP6 mirror two left
sites, to show whether an effect is left-sided. All eight are on ordinary 32-channel caps. This is a choice made from
general anatomy, not a result. F7, T7 and FC5 also lie over the temporalis muscle and near the eye, so artifacts are
strongest there.

## Download again and verify

```sh
uv run python -m src.preprocessing.download     # resumes; checks the MD5 that the bucket publishes for every file
cd data/raw/ds003626 && shasum -a 256 -c SHA256SUMS
```

The raw files are read-only. Their SHA-256 sums are committed in `src/preprocessing/ds003626_sha256.txt`; all 93 were
verified on 2026-12-30. The authors' `.dat` and `.pkl` files are Python pickles, which can run code when opened. We read
them only through a restricted unpickler that accepts NumPy arrays and nothing else (tested).

Rebuild check, 2026-12-30: a second full build from the raw files into a separate directory gave identical tables and 114
of 124 files with the same SHA-256. The other 10 are the `model` and `broad` files of participants 01 (sessions 1 and 2) and
02. They were first built before a change that filters channels in blocks to save memory, and differ from the rebuild by
at most 0.000004 µV.
