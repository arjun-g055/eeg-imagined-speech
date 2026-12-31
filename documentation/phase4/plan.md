# Phase 4 plan

Research prototype. Not a medical device. Date: 2026-12-31.

We wrote this plan before the first phase 4 score. Put each change in "Amendments" with its date and reason.

## 1. Goal

Find a better decoder of imagined words from EEG only. Movement data are only a positive control.

## 2. Three groups of people

| Group | Data | Use |
|---|---|---|
| Development | People with odd numbers in `ds_inner`, `bcic`, `agu_trad`, `agu_game`, `coretto`; people 1 to 3 in `araya_covert` | All experiments. Results are exploratory |
| Held back | People with even numbers in the five old sets | One score for each finalist (3 at most) and for the reference. Phase 2 and 3 used these people, but phase 4 did not select on them |
| Sealed | All 12 people of `areeg`; people 4 to 9 of `araya_covert` | One score for one final method and the reference. Nobody in this project decoded these data |

The loader refuses held-back and sealed people. Their signals must also stay out of self-supervised training.

## 3. New data

| Name | Source | Content | Limits |
|---|---|---|---|
| `araya_covert` | OpenNeuro ds007591, CC0 | 9 people, 5 colour words, 150 silent trials with 5 repetitions each, 128 electrodes, eye and lip-muscle channels. The same people also whispered and spoke | One day for each condition. Some later runs have a word order that repeats |
| `areeg` | OpenNeuro ds005262, CC0 | 12 people, 5 Arabic words, 15 to 21 sessions on 2 to 3 days, 75 to 105 trials for each word | 8 electrodes. **The written word is on the screen** during the imagined speech |
| `nm001812` | NEMAR, CC-BY-4.0 | 15 people, 21 hours of spoken and imagined speech, 64 electrodes, no labels | Only for self-supervised training |
| `ds006465` | OpenNeuro, CC0 | 20 people, 10 imagined syllables | **Not for decoding.** The files that we examined all have the same syllable order in all runs and people, so position gives the label. Only for self-supervised training |

Before this plan we examined only labels, word order, channel names and dates of these data.

## 4. Rules for each experiment

- All experiments run through `src/phase4/harness.py`. It logs each attempt and each failure in
  `results/phase4/experiments.csv`.
- Splits: whole sessions in `ds_inner` and `areeg`, whole cue groups in time order in the others. Settings that depend on the
  data come from inner folds of the training data.
- The score is balanced accuracy for all words. **Kappa = (score − chance) / (1 − chance)** puts all sets on one scale.
  0 is chance and 100 is perfect.
- Ranking: mean kappa of the development people for each set, then the mean of the six sets.
- `agu_trad` and `agu_game` had one word order for all people. Labels of other people are blocked there.
- Eye and muscle channels are never an input to a decoder. They are controls or targets for an adversarial loss.

## 5. Stages

1. **Screen.** Many methods with small cost. No limit on the number, but the report gives the number.
2. **Finalists.** The best 3 methods at most, from different families if possible, plus the reference (Riemann). One run each on the held-back
   people.
3. **Final test.** The best finalist on held-back people and the reference. One run on the sealed people.

Confirmatory tests, one-sided Wilcoxon signed-rank over people, Holm correction for the two tests, at 0.05:

| Test | Claim |
|---|---|
| S1 | The final method is above chance in `areeg`, with whole sessions held out |
| S2 | The final method is above chance in `araya_covert`, people 4 to 9 |

All other comparisons are exploratory. If no finalist is above chance on held-back people, we still run stage 3 and report it.

## 6. Controls for the final method

Shuffled training labels, the period before the word, eye channels only, muscle channels only, frontal and temporal
electrodes only, a check of shared cue groups, calibration, accuracy against time, and an audit by a separate agent.

## 7. Limits on claims

- With a large search, the best development score is too high. We estimate this effect with random predictions.
- A score above chance in `areeg` can come from reading the word on the screen. A score above chance in `araya_covert` can come
  from small lip movements. Neither is proof of imagined speech without its control.

# Amendments

## Amendment 1 (2026-12-31): time window of `araya`, people 1 to 3

**Error.** Our loader used the 6.25 s after the marker. For people 1 to 3 the marker is at the **end** of the speech. We found this
because the lip-muscle activity of the spoken trials was before the marker, not after it.

**Evidence.** In spoken trials, a check with lip-muscle signals gives the word with 89 to 98 % accuracy in the window −6.25 to 0 s, and with 23 to
47 % in our first window (chance 20 %). The authors' code agrees. On its second day, person 3 has 11.25 s pieces joined together, and the speech is
the last 6.25 s of each piece. The README states that the marker of people 4 to 9 is the start of the speech window.

**Action.** We corrected the loader and added a test that needs the lip muscles to give the spoken word. The 27 rows with the wrong window stay in
the log with the mark `INVALID WINDOW`. The wrong window gave a mean kappa of +3.7 to +6.4 for imagined speech. The correct window gives −1.1 to
+3.7. This shows how large the scores without information can be.

**First control, people 1 to 3, correct window, band power with LDA (exploratory):**

| Task | EEG | Lip muscles | Eyes | 1.25 s before the speech |
|---|---|---|---|---|
| Spoken | 40.7 % | 77.2 % | 42.5 % | 19.9 % |
| Whispered | 33.8 % | 57.7 % | 33.4 % | 19.0 % |
| Imagined | 23.0 % | 22.6 % | 18.2 % | 21.3 % |

Chance is 20 %. The EEG score in spoken trials can come from muscles. It is a control of the pipeline, not a result.

## Note 1 (2026-12-31): checks of the sealed files without scores

- `areeg`: we corrected the unit (the files hold microvolts with the unit "V") and skipped one session without words. We looked at shapes, trial
  counts and amplitudes only. Many trials have large artifacts (more than 500 µV), and people 8, 9 and 11 are the worst.
- `araya`, people 4 to 7: the five bursts of lip-muscle activity start at the marker, so the window is correct. We used spoken trials without their
  labels. We will repeat this check for people 8 and 9 when their files are complete.
- `src/phase4/final.py` refuses to run the held-back step, the sealed step or the controls two times.

## Amendment 2 (2026-12-31): people with the same word order in `ds_inner`

**Finding.** An agent wrote a control that reads no EEG. It gives each trial the word that other people had at the same position. In `ds_inner`
this control gets a kappa of +43 for people 5 and 9. We then compared the labels of all ten people. People 5 and 9 had the same word in 240 of 240 trials.
People 4 and 6 had the same word in 70 % of the trials with the same number.

**Action.** `task.others()` no longer gives the labels of the paired person. `task.inner()` no longer gives an empty validation fold (person 3).

**Effect on earlier phases.** Phase 1 trained on nine people and tested on the tenth, so it included these pairs. A model must learn the position from
the EEG to use this leak. The phase 1 result was at chance, and a leak can only make it higher. That conclusion does not change.

**Time alone.** Controls that read only the time of a trial are not at zero: +7 to +13 in `agu_trad`, and negative in `araya_covert`,
`coretto` and `bcic`. With neighbouring training labels, the control gets +14 in `agu_game` and +7 in `araya_covert`. In the `agu` sets, all people had one order, so their results are not independent of each
other. For the best methods we report the difference from these controls.

## Note 2 (2026-12-31): remaining structure checks

People 8 and 9 of `araya` have the same correct timing. The imagined-speech data of people 4 to 9 have no missing values and no flat channels.
No two people share a word order there (at most 28 % equal words). All 80 runs of `ds006465` have one syllable order, so the decision not to
decode that set is confirmed.

## Amendment 3 (2026-12-31): finalists, frozen before the held-back step

| Name | Parameters | Development kappa | Why |
|---|---|---|---|
| `riemann16` | Tangent space of 16 spatial components in six bands, logistic regression, penalty from inner folds | +3.8 | Best of all configurations |
| `multiscale_net` | Network with four kernel lengths, mean of seeds 0 to 2 | +1.8 | Best network with three seeds. It is not better than the reference |
| `reference` | Riemann of phase 2 | +2.0 | Reference |

- No self-supervised method is a finalist, because pretrained weights were not better than random weights.
- All three limit each electrode to 5 robust standard deviations of its training samples. The reason is the large artifacts in `areeg` (note 1). On development
  people this step changed `riemann16` from +3.85 to +3.80.
- **Rule for the final method:** the finalist, not the reference, with the highest mean kappa on the held-back people. We leave out `agu_trad`, because
  the time of a trial alone gives +10 to +13 there. We report `agu_trad`, but it is not evidence.
- Controls after the final test (`controls()` in `finalists.py`): 20 runs with shuffled training labels, the time before the speech, eyes only, lip muscles only, the
  first 1, 2, 3 and 4 s of each trial, and spoken and whispered words of the same people.
- We found on development people that the mean over the repetitions of one cue does not improve `riemann16` (`bcic` 21.3 % for one repetition, 20.4 % for four,
  chance 20 %). A true weak word signal must improve with more repetitions. This is a warning before the final test.

## Note 3 (2026-12-31): held-back step complete, final method selected

Mean kappa on held-back people without `agu_trad`: `riemann16` +1.8, `multiscale_net` +0.4, `reference` +2.9. No finalist is above chance in any set after
correction, and no finalist is better than the reference. The rule of amendment 3 selects `riemann16`. We do not change the rule after we saw that the
reference is better. The sealed step scores both. Tests S1 and S2 use `riemann16` only, and the reference is exploratory.
