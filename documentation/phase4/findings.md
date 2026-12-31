# Phase 4: findings

Research prototype. Not a medical device. Not evaluated for safety on people. Date: 2026-12-31.

## 1. Summary

- **No method decoded imagined words reliably.** We tried classical decoders, neural networks, self-supervised
  training and neuroscience features. We then tested one final method one time on sealed data. Neither planned test is significant.
- **The same method finds spoken words in the same people.** Accuracy was 62 % for spoken, 44 % for whispered and 23 % for imagined
  words. Chance is 20 %. Lip muscles can explain the spoken and whispered scores.
- **The usual decoder works where a signal is known.** Our full version of filter-bank CSP scored 68.1 % on imagined movement on a new day (chance 25 %). The
  published value for this data set is 68 %. On imagined words the same decoder scored 0.2 on a scale where 0 is chance and 100 is
  perfect.
- **Our new methods are not better than that decoder for movement.** Our network scored 63.0 %, and our final method scored 60.5 %.
- **We found two more traps in public speech data:** people with the same word order, and a set where position gives the label.

![The final method on held-back and sealed people](../../figures/phase4/final.png)

## 2. The final test

The plan, the final method and the rule to select it were in git before each step. Nobody in this project had decoded the sealed data before.

| Sealed data | People | Accuracy [95 % CI] | Chance | Corrected p | People above chance |
|---|---|---|---|---|---|
| `areeg`, 5 Arabic words, new sessions (S1) | 12 | 20.4 [19.6, 21.3] | 20 | 0.29 | 8 |
| `araya_covert`, 5 colour words (S2) | 6 | 22.7 [18.7, 27.0] | 20 | 0.29 | 4 |

For `areeg` the interval is narrow. A mean accuracy above approximately 21.3 % is unlikely with this method. For `araya_covert` there were only 6
people, and the interval is wide. A small effect is possible there.

**Scores decreased on new people.** Kappa is 0 at chance and 100 for perfect.

| Method | Development, six sets | Held back, without `agu_trad` | Sealed, two sets |
|---|---|---|---|
| `riemann16` (final method) | +3.8 | +1.8 | +2.0 |
| `multiscale_net` | +1.8 | +0.4 | not run |
| `reference` (Riemann of phase 2) | +2.0 | +2.9 | +1.7 |

The best development score was higher than luck alone gives for a search of this size (95 % limit: +2.4). It was still not a useful decoder,
and it was not better than the old reference on new people.

## 3. Controls of the final method on the sealed people

| Control | Colour words | Arabic words |
|---|---|---|
| Final method | 22.7 % | 20.4 % |
| Shuffled training labels, mean of 20 runs | 19.8 % | 20.0 % |
| Shuffled runs that were as good | 0 of 20 | 5 of 20 |
| Time before the word | 20.7 % | 20.9 % |
| Lip muscles only | 21.4 % | no channel |
| Eyes only | 20.1 % | no channel |
| First 1, 2, 3, 4 s | 20.3, 20.9, 23.5, 23.3 % | 21.2, 20.9, 21.0, 20.5 % |

- For the Arabic words, the time **before** the word gave the same score as the word.
- For the colour words, all shuffled runs were lower. This is a weak sign, but the planned test over people is not significant.
- More repetitions did not help on development people (`bcic`: 21.3 % with one repetition, 20.4 % with four). A true weak signal must improve
  with more repetitions.

![Spoken, whispered and imagined words in the same people](../../figures/phase4/controls.png)

## 4. What we tried

The log has 160 experiments, with the controls, the runs that had errors and the runs with a wrong time window. `results/phase4/comparison.csv` has all configurations with
six sets. The notes of each area have all numbers.

| Area | What | Best kappa on development people | Result |
|---|---|---|---|
| Classical | LDA, logistic, Riemann, FBCSP in two versions | +2.2 | Reference |
| Neuroscience features | Theta to gamma power in time windows, slow potentials, coherence, phase, cross-frequency coupling, xDAWN, tangent space, stability selection, transfer, ensembles | +3.8 | Best on development, not confirmed |
| Networks | Several time scales, attention, soft alignment, graph and learned adjacency, channel dropout, adversarial losses for session, time and artifacts, training on other people | +1.9 | Not better than the reference |
| Self-supervised | Masked waveform and spectrum, three contrastive forms, fine-tuning of CBraMod | +2.7 | Random weights gave +1.9. No reliable gain |

![All configurations](../../figures/phase4/search.png)

- **Networks learned the training trials but not the words.** The loss on new trials stayed above the loss of a uniform guess.
- **Self-supervised training learned the people and not the words.** The figure `embedding.png` shows groups for people and no groups for words.
- Bands, regions and times: no reliable answer. Two models gave different answers for gamma.

![Learning curves](../../figures/phase4/learning_curves.png)

## 5. Imagined movement: a check against a strong decoder

Nine people, four movements, training on day 1, test on day 2, chance 25 %. These data are not speech, and phase 3 used them before.

| Decoder | Accuracy |
|---|---|
| **Full FBCSP** (nine bands, selection of features), 3.5 s | **68.1 %** |
| Full FBCSP, 2 s | 66.0 % |
| Network of phase 4, mean of 3 seeds | 63.0 % |
| `riemann16` | 60.5 % |
| Our short FBCSP of phase 2 | 55.3 % |
| Riemann of phase 2 | 54.7 % |
| Band power with LDA | 47.7 % |

The network and `riemann16` are better than our three older decoders in 9 of 9 people (corrected p = 0.039). **Do not present this as better than
the usual method.** The full FBCSP is 5.2 points better than the network and 7.6 points better than `riemann16` (corrected p = 0.059 for each).
We found this only because the published value was higher than our first FBCSP. The network design used these movement data for some choices, so its score can be
too high.

**Effect on phase 3.** Phase 3 used the simple band power decoder as its reference. That decoder is weak. The phase 3 text already states that CSP is as
good as our approach.

## 6. Traps in public data

| Data | Trap | Evidence |
|---|---|---|
| `ds_inner` | Phase 1 found this first. People 5 and 9 had the same words in the same order. People 4 and 6 had 70 % of the words at the same position | A control without EEG gets kappa +43 for people 5 and 9 with the labels of the other person |
| `ds006465` | All 80 runs have the same syllable order | Position gives the label. We did not decode this set |
| `agu_trad` | One word order for all people | Neighbouring trials in time give kappa +10 to +13 without EEG |
| `ds007591` | The marker is the end of the speech for people 1 to 3 and the start for people 4 to 9 | Lip muscles give the spoken word at 89 to 98 % in the correct window, and at 23 to 47 % in the wrong one |

We made the last error first and then corrected it (plan, amendment 1). We did not search the literature for earlier reports of these traps. Do this
before you call them new.

## 7. One effect that we did not plan

After the planned tests failed, we saw that the old `reference` had a mean kappa of +2.4 [1.2, 3.5] in the held-back and sealed people without the `agu`
sets (26 of 37 scores above chance). This is 2 % of the way from chance to perfect. A separate audit tried to destroy it:

- Shuffled labels cannot explain it (60 runs, maximum +1.7). Slow drift is unlikely.
- 12 of the 37 scores are of people that phase 2 had already scored with this decoder.
- Development people do not show it clearly (+1.6, p = 0.22).
- Only `ds_inner` is clear alone, and its cue is an arrow. In the colour words, the lip muscles alone are as good as the EEG.

**It is not evidence of imagined speech.** Cue activity or muscle activity can explain it.

## 8. What can support the proposal

Safe statements:

1. "We compared classical, deep, self-supervised and neuroscience-based decoders on six public data sets of imagined speech. In a sealed final test, imagined words
   were not decoded significantly above chance."
2. "With the same method and the same six people, accuracy fell from 62 % for spoken words to 44 % for whispered words and 23 % for imagined words
   (chance 20 %)." Add that lip muscles can explain the first two.
3. "A filter-bank CSP decoder that reproduces the published 68 % on imagined movement was at chance on imagined words."
4. "Public imagined-speech data sets have design problems that can create false accuracy. We found shared word orders and leaking splits, and we
   made tests for them."
5. "The next step is new recordings with random cues, more trials, several days, and eye and lip-muscle channels."

Do not write: that imagined speech was decoded, that the new models are better than usual methods, that the EEG has no speech information, or that the effect
in section 7 is speech.

## 9. Limits

- A result at chance does not prove that the information is absent. The networks were small, and some training runs were short.
- `areeg` has 8 electrodes of a small headset, large artifacts, and the word on the screen. The release does not give the days, so we can say "new
  sessions" but not "new days".
- `araya_covert` is from one day, and its split is within that day.
- Most methods ran with one seed. We did not fine-tune REVE and LaBraM. We did not test soft-DTW.
- We did not add a phase 4 model to the replay application, because no model was better on new people.
- We deleted `curves/nets_final.csv`, because a software test had written artificial rows in it. No result used this file.
- The audit was a separate check with its own code. No outside expert has examined the work.

## 10. Reproduce

`uv run python -m src.phase4.baselines`, `src.phase4.neuro`, `src.phase4.nets`, `src.phase4.ssl`, `src.phase4.movement`, `src.phase4.figures`. The steps
`src.phase4.final held_back`, `sealed` and `controls` stop if they have run before. Audit: `verification/phase4/audit.md`. Weights are in
`checkpoints/phase4/` on the computer and not in git.
