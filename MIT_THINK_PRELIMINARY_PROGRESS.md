# MIT THINK: preliminary progress

Research prototype. Not a medical device. Not evaluated for safety on people. Date: 2027-01-01.

Project by Arjun Gulati. Built and checked with AI coding tools under the author's direction.

## 1. What is implemented and tested

| Part | Status |
|---|---|
| Data pipeline for seven public EEG data sets, 85 people | Works. All files agree with their checksums |
| Personal selection of words, frequency band and electrodes | Works. Tested on recorded data |
| Stability score for the selection | Works. Tested on recorded data |
| Evidence accumulation, calibration, adaptive stop, "not sure" state | Works. Tested on recorded data and in simulation |
| Application that replays recorded EEG with real model predictions | Works. Tested in a browser |
| Vocoder: the proposed protocol from calibration to speech output | Works with simulated and prerecorded EEG. No person and no amplifier was tested |
| Random-cue software of phase 2 | Works with artificial signals only |
| Connection for live signals (Lab Streaming Layer) | Shows a test stream. Not tested with an amplifier |
| 8-channel EEG board | Design only, from phase 1. Not built |
| Wearable cap and enclosure for the board | CAD design and renders only. Not built (`hardware/mechanical/`) |

The repository has 251 automatic tests, and all pass. A separate audit found no data leak and no
wrong score.

## 2. Preliminary findings

### Newest results (phase 4): a wide search and a sealed test

![Spoken, whispered and imagined words in the same people](figures/phase4/controls.png)

- **No method decoded imagined words reliably.** We tried classical decoders, neural networks, self-supervised training
  and neuroscience features. The log has 160 experiments, with controls and failed runs. We then tested one method one time on sealed data from 18 people.
  It scored 20.4 % for five Arabic words and 22.7 % for five colour words (chance 20 %, corrected p = 0.29 for each).
- **The same method finds spoken words.** In the same 6 people, accuracy was 62 % for spoken, 44 % for whispered and 23 % for imagined words.
  Lip muscles can explain the first two scores.
- **A usual decoder works where a signal is known.** Our full filter-bank CSP scored 68.1 % on imagined movement on a new day (chance 25 %), the
  same as the published value. On imagined words it was at chance.
- **Our new methods do not beat this usual decoder.** They scored 60.5 and 63.0 % on the same movement data.
- **We found more traps in public data.** In one set, two people had the same word order. In another set, all people had one syllable order.
- We also made an error with the time window of three people. We corrected it and kept the wrong runs in the log.

### Phase 3 results

![The approach on two data sets](figures/phase3/approach.png)

- **Personal, adaptive decoding gives better results than a simple decoder when the EEG has a known signal.** We used imagined movement: 9 people, training on one
  day, test on another day. Our method scored **82.4 %**. A simple band power decoder scored **69.8 %** (chance 50 %). Our
  method was better in **all 9 people** (corrected p = 0.004). On the same movement pair, the simple decoder scored 75.1 %.
  These data are not speech.
- **A stronger usual decoder is as good as our method.** CSP scored 80.3 % without personal selection. On the pairs that our method
  selected, CSP scored 86.4 %. Personal selection thus also helps a stronger decoder. This check was not planned, so it needs a new
  test.
- **The method did not decode imagined words.** We fixed the method first and then tested it one time on 15 people whose data we had
  not used. It scored 48.5 %, and the simple decoder scored 51.4 %. The better scores of phase 2 (item 2 below) did not
  repeat.
- **What this can mean:** the results agree with the idea that these public speech data have no signal that our decoders can use. They do
  not prove it, because the data sets also differ in electrodes, trials and task. The public speech data have few trials, and most join
  each word with one cue. Better recordings can answer the question.
- **Three large pretrained EEG models were also near chance** on correct splits. The leak in item 3 increased the scores of all three.
  The largest change was from 22.4 % to 32.8 %. Our simple decoder changed from 22.1 % to 31.6 %.
- The first run of the movement test had a wrong time window. We corrected it after we saw a score. The findings report
  gives both results.

### Phase 2 results

1. **No proof of silent-speech decoding.** With two words, the personal method scored 52 to 54 % on new data. Chance is
   50 %. None of the 14 planned tests is significant after correction.
2. **A weak sign did not repeat.** The personal decoder with adaptive evidence accumulation scored
   55.2 %, 54.7 %, 59.3 % and 51.4 % on the four test sets. In the first three, it was better than all 20 runs with
   shuffled words. This analysis was not planned. With equal data, the method was not clearly better than the signal
   before the word. The cue, and in two sets also eye or muscle activity, can explain the scores.
   In phase 3 the same method failed on data from 15 other people.
3. **A known competition data set leaks.** Repetitions of one cue are in the training set and in the test set. With our
   simple decoder, five-word accuracy was 31.6 % with the official split and 22.1 % with a correct split. Chance is 20 %.
4. **Validation scores can mislead.** The search over many configurations gave validation scores near 70 %. New data gave
   52 to 54 %.
5. **One data set used the same word order for all people.** A model can then learn time and not words.
6. **Phase 1 stays valid.** Four-word accuracy was 25 to 27 %, and chance is 25 %.

We did not search the literature for earlier reports of findings 3 and 5. Do this search before you call them new.

## 3. Does the proposed method improve on the baselines?

| Idea | Answer |
|---|---|
| Personal words, band and electrodes, for words | Not shown. Better than fixed settings in one of four sets, and not significant |
| Stability score against the highest validation score | Not shown. 2 to 3 points better in three of four sets, and not significant |
| Adaptive evidence accumulation | Not shown. 1.4 points better than a fixed count for movement, corrected p = 0.061. It helps in a simulation |
| Personal decoder with adaptive accumulation, imagined movement | 12.6 points better than a simple decoder on a different day; 5.3 of these come from an easier pair. Not better than CSP |
| Personal decoder with adaptive accumulation, imagined words | No. 2.9 points worse than the simple decoder on untouched data |
| Networks, self-supervised training, neuroscience features (phase 4), imagined words | No. The best one scored +3.8 on development people, +1.8 on held-back people and +2.0 on sealed data (0 = chance, 100 = perfect). The old reference scored +2.9 and +1.7 |
| Neurofeedback | Not tested. It needs people |

The study was too small to find small effects. "Not shown" does not mean "does not work".

## 4. What is not verified

- That the movement score comes only from the brain. Eye channels alone scored 71.1 %. The method kept 81.8 % without the eye part.
- That any score comes from silent speech, and not from the cue, eye movement or muscle activity.
- That the method works for words on a different day. It does for imagined movement.
- That it works for people with a speech disability.
- That the board works. Nobody has built or measured it.
- That users can learn better signals with neurofeedback.

## 5. What needs EEG hardware

- Live signals in the application.
- Delay and signal quality in real use.
- Bench tests of the board: noise, start-up, fault currents. Do these with no person connected.

## 6. What needs human participants, approval and supervision

- Each recording from a person, also from the student or from family.
- The random-cue experiment and the neurofeedback experiment. The draft is
  `documentation/phase2/neurofeedback_protocol.md`.
- These need ethics approval, written consent, and consent of a parent for a minor. They also need a qualified supervisor
  and an EEG amplifier that is approved for use on people. Do not use the board in this repository on a person.

## 7. Why mentorship and funding are necessary

- **The public data cannot answer the question.** Each data set joins the word with a cue. New recordings with random
  cues are necessary.
- **More data for each person is necessary.** 40 to 100 cues for each person are not sufficient to select a personal
  configuration.
- **An EEG expert is necessary** to examine muscle and eye activity, and the design of the experiment.
- **An electronics or safety expert is necessary** to examine the board and to measure it.
- **A supervisor and an ethics board are necessary** before a person takes part.

## 8. Read next

- Newest results: `documentation/phase4/findings.md`. Section 8 has safe sentences for the proposal. Plan: `documentation/phase4/plan.md`
- Phase 3 results: `documentation/phase3/findings.md`. Plan: `documentation/phase3/plan.md`
- Phase 2 results: `documentation/phase2/findings.md`
- Limits: `documentation/phase2/limitations.md`
- Plan and amendments: `documentation/phase2/plan.md`
- Audits: `verification/phase2/audit.md`, `verification/phase3/audit.md`, `verification/phase4/audit.md`
- Application: `uv run python -m app`, then open <http://127.0.0.1:8765>. Description: `documentation/vocoder.md`
