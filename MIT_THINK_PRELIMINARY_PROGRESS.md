# MIT THINK: preliminary progress

Research prototype. Not a medical device. Not evaluated for safety on people. Date: 2026-12-31.

AI agents (Claude Code) wrote the software, the analysis and these documents under the direction of Arjun Gulati. No human
expert has examined the work. Read the competition rules about AI assistance before you use this text.

## 1. What is implemented and tested

| Part | Status |
|---|---|
| Data pipeline for three public EEG data sets, 40 people | Works. All files agree with their checksums |
| Personal selection of words, frequency band and electrodes | Works. Tested on recorded data |
| Stability score for the selection | Works. Tested on recorded data |
| Evidence accumulation, calibration, adaptive stop, "not sure" state | Works. Tested on recorded data and in simulation |
| Application that replays recorded EEG with real model predictions | Works. Tested in a browser |
| Neurofeedback and random-cue software | Works with artificial signals only |
| Connection for live signals (Lab Streaming Layer) | Shows a test stream. Not tested with an amplifier |
| 8-channel EEG board | Design only, from phase 1. Not built |

The repository has 211 automatic tests, and all pass. A separate AI agent did an audit and found no data leak and no
wrong score.

## 2. Preliminary findings

1. **No proof of silent-speech decoding.** With two words, the personal method scored 52 to 54 % on new data. Chance is
   50 %. None of the 14 planned tests is significant after correction.
2. **There is a weak sign that a larger study can test.** The personal decoder with adaptive evidence accumulation scored
   55.2 %, 54.7 %, 59.3 % and 51.4 % on the four test sets. In the first three, it was better than all 20 runs with
   shuffled words. This analysis was not planned. With equal data, the method was not clearly better than the signal
   before the word. The cue, and in two sets also eye or muscle activity, can explain the scores.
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
| Personal words, band and electrodes | Not shown. Better than fixed settings in one of four sets, and not significant |
| Stability score against the highest validation score | Not shown. 2 to 3 points better in three of four sets, and not significant |
| Adaptive evidence accumulation | Not shown in the planned tests, where the decoder was at chance. It helps in a simulation |
| Personal decoder with adaptive accumulation | Promising, but exploratory: 1 to 4 points better than a fixed count at the same time |
| Neurofeedback | Not tested. It needs people |

The study was too small to find small effects. "Not shown" does not mean "does not work".

## 4. What is not verified

- That any score comes from silent speech, and not from the cue, eye movement or muscle activity.
- That the method works on a different day.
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

- Results: `documentation/phase2/findings.md`
- Limits: `documentation/phase2/limitations.md`
- Plan and amendments: `documentation/phase2/plan.md`
- Audit: `verification/phase2/audit.md`
- Application: `uv run python -m app`, then open <http://127.0.0.1:8765>
